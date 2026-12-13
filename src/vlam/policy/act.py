"""Language-conditioned ACT (Action Chunking with Transformers), implemented in PyTorch.

Follows the architecture of Zhao et al., "Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware" (RSS 2023, https://arxiv.org/abs/2304.13705;
reference code github.com/tonyzhaozh/act, MIT). This is an independent
re-implementation with these changes:

* a language token: a frozen sentence embedding of the instruction (see
  ``text_encoder.py``) is projected into the transformer and additionally
  FiLM-modulates the visual feature maps, so one policy covers all skills and
  can tell "red cube" from "blue cube";
* ResNet-18 truncated after layer3 (stride 16, 6x6 tokens at 96x96) or, in the final
  model, after layer2 (stride 8, 12x12 tokens), since grasping needs finer localisation;
* one backbone shared across cameras plus a learned camera embedding.

Training objective: L1 on normalised action chunks + beta * KL (CVAE over chunks).
At inference the latent is set to its prior mean (zeros).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ACTConfig:
    state_dim: int = 11
    action_dim: int = 4
    text_dim: int = 384
    n_cameras: int = 2
    image_size: int = 96
    chunk_size: int = 20
    d_model: int = 256
    n_heads: int = 8
    ff_dim: int = 1024
    enc_layers: int = 4
    dec_layers: int = 4
    vae_enc_layers: int = 4
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    pretrained_backbone: bool = True
    backbone_stride: int = 16  # 16: ResNet-18 to layer3 (6x6 tokens at 96 px); 8: to layer2 (12x12 tokens)


def sinusoid_2d(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """2-D sine/cosine position embedding, shape (h*w, dim)."""
    assert dim % 4 == 0
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d, device=device, dtype=torch.float32) / d))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    ys = ys.reshape(-1, 1) * omega
    xs = xs.reshape(-1, 1) * omega
    return torch.cat([ys.sin(), ys.cos(), xs.sin(), xs.cos()], dim=1)


def sinusoid_1d(n: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Backbone(nn.Module):
    """Truncated ResNet-18, FiLM-conditioned on the text embedding.

    stride 16: up to layer3 (256 ch), FiLM after layer2.
    stride 8:  up to layer2 (128 ch), FiLM after layer1 -> 4x more image tokens (finer localisation).
    """

    def __init__(self, cfg: ACTConfig):
        super().__init__()
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained_backbone else None
        r = torchvision.models.resnet18(weights=weights)
        if cfg.backbone_stride == 16:
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
            self.layer3 = r.layer3
            film_ch, out_ch = 128, 256
        elif cfg.backbone_stride == 8:
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
            self.layer3 = r.layer2  # name kept for checkpoint compatibility: "the block after FiLM"
            film_ch, out_ch = 64, 128
        else:
            raise ValueError(cfg.backbone_stride)
        self.film = nn.Linear(cfg.text_dim, 2 * film_ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.proj = nn.Conv2d(out_ch, cfg.d_model, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        # img: (B, 3, H, W) float in [0, 1]; text: (B, text_dim)
        x = (img - self.mean) / self.std
        x = self.stem(x)
        gamma, beta = self.film(text).chunk(2, dim=-1)
        x = x * (1 + gamma[..., None, None]) + beta[..., None, None]
        x = self.layer3(x)
        return self.proj(x)  # (B, d, h, w)


class ACTPolicy(nn.Module):
    def __init__(self, cfg: ACTConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.backbone = Backbone(cfg)
        self.cam_embed = nn.Parameter(torch.zeros(cfg.n_cameras, d))
        self.state_proj = nn.Linear(cfg.state_dim, d)
        self.text_proj = nn.Linear(cfg.text_dim, d)
        self.latent_proj = nn.Linear(cfg.latent_dim, d)
        self.extra_pos = nn.Parameter(torch.randn(3, d) * 0.02)  # latent, state, text tokens

        def enc(n):
            layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ff_dim, cfg.dropout, batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        self.encoder = enc(cfg.enc_layers)
        dec_layer = nn.TransformerDecoderLayer(d, cfg.n_heads, cfg.ff_dim, cfg.dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.dec_layers)
        self.query = nn.Parameter(torch.randn(cfg.chunk_size, d) * 0.02)
        self.action_head = nn.Linear(d, cfg.action_dim)

        # CVAE encoder over [CLS, state, action_1..K]
        self.vae_encoder = enc(cfg.vae_enc_layers)
        self.vae_cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.vae_state = nn.Linear(cfg.state_dim, d)
        self.vae_action = nn.Linear(cfg.action_dim, d)
        self.vae_out = nn.Linear(d, 2 * cfg.latent_dim)
        self.register_buffer("vae_pos", sinusoid_1d(cfg.chunk_size + 2, d), persistent=False)

    # ------------------------------------------------------------------
    def encode_latent(self, state, actions, is_pad):
        B = state.shape[0]
        tokens = torch.cat([
            self.vae_cls.expand(B, 1, -1),
            self.vae_state(state).unsqueeze(1),
            self.vae_action(actions),
        ], dim=1) + self.vae_pos.unsqueeze(0)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=state.device), is_pad], dim=1)
        h = self.vae_encoder(tokens, src_key_padding_mask=pad)
        mu, logvar = self.vae_out(h[:, 0]).chunk(2, dim=-1)
        return mu, logvar

    def forward(self, images, state, text, actions=None, is_pad=None):
        """images: (B, n_cam, 3, H, W) in [0,1]; state: (B, state_dim) normalised;
        text: (B, text_dim); actions: (B, K, action_dim) normalised (training only).
        Returns predicted normalised action chunk (B, K, action_dim) and (mu, logvar)."""
        B, n_cam = images.shape[:2]
        cfg = self.cfg
        if actions is not None:
            mu, logvar = self.encode_latent(state, actions, is_pad)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None
            z = torch.zeros(B, cfg.latent_dim, device=state.device)

        feats = self.backbone(images.flatten(0, 1), text.repeat_interleave(n_cam, dim=0))  # (B*n, d, h, w)
        _, d, h, w = feats.shape
        feats = feats.view(B, n_cam, d, h * w).permute(0, 1, 3, 2)  # (B, n, hw, d)
        pos = sinusoid_2d(h, w, d, device=feats.device)
        feats = feats + pos.view(1, 1, h * w, d) + self.cam_embed.view(1, n_cam, 1, d)
        img_tokens = feats.reshape(B, n_cam * h * w, d)

        extra = torch.stack([
            self.latent_proj(z), self.state_proj(state), self.text_proj(text)
        ], dim=1) + self.extra_pos.unsqueeze(0)
        memory = self.encoder(torch.cat([extra, img_tokens], dim=1))
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        out = self.decoder(q, memory)
        return self.action_head(out), (mu, logvar)

    def compute_loss(self, batch) -> tuple[torch.Tensor, dict]:
        pred, (mu, logvar) = self(batch["images"], batch["state"], batch["text"], batch["actions"], batch["is_pad"])
        l1 = (F.l1_loss(pred, batch["actions"], reduction="none").mean(-1) * (~batch["is_pad"])).sum() / (~batch["is_pad"]).sum()
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        loss = l1 + self.cfg.kl_weight * kl
        return loss, {"l1": l1.item(), "kl": kl.item(), "loss": loss.item()}
