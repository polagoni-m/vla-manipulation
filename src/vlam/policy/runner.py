"""Closed-loop execution of a trained ACT checkpoint with temporal ensembling."""

from __future__ import annotations

import numpy as np
import torch

from vlam.policy.act import ACTConfig, ACTPolicy
from vlam.policy.data import Normalizer
from vlam.policy.text_encoder import TextEncoder


class PolicyRunner:
    """Queries the policy every control step and blends all chunk predictions
    that cover the current step with weights exp(-m * i), i = 0 for the oldest
    (temporal ensembling, as in ACT)."""

    def __init__(self, ckpt_path: str, device: str = "cuda", ensemble_m: float = 0.01,
                 text_encoder: TextEncoder | None = None, cache_dir: str | None = None):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ACTConfig(**{**ck["config"], "pretrained_backbone": False})
        self.model = ACTPolicy(cfg)
        self.model.load_state_dict(ck["model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.cfg = cfg
        self.norm = Normalizer.from_dict(ck["normalizer"])
        self.cameras = ck["cameras"]
        self.enc = text_encoder or TextEncoder(ck["text_encoder"], cache_dir=cache_dir)
        self.m = ensemble_m
        self.reset("")

    def reset(self, instruction: str) -> None:
        self.text = torch.from_numpy(self.enc.encode([instruction])[0]).to(self.device)[None] if instruction else None
        self.t = 0
        self.preds: list[tuple[int, np.ndarray]] = []

    @torch.no_grad()
    def predict_chunk(self, obs: dict) -> np.ndarray:
        imgs = np.stack([obs["images"][c] for c in self.cameras])[None]  # 1, n, H, W, 3
        imgs = torch.from_numpy(imgs).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
        state = torch.from_numpy(self.norm.norm_state(obs["state"]).astype(np.float32))[None].to(self.device)
        pred, _ = self.model(imgs, state, self.text)
        return self.norm.unnorm_action(pred[0].float().cpu().numpy())

    def act(self, obs: dict) -> np.ndarray:
        chunk = self.predict_chunk(obs)
        self.preds.append((self.t, chunk))
        K = self.cfg.chunk_size
        self.preds = [(t0, c) for t0, c in self.preds if self.t - t0 < K]
        acts = np.stack([c[self.t - t0] for t0, c in self.preds])  # oldest first
        w = np.exp(-self.m * np.arange(len(acts)))
        a = (acts * w[:, None]).sum(0) / w.sum()
        self.t += 1
        return a
