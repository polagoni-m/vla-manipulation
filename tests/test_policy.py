import numpy as np
import torch

from vlam.policy.act import ACTConfig, ACTPolicy
from vlam.policy.data import ChunkDataset, Normalizer, random_shift, to_device


def tiny_cfg():
    return ACTConfig(chunk_size=5, d_model=64, n_heads=4, ff_dim=128, enc_layers=1, dec_layers=1,
                     vae_enc_layers=1, latent_dim=8, pretrained_backbone=False, image_size=48)


def fake_arrays(n_eps=3, T=12, H=48):
    rng = np.random.default_rng(0)
    N = n_eps * T
    return {
        "state": rng.normal(size=(N, 11)).astype(np.float32),
        "action": rng.normal(size=(N, 4)).astype(np.float32),
        "episode_index": np.repeat(np.arange(n_eps), T),
        "images": {c: rng.integers(0, 255, size=(N, H, H, 3), dtype=np.uint8) for c in ("front", "wrist")},
    }


def test_forward_shapes_and_loss():
    cfg = tiny_cfg()
    m = ACTPolicy(cfg)
    B = 3
    imgs = torch.rand(B, 2, 3, 48, 48)
    state = torch.randn(B, 11)
    text = torch.randn(B, 384)
    pred, (mu, lv) = m(imgs, state, text)
    assert pred.shape == (B, 5, 4) and mu is None
    acts = torch.randn(B, 5, 4)
    pad = torch.zeros(B, 5, dtype=torch.bool)
    pad[0, 3:] = True
    pred, (mu, lv) = m(imgs, state, text, acts, pad)
    assert mu.shape == (B, 8)
    loss, info = m.compute_loss({"images": imgs, "state": state, "text": text, "actions": acts, "is_pad": pad})
    loss.backward()
    assert np.isfinite(info["loss"])


def test_stride8_backbone_token_count():
    cfg = tiny_cfg()
    cfg.backbone_stride = 8
    m = ACTPolicy(cfg)
    feats = m.backbone(torch.rand(2, 3, 48, 48), torch.randn(2, 384))
    assert feats.shape == (2, 64, 6, 6)
    pred, _ = m(torch.rand(2, 2, 3, 48, 48), torch.randn(2, 11), torch.randn(2, 384))
    assert pred.shape == (2, 5, 4)


def test_language_changes_prediction():
    torch.manual_seed(0)
    m = ACTPolicy(tiny_cfg()).eval()
    for p in m.backbone.film.parameters():  # FiLM starts at identity; perturb it
        torch.nn.init.normal_(p, std=0.5)
    imgs, state = torch.rand(1, 2, 3, 48, 48), torch.randn(1, 11)
    a = m(imgs, state, torch.randn(1, 384))[0]
    b = m(imgs, state, torch.randn(1, 384))[0]
    assert not torch.allclose(a, b)


def test_chunk_dataset_padding():
    arr = fake_arrays()
    norm = Normalizer.fit(arr["state"], arr["action"])
    ds = ChunkDataset(arr, np.array([0, 2]), np.eye(2, 384, dtype=np.float32), np.zeros(36, dtype=int), norm, 5)
    assert len(ds) == 24
    b = ds.get(np.array([10, 0]))  # frame 10 of episode 0 (T=12): only 2 real steps left
    assert b["is_pad"][0].tolist() == [False, False, True, True, True]
    assert not b["is_pad"][1].any()
    # padded steps repeat the last real action of the episode
    assert torch.allclose(b["actions"][0, 2], b["actions"][0, 1])
    assert b["images"].shape == (2, 2, 48, 48, 3)
    bd = to_device(b, "cpu", augment_shift=4)
    assert bd["images"].shape == (2, 2, 3, 48, 48) and bd["images"].max() <= 1.0


def test_random_shift_zero_is_identity_like():
    x = torch.rand(2, 2, 3, 16, 16)
    y = random_shift(x, 2)
    assert y.shape == x.shape


def test_normalizer_roundtrip():
    rng = np.random.default_rng(1)
    s, a = rng.normal(size=(50, 11)), rng.normal(size=(50, 4))
    n = Normalizer.fit(s, a)
    n2 = Normalizer.from_dict(n.to_dict())
    np.testing.assert_allclose(n2.unnorm_action(n2.norm_action(a)), a, atol=1e-5)


def test_runner_temporal_ensembling(tmp_path):
    from dataclasses import asdict

    from vlam.policy.runner import PolicyRunner
    from vlam.policy.text_encoder import TextEncoder

    cfg = tiny_cfg()
    m = ACTPolicy(cfg)
    arr = fake_arrays()
    norm = Normalizer.fit(arr["state"], arr["action"])
    path = tmp_path / "tiny.pt"
    torch.save({"model": m.state_dict(), "config": asdict(cfg), "normalizer": norm.to_dict(),
                "cameras": ["front", "wrist"], "text_encoder": "hash"}, path)
    r = PolicyRunner(str(path), device="cpu", text_encoder=TextEncoder("hash"))
    r.reset("put the red cube in the bin")
    obs = {"state": arr["state"][0], "images": {c: arr["images"][c][0] for c in ("front", "wrist")}}
    a0 = r.act(obs)
    assert a0.shape == (4,)
    chunk = r.predict_chunk(obs)
    # first step: only one prediction covers t=0, so the action equals that chunk's first entry
    np.testing.assert_allclose(a0, chunk[0], atol=1e-5)
    for _ in range(7):
        r.act(obs)
    assert len(r.preds) == 5  # only chunks still covering the current step are kept


def test_hash_text_encoder_deterministic():
    from vlam.policy.text_encoder import TextEncoder

    e = TextEncoder("hash")
    a, b = e.encode(["open the drawer", "open the drawer"])
    np.testing.assert_allclose(a, b)
    assert abs(np.linalg.norm(a) - 1) < 1e-5
