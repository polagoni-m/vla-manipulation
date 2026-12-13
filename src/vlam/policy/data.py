"""In-memory training dataset: frames + action chunks + instruction embeddings."""

from __future__ import annotations

import numpy as np
import torch


class Normalizer:
    def __init__(self, state_mean, state_std, action_mean, action_std):
        self.state_mean = np.asarray(state_mean, np.float32)
        self.state_std = np.asarray(state_std, np.float32)
        self.action_mean = np.asarray(action_mean, np.float32)
        self.action_std = np.asarray(action_std, np.float32)

    @staticmethod
    def fit(state: np.ndarray, action: np.ndarray, min_std: float = 1e-2) -> "Normalizer":
        return Normalizer(state.mean(0), np.maximum(state.std(0), min_std),
                          action.mean(0), np.maximum(action.std(0), min_std))

    def norm_state(self, s):
        return (s - self.state_mean) / self.state_std

    def norm_action(self, a):
        return (a - self.action_mean) / self.action_std

    def unnorm_action(self, a):
        return a * self.action_std + self.action_mean

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("state_mean", "state_std", "action_mean", "action_std")}

    @staticmethod
    def from_dict(d):
        return Normalizer(d["state_mean"], d["state_std"], d["action_mean"], d["action_std"])


class ChunkDataset:
    """Samples (images, state, text, action chunk, pad mask) from arrays held in RAM."""

    def __init__(self, arrays: dict, episodes: np.ndarray, text_emb: np.ndarray, task_ids: np.ndarray,
                 normalizer: Normalizer, chunk_size: int, cameras=("front", "wrist")):
        ep = arrays["episode_index"]
        self.mask = np.isin(ep, episodes)
        self.indices = np.where(self.mask)[0]
        self.arrays = arrays
        self.cameras = cameras
        self.K = chunk_size
        self.norm = normalizer
        self.text_emb = text_emb  # (n_unique_tasks, D)
        self.task_ids = task_ids  # (N,) index into text_emb
        # episode end (exclusive) for every frame
        ends = np.zeros(len(ep), dtype=np.int64)
        starts = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1]
        stops = np.r_[starts[1:], len(ep)]
        for s, e in zip(starts, stops):
            ends[s:e] = e
        self.ends = ends
        self.state_n = normalizer.norm_state(arrays["state"]).astype(np.float32)
        self.action_n = normalizer.norm_action(arrays["action"]).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict:
        idx = self.indices[rng.integers(len(self.indices), size=batch_size)]
        return self.get(idx)

    def get(self, idx: np.ndarray) -> dict:
        K = self.K
        offs = idx[:, None] + np.arange(K)[None, :]
        is_pad = offs >= self.ends[idx][:, None]
        offs = np.minimum(offs, self.ends[idx][:, None] - 1)
        imgs = np.stack([self.arrays["images"][c][idx] for c in self.cameras], axis=1)  # B, n, H, W, 3
        return {
            "images": torch.from_numpy(imgs),
            "state": torch.from_numpy(self.state_n[idx]),
            "text": torch.from_numpy(self.text_emb[self.task_ids[idx]]),
            "actions": torch.from_numpy(self.action_n[offs]),
            "is_pad": torch.from_numpy(is_pad),
        }


def to_device(batch: dict, device, augment_shift: int = 0, generator=None) -> dict:
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    imgs = out["images"].permute(0, 1, 4, 2, 3).float() / 255.0  # B, n, 3, H, W
    if augment_shift > 0:
        imgs = random_shift(imgs, augment_shift)
    out["images"] = imgs
    return out


def random_shift(imgs: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ-style random translation by up to ``pad`` pixels (replicate padding)."""
    B, n, C, H, W = imgs.shape
    x = imgs.reshape(B * n, C, H, W)
    x = torch.nn.functional.pad(x, (pad,) * 4, mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (B * n,), device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (B * n,), device=x.device)
    rows = (oy[:, None] + torch.arange(H, device=x.device)[None, :])  # (BN, H)
    cols = (ox[:, None] + torch.arange(W, device=x.device)[None, :])  # (BN, W)
    x = x[torch.arange(B * n, device=x.device)[:, None, None, None],
          torch.arange(C, device=x.device)[None, :, None, None],
          rows[:, None, :, None], cols[:, None, None, :]]
    return x.reshape(B, n, C, H, W)
