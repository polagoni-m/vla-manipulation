"""Frozen instruction encoder.

Default backend: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0) loaded with
plain ``transformers`` and mean pooling -> 384-d unit vectors. The encoder is
never fine-tuned; embeddings of every instruction string are cached.

The ``hash`` backend is a deterministic bag-of-words random projection used in
unit tests / CI so no model download is needed. It is not used for results.
"""

from __future__ import annotations

import hashlib

import numpy as np

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_DIM = 384


class TextEncoder:
    def __init__(self, backend: str = "minilm", device: str = "cpu", cache_dir: str | None = None):
        self.backend = backend
        self.device = device
        self._cache: dict[str, np.ndarray] = {}
        if backend == "minilm":
            from transformers import AutoModel, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(MINILM, cache_dir=cache_dir)
            self.model = AutoModel.from_pretrained(MINILM, cache_dir=cache_dir).to(device).eval()
        elif backend != "hash":
            raise ValueError(backend)

    def _hash_embed(self, text: str) -> np.ndarray:
        v = np.zeros(TEXT_DIM, dtype=np.float32)
        for w in text.lower().split():
            seed = int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little")
            v += np.random.default_rng(seed).standard_normal(TEXT_DIM).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if self.backend == "hash":
                for t in missing:
                    self._cache[t] = self._hash_embed(t)
            else:
                import torch

                with torch.no_grad():
                    enc = self.tok(missing, padding=True, truncation=True, return_tensors="pt").to(self.device)
                    out = self.model(**enc).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy().astype(np.float32)
                for t, e in zip(missing, emb):
                    self._cache[t] = e
        return np.stack([self._cache[t] for t in texts])
