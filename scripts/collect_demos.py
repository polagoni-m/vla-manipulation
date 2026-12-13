"""Collect scripted-expert demonstrations into a LeRobot (v3.0) dataset.

Usage: python scripts/collect_demos.py --config configs/collect.yaml [--episodes-per-skill N] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import yaml

from vlam.data.lerobot_io import DemoWriter
from vlam.data.rollout import collect_episode

_ENV = None


def _worker(args):
    global _ENV
    from vlam.envs.tabletop import TabletopEnv

    seed, skill, noise, prior_prob, image_size, cameras = args
    if _ENV is None:
        _ENV = TabletopEnv(image_size=image_size, cameras=cameras)
    ep = collect_episode(_ENV, seed=seed, skill=skill, noise_std=noise, prior_prob=prior_prob)
    if not ep.success:
        ep.images, ep.states, ep.actions = {}, [], []
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/collect.yaml")
    ap.add_argument("--episodes-per-skill", type=int)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--stats-out", default="results/data/collection_stats.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("episodes_per_skill", "out", "workers"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    out = Path(os.path.expanduser(cfg["out"]))
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cams = tuple(cfg["cameras"])
    writer = DemoWriter(out, cameras=cams, image_size=cfg["image_size"])

    rng = np.random.default_rng(cfg["seed_base"])
    n_target = cfg["episodes_per_skill"]
    skills = cfg["skills"]
    jobs = []
    # Over-provision seeds (expert is not 100% successful); round-robin over skills.
    for k in range(int(n_target * 1.6) + 10):
        for si, skill in enumerate(skills):
            seed = cfg["seed_base"] + k * len(skills) + si
            noise = cfg["noise_std"] if rng.random() < cfg["noise_fraction"] else 0.0
            jobs.append((seed, skill, noise, cfg["prior_prob"], cfg["image_size"], cams))

    kept, tried, fails = Counter(), Counter(), Counter()
    t0 = time.time()
    ctx = get_context("fork")
    with ctx.Pool(cfg["workers"]) as pool:
        for ep in pool.imap(_worker, jobs, chunksize=1):
            sk = ep.task.skill
            if kept[sk] >= n_target:
                continue
            tried[sk] += 1
            if not ep.success:
                fails[sk] += 1
                continue
            writer.add_episode(ep)
            kept[sk] += 1
            if sum(kept.values()) % 50 == 0:
                print(f"[{time.time() - t0:.0f}s] kept {dict(kept)} tried {dict(tried)}", flush=True)
            if all(kept[s] >= n_target for s in skills):
                pool.terminate()
                break
    writer.finalize()
    stats = {
        "dataset_root": str(out),
        "episodes_kept": dict(kept),
        "episodes_attempted": dict(tried),
        "expert_success_rate_during_collection": {s: kept[s] / max(1, tried[s]) for s in skills},
        "note": "attempts include DART-noised and pre-conditioned episodes; failed attempts are discarded",
        "config": cfg,
        "wall_time_s": time.time() - t0,
    }
    Path(a.stats_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(stats, open(a.stats_out, "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
