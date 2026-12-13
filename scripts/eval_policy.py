"""Per-skill success rates over seeded trials for the scripted expert or a trained policy.

Usage:
  python scripts/eval_policy.py --controller expert --out results/eval/expert
  python scripts/eval_policy.py --controller policy --ckpt ~/data/vla/ckpt/act_v1/last.pt --out results/eval/act_v1
Eval seeds start at 100000 and never overlap demo seeds (0..~1500) or expert tuning seeds (1000-1029).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

SKILLS = ["pick_place", "stack", "push", "open_drawer"]
_W = {}


def eval_seed(seed_base: int, skill: str, k: int) -> int:
    return seed_base + SKILLS.index(skill) * 1000 + k


def _init(controller, ckpt, device, image_size):
    from vlam.envs.tabletop import TabletopEnv

    _W["env"] = TabletopEnv(image_size=image_size, render=(controller == "policy"))
    _W["runner"] = None
    if controller == "policy":
        from vlam.policy.runner import PolicyRunner

        _W["runner"] = PolicyRunner(os.path.expanduser(ckpt), device=device,
                                    cache_dir=os.path.expanduser("~/models/hf"))
    _W["controller"] = controller


def _job(args):
    from vlam.envs.tasks import sample_task
    from vlam.eval.rollout import run_skill

    skill, k, seed = args
    env = _W["env"]
    env.reset(seed=seed)
    rng = np.random.default_rng(seed + 7919)
    task = sample_task(rng, env.colors_present(), skill)
    t0 = time.time()
    r = run_skill(env, task, _W["controller"], runner=_W["runner"])
    return {"skill": skill, "trial": k, "seed": seed, "task": task.to_dict(), "instruction": task.instruction(0),
            **r, "wall_s": round(time.time() - t0, 2)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["expert", "policy"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--skills", default=",".join(SKILLS))
    ap.add_argument("--seed-base", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--image-size", type=int, default=96)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    skills = a.skills.split(",")
    jobs = [(s, k, eval_seed(a.seed_base, s, k)) for s in skills for k in range(a.trials)]
    ctx = get_context("spawn")
    rows = []
    t0 = time.time()
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.controller, a.ckpt, a.device, a.image_size)) as pool:
        for r in pool.imap_unordered(_job, jobs):
            rows.append(r)
            print(f"{r['skill']:12s} {r['trial']:3d} {'OK ' if r['success'] else 'FAIL'} {r['failure'] or ''}", flush=True)
    rows.sort(key=lambda r: (skills.index(r["skill"]), r["trial"]))
    with open(out / "trials.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for s in skills:
        rs = [r for r in rows if r["skill"] == s]
        k = sum(r["success"] for r in rs)
        summary[s] = {"successes": k, "trials": len(rs), "success_rate": k / len(rs), "wilson95": wilson(k, len(rs)),
                      "failures": dict(Counter(r["failure"] for r in rs if not r["success"])),
                      "mean_steps": float(np.mean([r["steps"] for r in rs]))}
    k = sum(r["success"] for r in rows)
    summary["all"] = {"successes": k, "trials": len(rows), "success_rate": k / len(rows), "wilson95": wilson(k, len(rows))}
    meta = {"controller": a.controller, "ckpt": a.ckpt, "seed_base": a.seed_base, "trials_per_skill": a.trials,
            "wall_time_s": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "summary": summary}, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
