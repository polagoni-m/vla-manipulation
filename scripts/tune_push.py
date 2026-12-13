"""Sweep the scripted pusher height on tuning seeds 1000-1029 (disjoint from eval seeds).

Usage: python scripts/tune_push.py --out results/expert_tuning/push_height_sweep.json
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def run(z, seeds=range(1000, 1030)):
    import vlam.expert.scripted as X
    from vlam.envs.tabletop import TabletopEnv
    from vlam.envs.tasks import check_success, sample_task

    X.PUSH_Z = z
    env = TabletopEnv(render=False)
    ok = 0
    for s in seeds:
        env.reset(seed=s)
        task = sample_task(env.rng, env.colors_present(), "push")
        ex = X.ScriptedExpert(env, task)
        for _ in range(200):
            a = ex.act()
            if ex.done:
                break
            env.step(a)
        ok += bool(check_success(env, task))
    return {"push_z": z, "successes": ok, "trials": len(seeds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/expert_tuning/push_height_sweep.json")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    zs = [0.022, 0.030, 0.036, 0.042, 0.045, 0.048, 0.054]
    with Pool(a.workers) as p:
        res = p.map(run, zs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"seeds": "1000-1029", "note": "push expert success vs TCP height while pushing; 0.045 chosen",
               "results": res}, open(a.out, "w"), indent=2)
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
