"""Scripted baselines on CPU MuJoCo: nominal physics, full domain randomisation, and
one-factor DR (each physics parameter alone at the low and high end of its full range).

Writes results/contact_suite/baselines/{episodes.jsonl,summary.json}. Every episode line
carries its seed and the full DR draw, so any episode can be replayed exactly.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from vlam.clock import now
from vlam.contact.dr import PHYS_KEYS, DRConfig
from vlam.contact.env import ContactEnv

TASKS = ["peg_in_hole", "stack3", "drawer"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 3), round(c + h, 3))


def configs():
    full = DRConfig.full()
    out = {"nominal": DRConfig.nominal(), "full": full}
    for k in PHYS_KEYS:
        lo, hi = getattr(full, k)
        for tag, v in (("lo", lo), ("hi", hi)):
            out[f"{k}_{tag}"] = dataclasses.replace(DRConfig.nominal(), **{k: (v, v)}, name=f"{k}_{tag}")
    out["pose_only"] = dataclasses.replace(DRConfig.nominal(), object_xy=full.object_xy, object_yaw=full.object_yaw,
                                           name="pose_only")
    return out


def job(args):
    task, name, seeds = args
    env = ContactEnv(task, dr=configs()[name])
    rows = []
    for s in seeds:
        r = env.rollout(s)
        r["config"] = name
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/contact_suite/baselines")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--n-factor", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = configs()
    jobs = []
    for task in TASKS:
        for name in cfgs:
            n = a.n if name in ("nominal", "full") else a.n_factor
            seeds = list(range(a.seed0, a.seed0 + n))
            jobs += [(task, name, seeds[i::5]) for i in range(5)]
    t0 = now()
    with Pool(a.workers) as pool:
        rows = [r for res in pool.map(job, jobs) for r in res]
    rows.sort(key=lambda r: (r["task"], r["config"], r["seed"]))
    with open(out / "episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {"seeds_from": a.seed0, "dr_configs": {k: v.to_dict() for k, v in cfgs.items()}, "results": {}}
    for task in TASKS:
        for name in cfgs:
            rs = [r for r in rows if r["task"] == task and r["config"] == name]
            k = sum(r["success"] for r in rs)
            summ["results"][f"{task}/{name}"] = {
                "n": len(rs), "success": k, "rate": round(k / len(rs), 3), "wilson95": wilson(k, len(rs)),
                "unstable": sum(r["unstable"] for r in rs),
                "pen_max_mm": round(max(r["pen_max_mm"] for r in rs), 3),
                "failed_seeds": [r["seed"] for r in rs if not r["success"]]}
            print(task, name, f"{k}/{len(rs)}", flush=True)
    summ["wall_s"] = round(now() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
