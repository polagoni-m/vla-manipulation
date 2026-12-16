"""Timestep x solver x iterations sweep on CPU MuJoCo (scripted baselines + passive tower).

Writes results/contact_suite/sweep/{episodes.jsonl,tower.jsonl,summary.csv,config.json}.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from vlam.contact import probes
from vlam.contact.env import ContactEnv

DTS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
SOLVERS = ["newton", "cg", "pgs"]
ITERS = [1, 4, 20, 100]
TASKS = ["peg_in_hole", "stack3", "drawer"]


def run_cell(args):
    task, dt, solver, iters, seeds = args
    opt = dict(timestep=dt, solver=solver, iterations=iters)
    if task == "tower":
        r = probes.tower_settle(opt)
        r.update(task="tower", solver=solver, iterations=iters)
        return [r]
    env = ContactEnv(task, opt)
    out = []
    for s in seeds:
        r = env.rollout(s)
        r.pop("dr")
        r.update(solver=solver, iterations=iters)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/contact_suite/sweep")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    jobs = [(t, dt, s, it, seeds) for t in TASKS + ["tower"] for dt, s, it in itertools.product(DTS, SOLVERS, ITERS)]
    cfg = {"dts": DTS, "solvers": SOLVERS, "iterations": ITERS, "tasks": TASKS + ["tower"], "seeds": seeds,
           "ls_iterations": 10, "integrator": "implicitfast", "cone": "pyramidal",
           "mujoco": mujoco.__version__, "python": platform.python_version(), "workers": a.workers,
           "note": "wall_s is per-episode physics time measured inside worker processes running in parallel"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_cell, jobs)):
            rows.extend(res)
            if i % 20 == 0:
                print(f"[{time.time() - t0:7.1f}s] {i + 1}/{len(jobs)} cells", flush=True)
    rows.sort(key=lambda r: (r["task"], r["timestep"], r["solver"], r["iterations"], r.get("seed", 0)))
    with open(out / "episodes.jsonl", "w") as f:
        for r in rows:
            if r["task"] != "tower":
                f.write(json.dumps(r) + "\n")
    with open(out / "tower.jsonl", "w") as f:
        for r in rows:
            if r["task"] == "tower":
                f.write(json.dumps(r) + "\n")
    # summary per (task, dt, solver, iterations)
    keys = sorted({(r["task"], r["timestep"], r["solver"], r["iterations"]) for r in rows if r["task"] != "tower"})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "dt_ms", "solver", "iterations", "n", "success", "unstable", "pen_max_mm",
                    "pen_mean_mm", "solver_iter_mean", "us_per_step"])
        for k in keys:
            rs = [r for r in rows if (r["task"], r["timestep"], r["solver"], r["iterations"]) == k]
            w.writerow([k[0], 1e3 * k[1], k[2], k[3], len(rs), sum(r["success"] for r in rs),
                        sum(r["unstable"] for r in rs), round(max(r["pen_max_mm"] for r in rs), 3),
                        round(float(np.mean([r["pen_mean_mm"] for r in rs])), 4),
                        round(float(np.mean([r["solver_iter_mean"] for r in rs])), 2),
                        round(1e6 * sum(r["wall_s"] for r in rs) / sum(r["n_steps"] for r in rs), 2)])
    print(f"done in {time.time() - t0:.1f}s, {len(rows)} rows -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
