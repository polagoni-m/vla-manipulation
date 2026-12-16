"""Throughput of batched MJX rollouts vs N, and the CPU MuJoCo reference.

Steps/s counts physics steps (control ticks x substeps x envs) per second of wall time for
a full scripted episode, controller included, after compilation (timed on a second run).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import jax
import mujoco
import numpy as np

TASKS = ["peg_in_hole", "stack3", "drawer"]


def _cpu_job(args):
    from vlam.contact.env import ContactEnv
    task, seeds = args
    env = ContactEnv(task, track_contacts=False)
    t0 = time.perf_counter()
    steps = phys = 0
    for s in seeds:
        m = env.rollout(s)
        steps += m["n_steps"]
        phys += m["wall_s"]
    return steps, time.perf_counter() - t0, phys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="1,4,16,64,256,1024")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--impl", default="jax")
    ap.add_argument("--cpu-workers", type=int, default=6)
    ap.add_argument("--cpu-seeds", type=int, default=48)
    ap.add_argument("--cpu-only", action="store_true", help="redo only the CPU reference in an existing report")
    ap.add_argument("--out", default="results/contact_suite/mjx_throughput")
    a = ap.parse_args()
    from vlam.contact.mjx_rollout import MjxRollout

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = jax.devices()[0]
    prev = out / f"throughput_{a.impl}.json"
    report = json.loads(prev.read_text()) if a.cpu_only and prev.exists() else {
        "device": str(dev), "impl": a.impl, "jax": jax.__version__, "mujoco": mujoco.__version__,
        "note": "GPU shared with other jobs; XLA memory fraction capped", "mjx": {}, "cpu": {}}
    for task in a.tasks.split(","):
        rows = []
        r = None if a.cpu_only else MjxRollout(task, impl=a.impl)
        for n in ([] if a.cpu_only else [int(x) for x in a.ns.split(",")]):
            seeds = list(range(40000, 40000 + n))
            init = r.initial(seeds)
            try:
                t0 = time.time()
                r.run(seeds, record=False, init=init)  # compile + first run
                first = time.time() - t0
                res = r.run(seeds, record=False, init=init)
            except Exception as e:  # e.g. out of memory: record and stop growing N
                rows.append({"n": n, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                print(task, n, "ERROR", type(e).__name__, flush=True)
                report["mjx"][task] = rows
                break
            steps = n * res["ticks"] * res["n_sub"]
            succ = r.success(seeds, res["qpos_final"])
            stats = dev.memory_stats() or {}
            rows.append({"n": n, "wall_s": res["wall_s"], "first_run_s": first, "steps": steps,
                         "steps_per_s": steps / res["wall_s"], "success": int(sum(succ)),
                         "peak_bytes_in_use": stats.get("peak_bytes_in_use"),
                         "bytes_limit": stats.get("bytes_limit")})
            print(task, n, f"{steps / res['wall_s']:.0f} steps/s", f"succ {sum(succ)}/{n}", flush=True)
            report["mjx"][task] = rows
            (out / f"throughput_{a.impl}.json").write_text(json.dumps(report, indent=1))  # partial
        # CPU MuJoCo reference: 1 process, and a pool of worker processes
        seeds = list(range(40000, 40000 + a.cpu_seeds))
        steps, wall, phys = _cpu_job((task, seeds[:12]))
        chunks = [seeds[i::a.cpu_workers] for i in range(a.cpu_workers)]
        t0 = time.time()
        with Pool(a.cpu_workers) as pool:
            res = pool.map(_cpu_job, [(task, c) for c in chunks if c])
        pwall = time.time() - t0
        psteps = sum(x[0] for x in res)
        # rollouts only (process start-up, imports and model build excluded): the slowest worker's time
        report["cpu"][task] = {"single_steps_per_s": steps / wall, "single_physics_only_steps_per_s": steps / phys,
                               "pool_workers": a.cpu_workers, "pool_episodes": len(seeds),
                               "pool_steps_per_s": psteps / max(x[1] for x in res),
                               "pool_steps_per_s_incl_startup": psteps / pwall}
        print(task, "cpu", report["cpu"][task], flush=True)
    (out / f"throughput_{a.impl}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
