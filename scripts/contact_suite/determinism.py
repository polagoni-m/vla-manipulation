"""Determinism checks: is the same seed bit-identical?

CPU MuJoCo (``--mode cpu``): each task, nominal and full DR, the same seed twice in one
process and once in a fresh subprocess; trajectories compared bit for bit (SHA-256 of the
qpos trajectory bytes).

MJX (``--mode mjx``, run per backend / XLA flag setting): the same batch twice, and the
same seed placed in batches of different size (N = 1, 8, 64) and positions.

Writes results/contact_suite/determinism/<name>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

TASKS = ["peg_in_hole", "stack3", "drawer"]


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def cpu_traj(task: str, seed: int, dr: str) -> tuple[str, dict]:
    from vlam.contact.dr import DRConfig
    from vlam.contact.env import ContactEnv
    env = ContactEnv(task, dr=DRConfig.full() if dr == "full" else DRConfig.nominal())
    traj = []
    m = env.rollout(seed, record=lambda e: traj.append(np.concatenate([e.data.qpos, e.data.qvel])))
    return sha(np.stack(traj)), m


def mode_cpu(out: Path):
    rep = {"mode": "cpu", "cases": []}
    for task in TASKS:
        for dr in ("nominal", "full"):
            for seed in (50000, 50001):
                h1, m1 = cpu_traj(task, seed, dr)
                h2, _ = cpu_traj(task, seed, dr)
                code = ("import sys; sys.path.insert(0, 'scripts/contact_suite'); from determinism import cpu_traj; "
                        f"print(cpu_traj('{task}', {seed}, '{dr}')[0])")
                h3 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                    check=True).stdout.strip().splitlines()[-1]
                rep["cases"].append({"task": task, "dr": dr, "seed": seed, "hash_run1": h1, "hash_run2": h2,
                                     "hash_subprocess": h3, "identical": h1 == h2 == h3,
                                     "dr_draw": m1["dr"]})
                print(task, dr, seed, h1, h2, h3, flush=True)
        h_other, _ = cpu_traj(task, 50002, "nominal")
        rep["cases"].append({"task": task, "note": "different seed must differ", "seed": 50002,
                             "hash": h_other})
    rep["all_identical"] = all(c.get("identical", True) for c in rep["cases"])
    (out / "cpu.json").write_text(json.dumps(rep, indent=1))


def mode_mjx(out: Path, name: str, backend: str):
    import jax
    if backend == "cpu":
        jax.config.update("jax_platform_name", "cpu")
    from vlam.contact.mjx_rollout import MjxRollout
    rep = {"mode": "mjx", "name": name, "device": str(jax.devices()[0]),
           "xla_flags": os.environ.get("XLA_FLAGS", ""), "tasks": {}}
    for task in TASKS:
        r = MjxRollout(task)
        probe = 50000
        t = {}
        base8 = list(range(probe, probe + 8))
        a = r.run(base8)
        b = r.run(base8)
        t["repeat_same_batch_identical"] = bool(np.array_equal(a["qpos_traj"], b["qpos_traj"]))
        t["repeat_max_abs_diff"] = float(np.nanmax(np.abs(a["qpos_traj"] - b["qpos_traj"])))
        ref = a["qpos_traj"][0]
        variants = {"n1": [probe], "n8_last": list(range(probe + 1, probe + 8)) + [probe],
                    "n64_first": [probe] + list(range(probe + 100, probe + 163))}
        for k, seeds in variants.items():
            res = r.run(seeds)
            q = res["qpos_traj"][seeds.index(probe)]
            t[f"{k}_identical_to_n8_first"] = bool(np.array_equal(q, ref))
            t[f"{k}_max_abs_diff"] = float(np.nanmax(np.abs(q - ref)))
            t[f"{k}_final_task_state_diff"] = float(np.nanmax(np.abs(q[-1, 7:] - ref[-1, 7:]))) if q.shape[1] > 9 \
                else float(np.nanmax(np.abs(q[-1] - ref[-1])))
        t["hash_n8_first"] = sha(ref)
        rep["tasks"][task] = t
        print(name, task, t, flush=True)
    (out / f"mjx_{name}.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "mjx"], required=True)
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--name", default="gpu")
    ap.add_argument("--out", default="results/contact_suite/determinism")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        mode_cpu(out)
    else:
        mode_mjx(out, a.name, a.backend)


if __name__ == "__main__":
    main()
