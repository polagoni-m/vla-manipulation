"""Debug failed domain-randomised episodes by deterministic replay.

For every failed episode of the ``full`` DR configuration in
results/contact_suite/baselines/episodes.jsonl: replay the logged draw twice (the
trajectory hash must match), then replay it with one DR factor at a time reset to nominal,
and with simulator option changes, to find what the failure depends on.
Writes results/contact_suite/replay/replay.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from vlam.contact.dr import PHYS_KEYS
from vlam.contact.env import ContactEnv

OPTION_FIXES = {"dt_1ms": {"timestep": 0.001}, "elliptic": {"cone": "elliptic"}, "pgs": {"solver": "pgs"},
                "iterations_100": {"iterations": 100}}


def run(task, draw, option=None):
    env = ContactEnv(task, option)
    traj = []
    m = env.rollout(0, draw=draw, record=lambda e: traj.append(e.data.qpos.copy()))
    h = hashlib.sha256(np.ascontiguousarray(np.stack(traj)).tobytes()).hexdigest()[:16]
    return {"success": m["success"], "unstable": m["unstable"], "hash": h}


def investigate(ep):
    task, draw = ep["task"], ep["dr"]
    out = {"task": task, "seed": ep["seed"], "draw": draw, "logged": {"success": ep["success"],
                                                                      "unstable": ep["unstable"]}}
    a, b = run(task, draw), run(task, draw)
    out["replay"] = a
    out["replay_identical"] = a["hash"] == b["hash"]
    out["reset_one_factor"] = {}
    for k in PHYS_KEYS:
        d = dict(draw)
        d[k] = 1.0
        out["reset_one_factor"][k] = run(task, d)
    if task == "stack3":
        d = dict(draw)
        d["block_yaw"] = [0.0, 0.0, 0.0]
        out["reset_one_factor"]["block_yaw"] = run(task, d)
    out["option_fixes"] = {k: run(task, draw, v) for k, v in OPTION_FIXES.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="results/contact_suite/baselines/episodes.jsonl")
    ap.add_argument("--out", default="results/contact_suite/replay")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    eps = [json.loads(line) for line in open(a.episodes)]
    failed = [e for e in eps if e["config"] == "full" and not e["success"]]
    with Pool(a.workers) as pool:
        rows = pool.map(investigate, failed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.json").write_text(json.dumps({"n_failed": len(failed), "option_fixes": OPTION_FIXES,
                                                 "rows": rows}, indent=1))
    for r in rows:
        fixes = [k for k, v in {**r["reset_one_factor"], **r["option_fixes"]}.items() if v["success"]]
        print(r["task"], r["seed"], "unstable" if r["replay"]["unstable"] else "failed",
              "identical" if r["replay_identical"] else "NOT identical", "fixed by:", fixes)


if __name__ == "__main__":
    main()
