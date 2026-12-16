"""Soft-contact sensitivity: block solref timeconst vs timestep (refsafe on and off) on the
resting tower, plus stacking success for a few timeconsts. Writes
results/contact_suite/solref/{tower.json,stack.json}."""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

from vlam.contact import probes as P
from vlam.contact.env import ContactEnv

TCS = [0.001, 0.002, 0.004, 0.01, 0.02, 0.05]
DTS = [0.0005, 0.001, 0.002, 0.005, 0.01]


def _tower(a):
    tc, dt, refsafe = a
    r = P.tower_settle({"timestep": dt}, block_solref=[tc, 1.0], refsafe=refsafe)
    r.update(timeconst=tc, refsafe=refsafe)
    return r


def _stack(a):
    tc, dt, seed = a
    env = ContactEnv("stack3", {"timestep": dt})
    import mujoco
    gids = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"block{i}_geom") for i in range(3)]
    env.model.geom_solref[gids, 0] = tc
    env.nominal = type(env.nominal)(env.model)
    r = env.rollout(seed)
    r.pop("dr")
    r.update(timeconst=tc)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/contact_suite/solref")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        rows = pool.map(_tower, list(itertools.product(TCS, DTS, [True, False])))
        (out / "tower.json").write_text(json.dumps({"rows": rows}, indent=1))
        jobs = list(itertools.product(TCS, [0.002, 0.005], range(61000, 61005)))
        rows = pool.map(_stack, jobs)
        (out / "stack.json").write_text(json.dumps({"rows": rows}))
    print("done")


if __name__ == "__main__":
    main()
