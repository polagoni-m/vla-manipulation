"""Peg-in-hole under actuator-gain mismatch: integral clamp ablation.

The controller compensates gravity with the *nominal* servo kp. With kp randomised high,
the compensation over-lifts the arm and leaves a few-mm offset that a 1 mm integral clamp
cannot remove. This reruns the peg task with the clamp at 1, 3 and 5 mm for nominal gain,
gain x1.2 and the full DR config (same seeds as the baselines).
Writes results/contact_suite/controller_ablation/peg_integral_clamp.json.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

from vlam.contact import control as C
from vlam.contact.dr import DRConfig
from vlam.contact.env import ContactEnv

CFGS = {"nominal": DRConfig.nominal(),
        "actuator_gain_hi": dataclasses.replace(DRConfig.nominal(), actuator_gain=(1.2, 1.2), name="actuator_gain_hi"),
        "full": DRConfig.full()}


def job(a):
    clamp, name = a
    C.INT_MAX = clamp
    env = ContactEnv("peg_in_hole", dr=CFGS[name])
    n = 50 if name == "full" else 20
    res = [env.rollout(s) for s in range(10000, 10000 + n)]
    return {"int_max_m": clamp, "config": name, "n": n, "success": sum(r["success"] for r in res),
            "failed_seeds": [r["seed"] for r in res if not r["success"]]}


def main():
    jobs = list(itertools.product([0.001, 0.003, 0.005], CFGS))
    with Pool(6) as pool:
        rows = pool.map(job, jobs)
    out = Path("results/contact_suite/controller_ablation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "peg_integral_clamp.json").write_text(json.dumps({"rows": rows}, indent=1))
    for r in rows:
        print(r["int_max_m"], r["config"], f"{r['success']}/{r['n']}")


if __name__ == "__main__":
    main()
