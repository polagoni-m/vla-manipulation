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


def trace(clamp: float, seed: int = 10000) -> dict:
    """Peg-tip offset from the socket centre every 0.2 s, servo kp x1.2."""
    C.INT_MAX = clamp
    env = ContactEnv("peg_in_hole", dr=CFGS["actuator_gain_hi"])
    env.reset(seed)
    d, rows, done = env.data, [], False
    while not done:
        a = env.scripted_action()
        _, _, done, _ = env.step(a)
        if env._k % 10 == 0:
            rows.append({"t": round(env.t, 2),
                         "target_minus_socket_mm": (1e3 * (a[:3] - d.site_xpos[env.hole_sid])).round(2).tolist(),
                         "tip_minus_socket_mm": (1e3 * (d.site_xpos[env.tip_sid] - d.site_xpos[env.hole_sid])).round(2).tolist()})
    return {"int_max_m": clamp, "seed": seed, "success": env.success(), "rows": rows}


def main():
    jobs = list(itertools.product([0.001, 0.003, 0.005], CFGS))
    with Pool(6) as pool:
        rows = pool.map(job, jobs)
    out = Path("results/contact_suite/controller_ablation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "peg_integral_clamp.json").write_text(json.dumps({"rows": rows}, indent=1))
    (out / "peg_gain_hi_trace.json").write_text(json.dumps([trace(0.001), trace(0.005)], indent=1))
    for r in rows:
        print(r["int_max_m"], r["config"], f"{r['success']}/{r['n']}")


if __name__ == "__main__":
    main()
