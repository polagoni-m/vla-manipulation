"""Contact instability cases (CPU MuJoCo): tunnelling, peg jamming, drawer stick-slip,
creep on a ramp. Writes results/contact_suite/instability/<case>.json."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

from vlam.contact import probes as P

DTS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]


def _proj(a):
    return P.projectile(*a)


def _peg(a):
    kind, kw, seed = a
    r = P.peg_variant(seed, **kw)
    r["case"] = kind
    r.update({k: v for k, v in kw.items() if k != "option"})
    if "option" in kw:
        r.update(kw["option"])
    return r


def _drawer(a):
    kw, seed, keep = a
    r = P.drawer_profile(seed, **kw)
    r.update({k: v for k, v in (kw.get("option") or {}).items()})
    if not keep:
        for k in ("t", "opening", "rate"):
            r.pop(k)
    return r


def _slope(kw):
    return P.slope_creep(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/contact_suite/instability")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cases", default="tunnel,peg,drawer,slope")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = a.cases.split(",")
    seeds = [60000, 60001, 60002, 60003, 60004]
    with Pool(a.workers) as pool:
        if "tunnel" in cases:
            t0 = time.time()
            for tc, fname in ((0.02, "tunnelling.json"), (0.004, "tunnelling_tc0.004.json")):
                grid = [(dt, v, 0.004, "newton", 20, tc) for dt, v in itertools.product(DTS, [0.5, 1.0, 2.0, 5.0, 10.0])]
                rows = pool.map(_proj, grid)
                (out / fname).write_text(json.dumps({"wall_mm": 4.0, "cube_mm": 40, "solver": "newton",
                                                     "timeconst": tc, "rows": rows}, indent=1))
            print("tunnel", time.time() - t0, flush=True)
        if "peg" in cases:
            t0 = time.time()
            jobs = []
            for off, mu in itertools.product([0.0, 0.0005, 0.001, 0.002, 0.003, 0.004], [0.1, 0.3, 0.6, 1.0]):
                jobs += [("jam_map", {"offset": (off, 0.0), "friction": mu}, s) for s in seeds]
            for dt, cl in itertools.product([0.001, 0.002, 0.005, 0.01, 0.02], [0.0001, 0.00025, 0.0005, 0.001, 0.002]):
                jobs += [("clearance_dt", {"option": {"timestep": dt}, "clearance": cl}, s) for s in seeds]
            for dt in DTS:
                jobs += [("press", {"option": {"timestep": dt}, "depth": 0.06, "err_max": 0.05}, s) for s in seeds[:3]]
            rows = pool.map(_peg, jobs)
            (out / "peg.json").write_text(json.dumps({"rows": rows}))
            print("peg", time.time() - t0, flush=True)
        if "drawer" in cases:
            t0 = time.time()
            jobs = []
            for fl, dt, sol in itertools.product([0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0], [0.0005, 0.002, 0.01],
                                                 ["newton", "pgs"]):
                keep = sol == "newton" and dt == 0.002
                jobs += [({"frictionloss": fl, "option": {"timestep": dt, "solver": sol}}, s, keep and s == seeds[0])
                         for s in seeds]
            rows = pool.map(_drawer, jobs)
            (out / "drawer_stick_slip.json").write_text(json.dumps({"rows": rows}))
            print("drawer", time.time() - t0, flush=True)
        if "slope" in cases:
            t0 = time.time()
            jobs = []
            for dt, sol, cone in itertools.product(DTS[:-1], ["newton", "pgs"], ["pyramidal", "elliptic"]):
                jobs.append(dict(dt=dt, solver=sol, cone=cone))
            for imp in [1.0, 10.0, 100.0]:
                jobs.append(dict(dt=0.002, cone="elliptic", impratio=imp))
                jobs.append(dict(dt=0.002, cone="pyramidal", impratio=imp))
            for it in [1, 4, 20, 100]:
                jobs.append(dict(dt=0.002, solver="pgs", iterations=it))
            rows = pool.map(_slope, jobs)
            (out / "slope_creep.json").write_text(json.dumps({"angle_deg": 20, "mu": 0.8, "rows": rows}, indent=1))
            print("slope", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
