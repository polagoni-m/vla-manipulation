"""Speed AND task success before and after each change to the MuJoCo Warp environment.

``steps``    cumulative: from a direct port to the shipped configuration, one change at a time.
``options``  one change at a time applied to the shipped configuration, including the ones that
             did not help or were rejected because of what they do to the tasks. Settings that
             also exist in C MuJoCo are run there as well, separately (``--cpu-check``, success only).

Each row: whole-environment steps/s ("full" ranges, one episode per repeat), device memory, and
the outcome of the same randomized "wide" episodes, paired with the shipped configuration.

    python scripts/gpu_scale/improvements.py --n 2048
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from vlam.clock import now
from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale.api import OVERFLOW, SOLVER_LIMIT, UNSTABLE
from vlam.scale.stats import RESULTS, disk_guard, gpu_query, newcombe, rate, save_json, spread, system_info

BIG = dict(nconmax=64, njmax=256)
NAIVE = dict(lean=False, disable=(), reset_forward=True, fetch=True, **BIG)
STEPS = [("direct port", {}),
         ("no host transfer per tick", {"fetch": False}),
         ("no visual geometry in the model", {"lean": True}),
         ("analytic box-box contacts", {"disable": ("NATIVECCD",)}),
         ("reset without a forward pass", {"reset_forward": False}),
         ("buffers sized from measurements", {"nconmax": None, "njmax": None})]
OPTIONS = [("library default buffers", {"nconmax": 48, "njmax": 64}, False),
           ("10 control ticks per graph", {"graph_ticks": 10}, False),
           ("sweep-and-prune broadphase", {"mjw_options": {"broadphase": 1}}, False),
           ("solver iterations 20 -> 5", {"option": {"iterations": 5}}, True),
           ("solver iterations 20 -> 2", {"option": {"iterations": 2}}, True),
           ("solver iterations 20 -> 1", {"option": {"iterations": 1}}, True),
           ("line search 10 -> 4", {"option": {"ls_iterations": 4}}, True),
           ("CG instead of Newton", {"option": {"solver": "cg"}}, True),
           ("timestep 2 -> 4 ms", {"option": {"timestep": 0.004}}, True),
           ("timestep 2 -> 10 ms", {"option": {"timestep": 0.010}}, True),
           ("contact tracking every step", {"track": "step"}, False)]


def measure(task, cfg, n, episodes, repeats, ref, seed=300):
    disk_guard()
    cfg = dict(cfg)
    fetch = cfg.pop("fetch", False)
    track = cfg.pop("track", "off")
    with make_env(task, "warp", n, ranges="full", track=track, **cfg) as env:
        env.reset()

        def once():
            t = now()
            if fetch:
                for _ in range(env.tm.ticks):
                    env.step()
            else:
                env.run(env.tm.ticks)
            env.sync()
            return n * env.tm.ticks * env.tm.dt * env.tm.n_sub / (now() - t), env.tm.dt

        once()
        sim = [once() for _ in range(repeats)]
    # simulated seconds per second divided by the timestep = physics steps per second
    out = {"steps_per_s": spread([a / dt for a, dt in sim]), "sim_seconds_per_s": spread([a for a, _ in sim])}
    with make_env(task, "warp", n, ranges="wide", seed=seed, track="off", **cfg) as env:
        r = env.run_episodes(episodes)
    out.update(outcome(r, ref))
    return out, r


def outcome(r, ref):
    n, f = len(r["success"]), r["flags"]
    out = {"success": rate(r["success"].sum(), n), "overflow": int((f & OVERFLOW > 0).sum()),
           "unstable": int((f & UNSTABLE > 0).sum()), "solver_limit": int((f & SOLVER_LIMIT > 0).sum())}
    if ref is not None:
        x, y = ref["success"].astype(bool), r["success"].astype(bool)
        lo, hi = newcombe(int(y.sum()), n, int(x.sum()), n)
        out["vs_shipped"] = {"flips": int((x != y).sum()), "lost": int((x & ~y).sum()), "gained": int((~x & y).sum()),
                             "difference_ci": [round(lo, 4), round(hi, 4)]}
    return out


def cpu_check(a):
    """Add the C MuJoCo outcome of the settings that exist there too (success only, no timing)."""
    res = json.loads(Path(a.out).read_text())
    res["cpu_system"] = system_info()
    for task in a.tasks.split(","):
        def cpu(cfg):
            with make_env(task, "cpu", a.workers * 64, ranges="wide", seed=300, track="off", workers=a.workers, **cfg) as e:
                return e.run_episodes(res["args"]["episodes"])

        ref, rows = cpu({}), res["tasks"][task]
        rows["cpu_shipped"] = outcome(ref, None)
        for name, change, on_cpu in OPTIONS:
            if on_cpu:
                row = next(r for r in rows["options"] if r["name"] == name)
                row["cpu_same_setting"] = outcome(cpu(change), ref)
                print(task, name, row["cpu_same_setting"], flush=True)
                save_json(a.out, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--episodes", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(RESULTS / "improvements.json"))
    ap.add_argument("--cpu-check", action="store_true", help="add C MuJoCo success rates to an existing result file")
    a = ap.parse_args()
    if a.cpu_check:
        return cpu_check(a)
    # Written after every configuration; an existing file is continued.
    out = Path(a.out)
    args = {k: getattr(a, k) for k in ("n", "episodes", "repeats")}
    res = json.loads(out.read_text()) if out.exists() else {"system": system_info(), "note": a.note, "args": args, "tasks": {}}
    if res["args"] != args:
        raise SystemExit(f"{out} was made with {res['args']}")

    def show(task, name, m):
        v = m.get("vs_shipped", {})
        print(f"{task:12s} {name:34s} {m['steps_per_s']['median']:>11,.0f} steps/s  sim {m['sim_seconds_per_s']['median']:>7,.0f}"
              f"  success {m['success']['rate']:.3f} flips {v.get('flips')} overflow {m['overflow']} unstable {m['unstable']}", flush=True)

    for task in a.tasks.split(","):
        rows = res["tasks"].setdefault(task, {"steps": [], "options": []})
        jobs, cfg = [], dict(NAIVE)
        for name, change in STEPS:
            cfg.update(change)
            jobs.append(("steps", name, dict(cfg)))
        jobs += [("options", name, change) for name, change, _ in OPTIONS]
        jobs = [j for j in jobs if all(r["name"] != j[1] for r in rows[j[0]])]
        if not jobs and "shipped" in rows:
            continue
        random.Random(1).shuffle(jobs)      # so that temperature drift does not follow the order of the changes
        m, ref = measure(task, {}, a.n, a.episodes, a.repeats, None)
        rows.setdefault("shipped", m)
        show(task, "shipped", m)
        for kind, name, conf in jobs:
            m, _ = measure(task, conf, a.n, a.episodes, a.repeats if kind == "steps" else min(a.repeats, 3), ref)
            rows[kind].append({"name": name, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in conf.items()},
                               "gpu_temp_c": gpu_query("temperature.gpu")[0], **m})
            order = [x[0] for x in (STEPS if kind == "steps" else OPTIONS)]
            rows[kind].sort(key=lambda r: order.index(r["name"]))
            show(task, name, m)
            save_json(out, res)


if __name__ == "__main__":
    main()
