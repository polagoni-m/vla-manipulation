"""Speed AND task success before and after each change to the MuJoCo Warp environment.

``steps``    cumulative: from a direct port to the shipped configuration, one change at a time.
``options``  one change at a time applied to the shipped configuration, including the ones that
             did not help or were rejected because of what they do to the tasks. Settings that
             also exist in C MuJoCo are run there as well (success only).

Each row: whole-environment steps/s ("full" ranges, one episode per repeat), device memory, and
the outcome of the same randomized "wide" episodes, paired with the shipped configuration.

    python scripts/gpu_scale/improvements.py --n 4096
"""

import argparse
import time

import numpy as np

from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale.api import OVERFLOW, SOLVER_LIMIT, UNSTABLE
from vlam.scale.stats import RESULTS, newcombe, rate, save_json, spread, system_info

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
    cfg = dict(cfg)
    fetch = cfg.pop("fetch", False)
    track = cfg.pop("track", "off")
    with make_env(task, "warp", n, ranges="full", track=track, **cfg) as env:
        env.reset()

        def once():
            t = time.perf_counter()
            if fetch:
                for _ in range(env.tm.ticks):
                    env.step()
            else:
                env.run(env.tm.ticks)
            env.sync()
            return n * env.tm.ticks * env.tm.dt * env.tm.n_sub / (time.perf_counter() - t), env.tm.dt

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--episodes", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(RESULTS / "improvements.json"))
    a = ap.parse_args()
    res = {"system": system_info(), "note": a.note, "args": {k: v for k, v in vars(a).items() if k != "out"}, "tasks": {}}
    for task in a.tasks.split(","):
        shipped, ref = measure(task, {}, a.n, a.episodes, a.repeats, None)
        rows = {"shipped": shipped, "steps": [], "options": []}
        res["tasks"][task] = rows

        def show(name, m):
            v = m.get("vs_shipped", {})
            print(f"{task:12s} {name:34s} {m['steps_per_s']['median']:>11,.0f} steps/s  sim {m['sim_seconds_per_s']['median']:>7,.0f}"
                  f"  success {m['success']['rate']:.3f} flips {v.get('flips')} overflow {m['overflow']} unstable {m['unstable']}",
                  flush=True)

        show("shipped", shipped)
        cfg = dict(NAIVE)
        for name, change in STEPS:
            cfg.update(change)
            m, _ = measure(task, cfg, a.n, a.episodes, a.repeats, ref)
            rows["steps"].append({"name": name, "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, **m})
            show(name, m)
            save_json(a.out, res)
        cpu_ref = None
        for name, change, on_cpu in OPTIONS:
            m, _ = measure(task, change, a.n, a.episodes, a.repeats, ref)
            if on_cpu:
                def cpu(cfg):
                    with make_env(task, "cpu", a.n, ranges="wide", seed=300, track="off", workers=a.workers, **cfg) as e:
                        return e.run_episodes(a.episodes)
                if cpu_ref is None:
                    cpu_ref = cpu({})
                    rows["cpu_shipped"] = outcome(cpu_ref, ref)
                m["cpu_same_setting"] = outcome(cpu(change), cpu_ref)
            rows["options"].append({"name": name, "config": change, **m})
            show(name, m)
            save_json(a.out, res)
    res["system_after"] = system_info()
    save_json(a.out, res)


if __name__ == "__main__":
    main()
