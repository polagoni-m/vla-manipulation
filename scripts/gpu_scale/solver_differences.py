"""Which numerical differences between C MuJoCo and MuJoCo Warp explain their different outcomes?

C MuJoCo is run with one property of MuJoCo Warp at a time. No GPU is used.

* ``truncated``  the solver stopped early (few iterations, few line-search steps, CG). With the
                 implicitfast integrator C MuJoCo integrates the force qfrc_smooth + qfrc_constraint,
                 MuJoCo Warp the product M * qacc. At the solver's optimum the two are equal, before
                 it they are not. C MuJoCo is run both ways on the "wide" episodes of
                 improvements.py (seed 300).
* ``peg``        all peg-in-hole episodes of robustness.py: C MuJoCo with Warp's solver tolerance,
                 with its integrated force, and with qpos and qvel rounded to float32 before every
                 step, each compared with the stored outcomes of both simulators.

``split step`` is the control: the same step made of mj_forward and mj_implicit, unchanged.

    python scripts/gpu_scale/solver_differences.py --workers 4      # continues an existing file
"""

import argparse
import json
import multiprocessing as mp
import multiprocessing.connection
import tempfile
import types
from pathlib import Path

import mujoco
import numpy as np

from vlam.clock import now
from vlam.scale import cpu_env, make_env
from vlam.scale import params as P
from vlam.scale.api import UNSTABLE
from vlam.scale.stats import RESULTS, disk_guard, paired_interval, rate, save_json, system_info

CHUNK = 64
WARP_TOLERANCE = 1e-6       # mujoco_warp/_src/io.py raises opt.tolerance to at least this value
TRUNCATED = [("stack3", "solver iterations 20 -> 5", {"iterations": 5}), ("stack3", "solver iterations 20 -> 2", {"iterations": 2}),
             ("stack3", "solver iterations 20 -> 1", {"iterations": 1}), ("stack3", "line search 10 -> 4", {"ls_iterations": 4}),
             ("stack3", "CG instead of Newton", {"solver": "cg"}), ("peg_in_hole", "solver iterations 20 -> 2", {"iterations": 2}),
             ("peg_in_hole", "line search 10 -> 4", {"ls_iterations": 4}), ("stack3", "shipped", {})]
PEG = [("Warp's solver tolerance", ("tolerance",)), ("Warp's integrated force", ("force",)), ("state rounded to float32", ("float32",)),
       ("all three", ("tolerance", "force", "float32"))]


def stepper(props):
    """mj_step(m, d, n) for the implicitfast integrator, with the given properties of Warp. The
    three checks are those of mj_step: a diverged environment is reset and counted as unstable."""
    def step(m, d, n):
        ma = np.zeros(m.nv)
        for _ in range(n):
            if "float32" in props:
                d.qpos[:] = d.qpos.astype(np.float32)
                d.qvel[:] = d.qvel.astype(np.float32)
            mujoco.mj_checkPos(m, d)
            mujoco.mj_checkVel(m, d)
            mujoco.mj_forward(m, d)
            mujoco.mj_checkAcc(m, d)
            if "force" in props:      # the integrator uses qfrc_smooth + qfrc_constraint
                mujoco.mj_mulM(m, d, ma, d.qacc)
                d.qfrc_constraint[:] = ma - d.qfrc_smooth
            mujoco.mj_implicit(m, d)
    return step


FAILED, SUCCEEDED, CRASHED, TIMEOUT = range(4)


def _episodes(path, task, seed, ids, option, props):
    """Runs in its own process and writes the outcome of each episode to ``path``."""
    if props is not None:       # this process belongs to one configuration only
        cpu_env.mujoco = types.SimpleNamespace(**{**vars(mujoco), "mj_step": stepper(props)})

    def edit(m):
        if props and "tolerance" in props:
            m.opt.tolerance = WARP_TOLERANCE

    env = make_env(task, "cpu", len(ids), ranges="wide", seed=seed, track="off", workers=0, auto_reset=False, option=option, edit=edit)
    env.reset(params=P.sample(np, task, seed, ids, P.WIDE))
    env.run(env.tm.ticks)
    r = env.drain()
    np.save(path, np.stack([r["success"].astype(np.int8), (r["flags"] & UNSTABLE > 0).astype(np.int8)]))


def outcomes(task, seed, n, option, props, workers, limit, target=_episodes):
    """Outcome code and instability flag of episodes 0..n-1.

    One process per group of episodes. A group whose process dies or exceeds ``limit`` seconds is
    split until the episode responsible is alone; it is recorded as CRASHED or TIMEOUT."""
    ctx = mp.get_context("spawn")
    code, unstable = np.full(n, CRASHED, dtype=np.int8), np.zeros(n, dtype=bool)
    todo = [p for p in np.array_split(np.arange(n), max(n // CHUNK, 1))][::-1]
    running, done, told = [], 0, now()
    with tempfile.TemporaryDirectory() as tmp:
        k = 0
        while todo or running:
            while todo and len(running) < workers:
                disk_guard()
                ids, path, k = todo.pop(), Path(tmp) / f"{k}.npy", k + 1
                p = ctx.Process(target=target, args=(str(path), task, seed, ids, option, props))
                p.start()
                running.append((p, ids, path, now()))
            mp.connection.wait([p.sentinel for p, *_ in running], timeout=5)
            for item in list(running):
                p, ids, path, t0 = item
                late = p.is_alive() and now() - t0 > limit
                if p.is_alive() and not late:
                    continue
                if late:
                    p.kill()
                p.join()
                running.remove(item)
                if not late and p.exitcode == 0 and path.exists():
                    code[ids], unstable[ids] = np.load(path)
                    done += len(ids)
                elif len(ids) > 1:
                    print(f"  process {'timed out' if late else f'died (exit code {p.exitcode})'}, splitting {len(ids)} episodes", flush=True)
                    todo += [h for h in np.array_split(ids, min(8, len(ids)))]
                else:
                    code[ids] = TIMEOUT if late else CRASHED
                    done += 1
            if now() - told > 30:
                told = now()
                print(f"  {done}/{n} episodes, {len(running)} processes", flush=True)
    return code, unstable


def summary(code, unstable):
    return {**rate((code == SUCCEEDED).sum(), len(code)), "unstable": int(unstable.sum()), "crashed": int((code == CRASHED).sum()),
            "timeout": int((code == TIMEOUT).sum())}


def compare(a, b):
    """Paired difference a - b in success, with its 95 % interval."""
    n, only_a, only_b = len(a), int((a & ~b).sum()), int((~a & b).sum())
    lo, hi = paired_interval(only_a, only_b, n)
    return {"differ": only_a + only_b, "only_first": only_a, "only_second": only_b,
            "difference": round((only_a - only_b) / n, 6), "ci": [round(lo, 6), round(hi, 6)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4096, help="of the truncated-solver part")
    ap.add_argument("--peg-episodes", type=int, default=0, help="0: all episodes of robustness.py")
    ap.add_argument("--limit", type=float, default=600, help="seconds allowed for one group of episodes")
    ap.add_argument("--out", default=str(RESULTS / "solver_differences.json"))
    a = ap.parse_args()
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {"system": system_info(), "backend": "C MuJoCo", "truncated": [], "peg": {}}

    done = {(r["task"], r["name"]) for r in res["truncated"]}
    for task, name, option in TRUNCATED:
        if (task, name) in done:
            continue
        x = {k: outcomes(task, 300, a.episodes, option, p, a.workers, a.limit) for k, p in (("mj_step", None), ("split_step", ()), ("force", ("force",)))}
        row = {"task": task, "name": name, "option": option, "seed": 300, **{k: summary(*v) for k, v in x.items()},
               "split_step_differs_from_mj_step": int((x["mj_step"][0] != x["split_step"][0]).sum())}
        res["truncated"].append(row)
        print(row, flush=True)
        save_json(out, res)

    z = np.load(RESULTS / "robustness_peg_in_hole.npz")
    n = a.peg_episodes or len(z["gpu_flags"])
    warp, c = (np.unpackbits(z[k])[:n].astype(bool) for k in ("gpu_success", "cpu_success"))
    peg = res["peg"] = res["peg"] or {"seed": 2026, "episodes": n, "shipped_minus_warp": compare(c, warp), "rows": []}
    apart = c != warp
    for name, props in [("split step", ()), *PEG]:
        if any(r["name"] == name for r in peg["rows"]):
            continue
        code, unstable = outcomes("peg_in_hole", 2026, n, {}, props, a.workers, a.limit)
        x = code == SUCCEEDED
        row = {"name": name, "properties": list(props), "success": summary(code, unstable), "minus_warp": compare(x, warp), "minus_shipped_c": compare(x, c),
               "of_the_differing_episodes_now_as_warp": int((x == warp)[apart].sum()), "differing_episodes": int(apart.sum()),
               "of_the_agreeing_episodes_now_different": int((x != warp)[~apart].sum())}
        peg["rows"].append(row)
        print(row, flush=True)
        save_json(out, res)


if __name__ == "__main__":
    main()
