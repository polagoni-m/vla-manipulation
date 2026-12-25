"""Where the time of a MuJoCo Warp physics step goes, by stage, at several batch sizes.

Each stage of ``mujoco_warp.step`` is captured as its own graph and replayed many times from
states taken along an episode; the wall time per replay is measured after waiting for the device.
The whole step is timed the same way, so the sum of the stages can be checked against it. (Timing
single kernels outside a graph was tried first: every launch then costs far more than the kernel,
which hides the differences.)

    python scripts/gpu_scale/profile_warp.py
"""

import argparse

import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src import collision_driver, constraint, forward, solver

from vlam.clock import now
from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale.stats import RESULTS, save_json, system_info


def stages(env, saved):
    m, d = env.m, env.d

    def implicit():     # integrates, so put the state back
        forward.implicit(m, d)
        wp.copy(d.qpos, saved["qpos"])
        wp.copy(d.qvel, saved["qvel"])
        wp.copy(d.qacc_warmstart, saved["warmstart"])

    def step():
        mjw.step(m, d)
        wp.copy(d.qpos, saved["qpos"])
        wp.copy(d.qvel, saved["qvel"])
        wp.copy(d.qacc_warmstart, saved["warmstart"])

    return {"kinematics and inertia": lambda: forward.fwd_kinematics(m, d),
            "collision": lambda: collision_driver.collision(m, d),
            "constraint rows": lambda: constraint.make_constraint(m, d),
            "velocity, actuation, smooth acceleration": lambda: (forward.fwd_velocity(m, d), forward.fwd_actuation(m, d),
                                                                 forward.fwd_acceleration(m, d, factorize=True)),
            "constraint solver": lambda: solver.solve(m, d),
            "integration": implicit, "whole step": step}


def profile(task, n, samples, replays):
    env = make_env(task, "warp", n, ranges="full", track="off")
    env.reset()
    d, total, iters, rows = env.d, {}, [], []
    saved = {"qpos": wp.clone(d.qpos), "qvel": wp.clone(d.qvel), "warmstart": wp.clone(d.qacc_warmstart)}
    marks = np.linspace(0, env.tm.ticks, samples + 2)[1:-1].astype(int)
    done, graphs = 0, {}
    with wp.ScopedDevice(env.device):
        for name, f in stages(env, saved).items():
            with wp.ScopedCapture(env.device) as cap:
                f()
            graphs[name] = cap.graph
        env.reset()
        for mark in marks:
            env.run(int(mark) - done)
            done = int(mark)
            keep = [wp.clone(a) for a in (d.qpos, d.qvel, d.qacc_warmstart)]
            for a, b in zip(saved.values(), keep):
                wp.copy(a, b)
            mjw.step(env.m, d)      # leaves every intermediate result of this state in place
            for a, b in zip((d.qpos, d.qvel, d.qacc_warmstart), keep):
                wp.copy(a, b)
            iters.append(float(d.solver_niter.numpy().mean()))
            rows.append(float(d.nefc.numpy().mean()))
            for name, g in graphs.items():
                for _ in range(3):
                    wp.capture_launch(g)
                env.sync()
                t = now()
                for _ in range(replays):
                    wp.capture_launch(g)
                env.sync()
                total.setdefault(name, []).append(1e6 * (now() - t) / replays)
            for a, b in zip((d.qpos, d.qvel, d.qacc_warmstart), keep):
                wp.copy(a, b)
    env.close()
    us = {k: float(np.mean(v)) for k, v in total.items()}
    whole = us.pop("whole step")
    parts = sum(us.values())
    return {"n": n, "states": len(marks), "whole_step_us": round(whole, 1), "sum_of_stages_us": round(parts, 1),
            "stage_us": {k: round(v, 1) for k, v in us.items()}, "share_pct": {k: round(100 * v / parts, 1) for k, v in us.items()},
            "mean_solver_iterations": round(float(np.mean(iters)), 2), "mean_constraint_rows": round(float(np.mean(rows)), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="16,1024,8192")
    ap.add_argument("--samples", type=int, default=10, help="states along the episode")
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(RESULTS / "profile_warp.json"))
    a = ap.parse_args()
    res = {"system": system_info(), "note": a.note, "tasks": {}}
    for task in a.tasks.split(","):
        res["tasks"][task] = []
        for n in a.sizes.split(","):
            res["tasks"][task].append(profile(task, int(n), a.samples, a.replays))
            print(task, res["tasks"][task][-1], flush=True)
            save_json(a.out, res)


if __name__ == "__main__":
    main()
