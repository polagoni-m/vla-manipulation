"""MJX vs CPU MuJoCo agreement: same seeds, same initial state, same controller.

Run once per backend/precision (x64 is a process-wide JAX flag)::

    python scripts/contact_suite/mjx_agreement.py --backend gpu
    python scripts/contact_suite/mjx_agreement.py --backend cpu --x64
    python scripts/contact_suite/mjx_agreement.py --backend cpu --x64 --integrator euler

Writes results/contact_suite/mjx_agreement/<backend>_<f32|f64>_<integrator>.json with
per-tick divergence curves (median and max over envs) of the arm joints and of the task
state, and the CPU vs MJX success of every episode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import mujoco
import numpy as np

from vlam.clock import now

TASKS = ["peg_in_hole", "stack3", "drawer"]


def task_points(task: str, model: mujoco.MjModel, traj: np.ndarray) -> np.ndarray:
    """(ticks, k) task-state coordinates in metres: peg tip xyz, block centres, drawer slide."""
    if task == "stack3":
        idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"block{i}_free")] + j
               for i in range(3) for j in range(3)]
        return traj[:, idx]
    if task == "drawer":
        a = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")]
        return traj[:, [a]]
    d = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
    out = np.empty((len(traj), 3))
    for k, q in enumerate(traj):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        out[k] = d.site_xpos[sid]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--x64", action="store_true")
    ap.add_argument("--integrator", default="implicitfast")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=30000)
    ap.add_argument("--out", default="results/contact_suite/mjx_agreement")
    a = ap.parse_args()
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    if a.backend == "cpu":
        jax.config.update("jax_platform_name", "cpu")
    from vlam.contact.mjx_rollout import MjxRollout, cpu_trajectory

    seeds = list(range(a.seed0, a.seed0 + a.n))
    opt = {"integrator": a.integrator}
    name = f"{a.backend}_{'f64' if a.x64 else 'f32'}_{a.integrator}"
    report = {"config": name, "backend": a.backend, "device": str(jax.devices()[0]), "x64": a.x64,
              "integrator": a.integrator, "seeds": seeds, "jax": jax.__version__,
              "mujoco": mujoco.__version__, "tasks": {}}
    for task in TASKS:
        t0 = now()
        r = MjxRollout(task, option=opt)
        res = r.run(seeds)
        compile_and_run = now() - t0
        mjx_succ = r.success(seeds, res["qpos_final"])
        model = r.env.model
        arm_div, task_div, cpu_succ = [], [], []
        for i, s in enumerate(seeds):
            tr, met = cpu_trajectory(task, s, option=opt)
            cpu_succ.append(bool(met["success"]))
            q = res["qpos_traj"][i].astype(np.float64)
            arm_div.append(np.abs(q[:, :7] - tr[:, :7]).max(axis=1))
            task_div.append(np.abs(task_points(task, model, q) - task_points(task, model, tr)).max(axis=1))
        arm_div, task_div = np.stack(arm_div), np.stack(task_div)
        tick_dt = r.tick_dt
        thr = [next((k for k in range(r.ticks) if task_div[i, k] > 1e-3), None) for i in range(len(seeds))]
        report["tasks"][task] = {
            "ticks": r.ticks, "tick_dt": tick_dt, "n_sub": r.n_sub,
            "t": [round((k + 1) * tick_dt, 4) for k in range(r.ticks)],
            "arm_div_rad_median": np.median(arm_div, 0).tolist(), "arm_div_rad_max": arm_div.max(0).tolist(),
            "task_div_m_median": np.median(task_div, 0).tolist(), "task_div_m_max": task_div.max(0).tolist(),
            "task_div_final_m": task_div[:, -1].tolist(),
            "first_tick_task_div_gt_1mm": thr,
            "cpu_success": cpu_succ, "mjx_success": mjx_succ,
            "mjx_wall_s": res["wall_s"], "compile_plus_first_run_s": compile_and_run,
        }
        print(f"{name} {task}: final task div median {np.median(task_div[:, -1]) * 1e3:.3f} mm, "
              f"max {task_div[:, -1].max() * 1e3:.3f} mm; success cpu {sum(cpu_succ)}/{len(seeds)} "
              f"mjx {sum(mjx_succ)}/{len(seeds)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
