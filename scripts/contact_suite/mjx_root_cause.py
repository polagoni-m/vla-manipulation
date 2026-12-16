"""Isolate the source of MJX vs CPU MuJoCo divergence (fp64, JAX on CPU, one peg episode).

Runs the same seed through C MuJoCo and MJX for three configurations:

* implicitfast (nominal),
* Euler,
* implicitfast with actuator force limits disabled (``actuator_forcelimited = 0``).

If fp64 MJX matches C to round-off in the last two but not in the first, the divergence comes
from how the implicit integrator treats force-limited actuators, not from contacts or precision.

    JAX_PLATFORMS=cpu python scripts/contact_suite/mjx_root_cause.py

Writes results/contact_suite/mjx_agreement/root_cause.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from vlam.contact import scenes as S  # noqa: E402

_orig_build = S.build
_FORCELIMIT = {"on": True}


def _build(*a, **k):
    m = _orig_build(*a, **k)
    if not _FORCELIMIT["on"]:
        m.actuator_forcelimited[:] = 0
    return m


S.build = _build

from vlam.contact.mjx_rollout import MjxRollout, cpu_trajectory  # noqa: E402

TASK, SEED = "peg_in_hole", 30000
TICKS = [1, 2, 5, 20, 60, 125, 250]


def clamped_actuators(option):
    """Arm actuators that sit on their force limit in C MuJoCo: in the first tick, and in how
    many physics steps of the whole episode."""
    import dataclasses

    from vlam.contact import dr as DR
    from vlam.contact.env import ContactEnv
    cfg = dataclasses.replace(DR.DRConfig.nominal(), timestep=(1.0, 1.0))
    env = ContactEnv(TASK, option=option, dr=cfg)
    env.reset(SEED)
    m, d = env.model, env.data
    lo, hi = m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
    lim = m.actuator_forcelimited.astype(bool)
    first, steps, k, done = set(), 0, 0, False
    while not done:
        d.ctrl[:] = env.compute_ctrl(env.scripted_action())
        for _ in range(env.n_substeps):
            mujoco.mj_step(m, d)
            hit = lim & ((d.actuator_force <= lo + 1e-9) | (d.actuator_force >= hi - 1e-9))
            steps += int(hit[:7].any())
            if k == 0:
                first |= set(int(i) for i in np.flatnonzero(hit[:7]))
        env._k += 1
        env.t = env._k * env.n_substeps * m.opt.timestep
        done = env.t >= env.horizon - 1e-9
        k += 1
    return sorted(first), steps, k * env.n_substeps


def run(label, integrator, forcelimit):
    _FORCELIMIT["on"] = forcelimit
    opt = {"integrator": integrator}
    r = MjxRollout(TASK, option=opt)
    res = r.run([SEED])
    tr, _ = cpu_trajectory(TASK, SEED, option=opt)
    q = np.asarray(res["qpos_traj"][0], np.float64)
    div = np.abs(q[:, :7] - tr[:, :7]).max(axis=1)
    out = {"integrator": integrator, "actuator_forcelimited": forcelimit,
           "arm_div_rad_at_tick": {str(k): float(div[min(k, len(div)) - 1]) for k in TICKS},
           "arm_div_rad_max": float(div.max())}
    if forcelimit:
        first, steps, total = clamped_actuators(opt)
        out["c_arm_actuators_clamped_first_tick"] = first
        out["c_steps_with_clamped_arm_actuator"] = [steps, total]
    print(label, {k: f"{v:.2e}" for k, v in out["arm_div_rad_at_tick"].items()},
          "clamped first tick / steps:", out.get("c_arm_actuators_clamped_first_tick"),
          out.get("c_steps_with_clamped_arm_actuator"), flush=True)
    return out


def main():
    rep = {"task": TASK, "seed": SEED, "precision": "f64", "device": str(jax.devices()[0]),
           "mujoco": mujoco.__version__, "jax": jax.__version__, "configs": {}}
    rep["configs"]["implicitfast"] = run("implicitfast", "implicitfast", True)
    rep["configs"]["euler"] = run("euler", "euler", True)
    rep["configs"]["implicitfast_no_forcelimit"] = run("implicitfast_no_forcelimit", "implicitfast", False)
    out = Path("results/contact_suite/mjx_agreement")
    out.mkdir(parents=True, exist_ok=True)
    (out / "root_cause.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
