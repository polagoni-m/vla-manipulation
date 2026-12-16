"""Small diagnostic scenarios for the failure-mode study (CPU MuJoCo).

* :func:`tower_settle`  three blocks pre-stacked, no robot motion: steady penetration,
  jitter, creep and the blocks' mechanical energy over time (energy drift).
* :func:`projectile`    a free 40 mm cube shot at a thin static wall, gravity off:
  tunnelling as a function of speed and timestep.
* :func:`peg_variant`   the peg-in-hole baseline with a lateral offset injected into the
  plan, a friction override, or a commanded depth beyond the socket floor.
* :func:`drawer_profile` the drawer baseline with a frictionloss/damping override, recording
  the opening and the handle-to-fingertip offset every control tick.
* :func:`slope_creep`   a block resting on a ramp inside its friction cone: creep.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from vlam.contact import control as C
from vlam.contact import scenes as S
from vlam.contact.env import ContactEnv


def _block_energy(m, d, bids, qadr, dadr) -> float:
    g = -m.opt.gravity[2]
    e = 0.0
    for b, a, v in zip(bids, qadr, dadr):
        mass = m.body_mass[b]
        lin = d.qvel[v:v + 3]
        ang = d.qvel[v + 3:v + 6]  # body frame for free joints
        e += mass * g * d.qpos[a + 2] + 0.5 * mass * lin @ lin + 0.5 * ang @ (m.body_inertia[b] * ang)
    return float(e)


def tower_settle(option: dict | None = None, seconds: float = 5.0, block_solref=None,
                 refsafe: bool = True, condim: int | None = None, gap: float = 0.0) -> dict:
    """Three blocks stacked exactly touching (or ``gap`` m apart) at rest; the arm is parked."""
    env = ContactEnv("stack3", option)
    m, d = env.model, env.data
    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"block{i}_geom") for i in range(S.N_BLOCKS)]
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"block{i}") for i in range(S.N_BLOCKS)]
    if block_solref is not None:
        m.geom_solref[gids] = block_solref
    if condim is not None:
        m.geom_condim[gids] = condim
    if not refsafe:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_REFSAFE
    env.reset(0)
    for i, a in enumerate(env.block_qadr):
        d.qpos[a:a + 7] = [0.55, 0.0, S.BLOCK_HALF * (2 * i + 1) + gap * (i + 1), 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    d.ctrl[:7] = d.qpos[:7] + d.qfrc_bias[:7] / np.asarray(C.ARM_KP)
    x0 = env.block_pos().copy()
    e0 = _block_energy(m, d, bids, env.block_qadr, env.block_dadr)
    n = int(round(seconds / m.opt.timestep))
    energy = np.empty(n)
    speed = np.empty(n)
    pen_max = 0.0
    unstable = False
    t0 = time.perf_counter()
    for k in range(n):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            unstable = True
            energy[k:] = np.nan
            speed[k:] = np.nan
            break
        energy[k] = _block_energy(m, d, bids, env.block_qadr, env.block_dadr)
        speed[k] = max(np.linalg.norm(d.qvel[v:v + 3]) for v in env.block_dadr)
        if d.ncon:
            pen_max = max(pen_max, float(-d.contact.dist[:d.ncon].min()))
    wall = time.perf_counter() - t0
    # MuJoCo resets the state itself after a bad acceleration (mjWARN_BADQACC), so a run can
    # end finite after diverging: count those warnings too.
    n_bad = int(d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number)
    unstable = unstable or n_bad > 0
    last = slice(int(0.8 * n), n)  # last 20 % of the run
    dist = d.contact.dist[:d.ncon]
    block_contacts = [i for i in range(d.ncon) if d.contact.geom1[i] in gids or d.contact.geom2[i] in gids]
    x1 = env.block_pos()
    return {
        "timestep": float(m.opt.timestep), "unstable": unstable, "badqacc_resets": n_bad, "wall_s": wall, "steps": n,
        "pen_max_mm": 1e3 * pen_max,
        "pen_final_mean_mm": float(1e3 * np.mean(-dist[block_contacts])) if block_contacts else 0.0,
        "energy_drift_mJ": float(1e3 * (energy[-1] - e0)),
        "energy_gain_max_mJ": float(1e3 * (np.nanmax(energy) - e0)),
        "jitter_rms_mm_s": float(1e3 * np.sqrt(np.nanmean(speed[last] ** 2))),
        "creep_top_mm": float(1e3 * np.linalg.norm(x1[2, :2] - x0[2, :2])),
        "sink_top_mm": float(1e3 * (x0[2, 2] - x1[2, 2])),
        "tower_ok": bool(np.linalg.norm(x1[2, :2] - x1[0, :2]) < C.STACK_XY_TOL and x1[2, 2] > 0.09),
    }


PROJECTILE_XML = """
<mujoco>
  <option timestep="{dt}" gravity="0 0 0" solver="{solver}" iterations="{iterations}" integrator="implicitfast"/>
  <worldbody>
    <geom name="wall" type="box" size="{wall_half} 0.2 0.2" pos="0 0 0" solref="{tc} 1"/>
    <body name="cube" pos="-0.2 0 0">
      <freejoint/>
      <geom name="cube" type="box" size="0.02 0.02 0.02" mass="0.1" solref="{tc} 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def projectile(dt: float, speed: float, wall_thickness: float = 0.004, solver: str = "newton",
               iterations: int = 20, timeconst: float = 0.02, seconds: float = 0.5) -> dict:
    """Shoot a 40 mm cube at a static wall; classify bounced / tunnelled / embedded."""
    name = {"newton": "Newton", "cg": "CG", "pgs": "PGS"}[solver]
    xml = PROJECTILE_XML.format(dt=dt, solver=name, iterations=iterations,
                                wall_half=wall_thickness / 2, tc=timeconst)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[0] = speed
    n = int(round(seconds / dt))
    pen = 0.0
    for _ in range(n):
        mujoco.mj_step(m, d)
        if d.ncon:
            pen = max(pen, float(-d.contact.dist[:d.ncon].min()))
    x = float(d.qpos[0])
    back = -wall_thickness / 2 - 0.02
    if x > wall_thickness / 2 + 0.02:
        outcome = "tunnelled"
    elif x < back - 1e-4:
        outcome = "bounced"
    else:
        outcome = "embedded"
    return {"dt": dt, "speed": speed, "wall_mm": 1e3 * wall_thickness, "outcome": outcome,
            "x_final": x, "vx_final": float(d.qvel[0]), "pen_max_mm": 1e3 * pen,
            "travel_per_step_mm": 1e3 * speed * dt}


def peg_variant(seed: int, option: dict | None = None, offset=(0.0, 0.0), friction: float | None = None,
                depth: float | None = None, err_max: float | None = None, clearance: float = S.HOLE_CLEARANCE,
                solref_tc: float | None = None) -> dict:
    """Peg-in-hole with an injected lateral plan offset (m), a peg/socket friction override,
    a commanded tip depth (m below the socket top) and/or an insertion error saturation."""
    env = ContactEnv("peg_in_hole", option, clearance=clearance)
    m = env.model
    names = ["peg"] + [g for g in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom))
                       if g and g.startswith("hole_")]
    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names]
    if friction is not None:
        m.geom_friction[gids, 0] = friction
    if solref_tc is not None:
        m.geom_solref[gids, 0] = solref_tc
    env.nominal = type(env.nominal)(m)  # keep the overrides across reset
    env.reset(seed)
    T, W, G, E = env.plan
    W = W.copy()
    W[1:, 0] += offset[0]
    W[1:, 1] += offset[1]
    if depth is not None:
        W[-2:, 2] = env.data.site_xpos[env.hole_sid][2] - depth
    if err_max is not None:
        E = np.where(E < C.ERR_FREE, err_max, E)
    env.plan = (T, W, G, E)
    done = False
    min_tip_z = np.inf
    while not done:
        _, _, done, _ = env.step(env.scripted_action())
        min_tip_z = min(min_tip_z, float(env.data.site_xpos[env.tip_sid][2]))
    out = env.metrics()
    out.update(seed=seed, offset_mm=[1e3 * offset[0], 1e3 * offset[1]], friction=friction,
               min_tip_z_mm=1e3 * min_tip_z, through_floor=bool(min_tip_z < 0.0))
    return out


def drawer_profile(seed: int, option: dict | None = None, frictionloss: float | None = None,
                   damping: float | None = None) -> dict:
    env = ContactEnv("drawer", option)
    m = env.model
    if frictionloss is not None:
        m.dof_frictionloss[env.drawer_dadr] = frictionloss
    if damping is not None:
        m.dof_damping[env.drawer_dadr] = damping
    env.nominal = type(env.nominal)(m)
    env.reset(seed)
    ts, opening, rate, slip = [], [], [], []
    done = False
    while not done:
        _, _, done, _ = env.step(env.scripted_action())
        ts.append(env.t)
        opening.append(env.drawer_opening())
        rate.append(-float(env.data.qvel[env.drawer_dadr]))
        slip.append(float(env.data.site_xpos[env.tcp_sid][0] - env.data.site_xpos[env.handle_sid][0]))
    ts, opening, rate, slip = map(np.asarray, (ts, opening, rate, slip))
    pull = (ts > 2.3) & (ts < 5.4)  # pull segment of the plan (see control.plan_drawer)
    out = env.metrics()
    out.update(
        seed=seed, frictionloss=float(m.dof_frictionloss[env.drawer_dadr]),
        damping=float(m.dof_damping[env.drawer_dadr]),
        stick_frac=float(np.mean(np.abs(rate[pull]) < 0.002)),
        rate_std_mm_s=float(1e3 * np.std(rate[pull])),
        slip_mm=float(1e3 * (np.abs(slip[pull] - slip[pull][0])).max()),
        t=ts.tolist(), opening=opening.tolist(), rate=rate.tolist(),
    )
    return out


SLOPE_XML = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="{dt}" solver="{solver}" iterations="{iterations}" cone="{cone}" impratio="{impratio}"
          integrator="implicitfast"/>
  <worldbody>
    <body name="ramp" euler="0 {angle} 0">
      <geom name="ramp" type="box" size="0.3 0.2 0.01" pos="0 0 -0.01" friction="{mu} 0.005 0.0001"/>
    </body>
    <body name="block" pos="0 0 0" euler="0 {angle} 0">
      <freejoint/>
      <geom name="block" type="box" size="0.02 0.02 0.02" pos="0 0 0.02" mass="0.05" condim="{condim}"
            friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def slope_creep(dt: float = 0.002, angle_deg: float = 20.0, mu: float = 0.8, solver: str = "newton",
                iterations: int = 20, cone: str = "pyramidal", impratio: float = 1.0, condim: int = 3,
                seconds: float = 5.0) -> dict:
    """A block resting on a ramp whose angle is inside the friction cone (tan(angle) < mu).

    With exact Coulomb friction it would never move; MuJoCo's soft friction constraints let
    it creep. Reports the slide distance and the creep speed over the last 20 % of the run.
    """
    name = {"newton": "Newton", "cg": "CG", "pgs": "PGS"}[solver]
    xml = SLOPE_XML.format(dt=dt, solver=name, iterations=iterations, cone=cone, impratio=impratio,
                           angle=np.deg2rad(angle_deg), mu=mu, condim=condim)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p0 = d.qpos[:3].copy()
    n = int(round(seconds / dt))
    hist = np.empty((n, 3))
    for k in range(n):
        mujoco.mj_step(m, d)
        hist[k] = d.qpos[:3]
    dist = np.linalg.norm(hist - p0, axis=1)
    k0 = int(0.8 * n)
    speed = (dist[-1] - dist[k0]) / ((n - 1 - k0) * dt)
    return {"dt": dt, "angle_deg": angle_deg, "mu": mu, "solver": solver, "iterations": iterations,
            "cone": cone, "impratio": impratio, "condim": condim, "slide_mm": float(1e3 * dist[-1]),
            "creep_mm_per_s": float(1e3 * speed), "unstable": bool(not np.all(np.isfinite(hist)))}
