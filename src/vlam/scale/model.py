"""Backend-independent description of one task: the compiled model, the scripted plan as
per-tick tables, the home configuration, and the map from episode parameters to model fields.

The plans of ``contact/control.py`` are affine in the object positions, so each control tick's
target is ``base[tick] + sum_i coef[tick, i] * object_xy[i]``. The tables are computed once in
float64 from those same plan functions. That keeps a single definition of the plan, and removes a
float32 hazard: whether tick time 1.8 s falls before or after the 1.8 s waypoint would otherwise
depend on rounding, and would move the gripper command by one tick between backends.
"""

from __future__ import annotations

import mujoco
import numpy as np

from vlam.contact import control as C
from vlam.contact import scenes as S
from vlam.scale import params as P

INNER = S.PEG_HALF + S.HOLE_CLEARANCE   # half width of the socket bore
OBS_DIM = {"peg_in_hole": 24, "stack3": 39, "drawer": 23}
# Box-box collision by the analytic routine C MuJoCo also uses for boxes (up to 8 contacts) instead
# of MuJoCo Warp's default GJK/EPA (up to 4). C MuJoCo and MJX box contacts do not depend on it.
DEFAULT_DISABLE = ("NATIVECCD",)
N_OBJ = {"peg_in_hole": 1, "stack3": 3, "drawer": 1}


def _mat2quat(mat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=float).ravel())
    return q


class TaskModel:
    def __init__(self, task: str, option: dict | None = None, lean: bool = True,
                 disable: tuple = DEFAULT_DISABLE,
                 energy: bool = False, edit=None):
        """``disable``: names of mjtDisableBit flags, e.g. ``("NATIVECCD",)``.
        ``edit(model)``: optional in-place model edit applied before the constants are derived."""
        if task not in S.TASKS:
            raise ValueError(f"unknown task {task!r}; choose from {S.TASKS}")
        self.task = task
        self.option = dict(S.NOMINAL_OPTION, **(option or {}))
        m = self.model = S.build(task, self.option, lean=lean)
        for name in disable:
            m.opt.disableflags |= int(getattr(mujoco.mjtDisableBit, f"mjDSBL_{name}"))
        if energy:
            m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        if edit is not None:
            edit(m)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)  # noqa: E731
        self.tcp_sid = sid("tcp")
        self.ctrl_sid = sid("peg_tip") if task == "peg_in_hole" else self.tcp_sid
        self.ctrl_bid = int(m.site_bodyid[self.ctrl_sid])
        self.root_bid = int(m.body_rootid[self.ctrl_bid])
        self.n_obj = N_OBJ[task]
        self.obs_dim = OBS_DIM[task]
        self.obj_sid = -1
        if task == "peg_in_hole":
            self.obj_bodies, self.place_bid = [], bid("hole")
            self.peg_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "peg")
            self.obj_offset = m.site_pos[sid("hole_top")].copy()
            # The peg may be up to 0.5 mm wider than nominal: grow C MuJoCo's midphase boxes so
            # its bounding-volume hierarchy stays conservative.
            m.bvh_aabb[:, 3:] += 1e-3
        elif task == "drawer":
            self.obj_bodies, self.place_bid = [bid("drawer")], bid("drawer_frame")
            self.obj_sid = sid("handle_site")
            self.obj_offset = m.body_pos[bid("drawer")] + m.site_pos[self.obj_sid]
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
            self.obj_qadr, self.obj_dadr = [int(m.jnt_qposadr[j])], [int(m.jnt_dofadr[j])]
        else:
            self.obj_bodies, self.place_bid = [bid(f"block{i}") for i in range(S.N_BLOCKS)], -1
            self.obj_offset = np.array([0.0, 0.0, S.BLOCK_HALF])
            j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"block{i}_free") for i in range(S.N_BLOCKS)]
            self.obj_qadr = [int(m.jnt_qposadr[k]) for k in j]
            self.obj_dadr = [int(m.jnt_dofadr[k]) for k in j]
        self.ctrl_lo = m.actuator_ctrlrange[:7, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:7, 1].copy()
        self.dt = float(m.opt.timestep)
        self.n_sub = max(1, int(round(C.CONTROL_DT / self.dt)))
        self.tick_dt = self.n_sub * self.dt
        self.ticks = int(np.ceil(C.episode_length(task) / self.tick_dt - 1e-9))
        if self.place_bid >= 0 and not (np.array_equal(m.body_quat[self.place_bid], [1, 0, 0, 0])
                                        and m.body_weldid[self.place_bid] == 0):
            raise ValueError("the placed body must be world-fixed and unrotated")
        self.obj_dofs = np.flatnonzero(np.isin(m.dof_bodyid, self.obj_bodies))
        self._home()
        self._plan_tables()

    # ------------------------------------------------------------ constants
    def _home(self):
        """Kinematics at the home pose. Every episode starts here, so a reset can write these
        values instead of running a forward pass."""
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[:7] = S.HOME_Q
        d.qpos[7:9] = C.GRIP_OPEN
        mujoco.mj_forward(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.ctrl_sid)
        self.home = {
            "qpos": d.qpos.copy(),
            "ctrl": np.concatenate([S.HOME_Q, [C.GRIP_OPEN]]),
            "tcp": d.site_xpos[self.tcp_sid].copy(),
            "ctrl_pos": d.site_xpos[self.ctrl_sid].copy(),
            "R": d.site_xmat[self.ctrl_sid].reshape(3, 3).copy(),
            "jac": np.concatenate([jp[:, :7], jr[:, :7]]),
            "bias": d.qfrc_bias[:7].copy(),
            # what the Warp kernels need to rebuild the same Jacobian
            "cdof": d.cdof[:7].copy(),
            "com": d.subtree_com[self.root_bid].copy(),
            "quat": _mat2quat(d.site_xmat[self.ctrl_sid]),
        }

    def _plan(self, xy):
        """The scripted plan for object positions ``xy`` (n_obj, 2)."""
        pos = np.concatenate([np.asarray(xy, float), np.zeros((self.n_obj, 1))], axis=1) + self.obj_offset
        home = self.home["ctrl_pos"]
        if self.task == "peg_in_hole":
            return C.plan_peg(np, home, pos[0])
        if self.task == "drawer":
            return C.plan_drawer(np, home, pos[0])
        return C.plan_stack3(np, home, pos)

    def _plan_tables(self):
        zero = np.zeros((self.n_obj, 2))
        plans = [self._plan(zero)]
        for i in range(self.n_obj):
            e = zero.copy()
            e[i] = 1.0
            plans.append(self._plan(e))
        T, _, G, E = plans[0]
        base, coef = np.empty((self.ticks, 3)), np.empty((self.ticks, self.n_obj))
        grip, emax = np.empty(self.ticks), np.empty(self.ticks)
        for k in range(self.ticks):
            t = k * self.n_sub * self.dt + C.CONTROL_DT   # same expression as ContactEnv
            base[k], g, e = C.target_at(np, T, plans[0][1], G, E, t)
            for i in range(self.n_obj):
                coef[k, i] = (C.target_at(np, T, plans[1 + i][1], G, E, t)[0] - base[k])[0]
            grip[k], emax[k] = g, e
        self.tab_base, self.tab_coef, self.tab_grip, self.tab_emax = base, coef, grip, emax

    # ------------------------------------------------- parameters -> episode
    def init_qpos(self, xp, p):
        """Initial qpos (N, nq). The home pose plus, for stacking, the block poses."""
        n = p.shape[0]
        q = xp.tile(xp.asarray(self.home["qpos"])[None], (n, 1))
        if self.task != "stack3":
            return q
        cols = [q[:, :9]]
        z = xp.full((n, 1), S.BLOCK_HALF)
        o = xp.zeros((n, 1))
        for i in range(3):
            xy = p[:, P.LAYOUT + 2 * i:P.LAYOUT + 2 * i + 2]
            half = 0.5 * p[:, P.LAYOUT + 6 + i:P.LAYOUT + 7 + i]
            cols += [xy, z, xp.cos(half), o, o, xp.sin(half)]
        return xp.concatenate(cols, axis=1)

    def object_top(self, xp, p):
        """Socket top position (peg-in-hole), a pure function of the parameters."""
        return xp.concatenate([p[:, P.LAYOUT:P.LAYOUT + 2] + xp.asarray(self.obj_offset[:2]),
                               xp.full((p.shape[0], 1), self.obj_offset[2])], axis=1)

    def field_names(self) -> tuple:
        f = ("geom_friction", "dof_damping", "actuator_gainprm", "actuator_biasprm")
        if self.task == "peg_in_hole":
            return f + ("body_pos", "geom_size", "geom_rbound", "geom_aabb")
        f += ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0")
        return f + (("body_pos", "dof_frictionloss") if self.task == "drawer" else ())

    def field_scale(self) -> dict:
        """Arrays that say how each multiplier enters each field; shared by all backends.

        ``mass_ratio`` handles the inverse weights: a free block's scale as 1/mult, the drawer's
        as (m + armature) / (mult * m + armature)."""
        m = self.model
        own = np.zeros(m.nbody)
        own[self.obj_bodies] = 1.0
        sub = np.zeros(m.nbody)   # part of each subtree mass that belongs to task objects
        for b in self.obj_bodies:
            a = b
            while True:
                sub[a] += m.body_mass[b]
                if a == 0:
                    break
                a = int(m.body_parentid[a])
        dofs = np.isin(m.dof_bodyid, self.obj_bodies).astype(float)
        moving, arm = 1.0, 0.0
        if self.task == "drawer":
            moving, arm = float(m.body_mass[self.obj_bodies[0]]), float(m.dof_armature[self.obj_dadr[0]])
        return {"own": own, "sub": sub, "dofs": dofs, "moving": moving, "arm": arm}

    def fields(self, xp, p) -> dict:
        """Model fields (N, ...) for a parameter batch. Mass scaling keeps the density uniform:
        inertia, subtree mass and the inverse weights follow, as mj_setConst would compute."""
        m, n = self.model, p.shape[0]
        A = xp.asarray
        sc = self.field_scale()
        out = {}
        for f in self.field_names():
            base = A(getattr(m, f))
            v = xp.tile(base[None], (n,) + (1,) * base.ndim)
            mult = p[:, P.MASS]
            if f == "geom_friction":
                v = v * xp.stack([p[:, P.FRICTION], xp.ones(n), xp.ones(n)], axis=1)[:, None, :]
            elif f == "dof_damping":
                v = v * p[:, P.DAMPING][:, None]
            elif f == "dof_frictionloss":
                v = v * p[:, P.FRICTIONLOSS][:, None]
            elif f in ("actuator_gainprm", "actuator_biasprm"):
                sel = np.zeros(base.shape)
                sel[:7, 0 if f == "actuator_gainprm" else 1] = 1.0
                v = v * (1.0 + A(sel)[None] * (p[:, P.GAIN] - 1.0)[:, None, None])
            elif f == "body_mass":
                v = v * (1.0 + A(sc["own"])[None] * (mult - 1.0)[:, None])
            elif f == "body_inertia":
                v = v * (1.0 + A(sc["own"])[None, :, None] * (mult - 1.0)[:, None, None])
            elif f == "body_subtreemass":
                v = v + A(sc["sub"])[None] * (mult - 1.0)[:, None]
            elif f in ("body_invweight0", "dof_invweight0"):
                r = (sc["moving"] + sc["arm"]) / (mult * sc["moving"] + sc["arm"]) - 1.0
                if f == "dof_invweight0":
                    v = v * (1.0 + A(sc["dofs"])[None] * r[:, None])
                else:
                    v = v * (1.0 + A(sc["own"])[None, :, None] * r[:, None, None])
            elif f == "body_pos":
                sel = np.zeros((m.nbody, 1))
                sel[self.place_bid] = 1.0
                new = xp.concatenate([p[:, P.LAYOUT:P.LAYOUT + 2], xp.full((n, 1), m.body_pos[self.place_bid, 2])], axis=1)
                v = v * (1.0 - A(sel)[None]) + A(sel)[None] * new[:, None, :]
            else:  # peg width
                h = INNER - p[:, P.CLEARANCE]
                g = np.zeros(m.ngeom)
                g[self.peg_gid] = 1.0
                g = A(g)
                hz = xp.full(n, S.PEG_HALF_LEN)
                size = xp.stack([h, h, hz], axis=1)
                if f == "geom_size":
                    new = size
                elif f == "geom_aabb":
                    new = xp.concatenate([xp.zeros((n, 3)), size], axis=1)
                else:
                    new = xp.sqrt(xp.sum(size * size, axis=1))
                    v = v * (1.0 - g[None]) + g[None] * new[:, None]
                    out[f] = v
                    continue
                v = v * (1.0 - g[None, :, None]) + g[None, :, None] * new[:, None, :]
            out[f] = v
        return out

    def c_fields(self, p) -> dict:
        """``fields`` for C MuJoCo, which needs one more: it takes the inertia of dofs that do not
        couple with others (free blocks, the drawer's slide) from the precomputed ``dof_M0``
        instead of rebuilding it. With a stale value a block of 3 times the mass falls at 3 g."""
        out, m = self.fields(np, p), self.model
        if len(self.obj_dofs):
            own = np.zeros(m.nv)
            own[self.obj_dofs] = (m.dof_M0 - m.dof_armature)[self.obj_dofs]
            out["dof_M0"] = m.dof_M0[None] + own[None] * (p[:, P.MASS] - 1.0)[:, None]
        return out
