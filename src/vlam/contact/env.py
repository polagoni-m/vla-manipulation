"""CPU MuJoCo environment for the contact suite: peg-in-hole, 3-block stacking, drawer.

API (gym-like, no gym dependency)::

    env = ContactEnv("peg_in_hole", option={"timestep": 0.001, "solver": "cg"}, dr=DRConfig.full())
    obs, info = env.reset(seed=0)          # info["dr"] is the logged randomisation draw
    while True:
        obs, reward, done, info = env.step(env.scripted_action())
        if done:
            break
    env.success(), env.metrics()

Action (4,): absolute target ``[x, y, z]`` (m, world frame) for the controlled point (the
fingertip centre, or the peg tip in peg-in-hole) + gripper ``g`` in [0, 1] (1 = closed),
applied for one 20 ms control tick. Orientation is held top-down.
Observation: ``{"state": float64 vector}``; see :meth:`ContactEnv.obs` for the layout.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from vlam.contact import control as C
from vlam.contact import dr as DR
from vlam.contact import scenes as S

# Top-down TCP orientation (columns = site x, y, z axes in world): fingers point down.
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


class ContactEnv:
    def __init__(self, task: str, option: dict | None = None, dr: DR.DRConfig | None = None,
                 track_contacts: bool = True, energy: bool = False, **build_kw):
        if task not in S.TASKS:
            raise ValueError(f"unknown task {task!r}")
        self.task = task
        self.option = dict(S.NOMINAL_OPTION, **(option or {}))
        self.model = S.build(task, self.option, **build_kw)
        if energy:
            self.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.data = mujoco.MjData(self.model)
        self.dr_cfg = dr or DR.DRConfig.nominal()
        self.nominal = DR.Nominal(self.model)
        self.track_contacts = track_contacts
        m = self.model
        self.tcp_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        # Controlled point: the peg tip for peg-in-hole, the fingertip centre otherwise.
        self.ctrl_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "peg_tip" if task == "peg_in_hole" else "tcp")
        self.ctrl_lo = m.actuator_ctrlrange[:7, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:7, 1].copy()
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)  # noqa: E731
        if task == "peg_in_hole":
            self.hole_bid, self.hole_sid, self.tip_sid = bid("hole"), sid("hole_top"), sid("peg_tip")
        elif task == "stack3":
            self.block_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"block{i}_free")]
                               for i in range(S.N_BLOCKS)]
            self.block_dadr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"block{i}_free")]
                               for i in range(S.N_BLOCKS)]
        else:
            self.frame_bid, self.handle_sid = bid("drawer_frame"), sid("handle_site")
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
            self.drawer_qadr, self.drawer_dadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.horizon = C.episode_length(task)
        self.t = 0.0
        self.draw: dict = {}

    # ------------------------------------------------------------------ core
    @property
    def n_substeps(self) -> int:
        return max(1, int(round(C.CONTROL_DT / self.model.opt.timestep)))

    def reset(self, seed: int, draw: dict | None = None):
        """Reset to the layout/physics drawn from ``seed``, or replay a logged ``draw`` exactly."""
        if draw is not None:
            self.draw = dict(draw)
        else:
            self.draw = DR.sample(np.random.default_rng(seed), self.task, self.dr_cfg)
        DR.apply_cpu(self.model, self.nominal, self.task, self.draw)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = S.HOME_Q
        d.qpos[7:9] = C.GRIP_OPEN
        self._place_objects()
        d.ctrl[:7] = S.HOME_Q
        d.ctrl[7] = C.GRIP_OPEN
        mujoco.mj_forward(m, d)
        self.home_tcp = d.site_xpos[self.ctrl_sid].copy()
        self.plan = self._make_plan()
        self.t = 0.0
        self._k = 0
        self._e_int = np.zeros(3)
        self._pen_max = 0.0
        self._pen_sum = 0.0
        self._pen_n = 0
        self._n_steps = 0
        self._niter = 0
        self._ncon_max = 0
        self._wall = 0.0
        self._warn0 = [int(w.number) for w in d.warning]
        self._unstable = False
        self._initial = self.privileged().copy()
        return self.obs(), {"dr": dict(self.draw)}

    def _place_objects(self):
        m, d, p = self.model, self.data, self.draw
        if self.task == "peg_in_hole":
            m.body_pos[self.hole_bid, :2] = p["hole_xy"]
        elif self.task == "drawer":
            m.body_pos[self.frame_bid, :2] = p["frame_xy"]
        else:
            for i, (xy, yaw) in enumerate(zip(p["block_xy"], p["block_yaw"])):
                a = self.block_qadr[i]
                d.qpos[a:a + 3] = [xy[0], xy[1], S.BLOCK_HALF]
                d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

    def _make_plan(self):
        d = self.data
        if self.task == "peg_in_hole":
            return C.plan_peg(np, self.home_tcp, d.site_xpos[self.hole_sid].copy())
        if self.task == "drawer":
            return C.plan_drawer(np, self.home_tcp, d.site_xpos[self.handle_sid].copy())
        blocks = np.stack([d.qpos[a:a + 3] for a in self.block_qadr])
        return C.plan_stack3(np, self.home_tcp, blocks)

    def scripted_action(self) -> np.ndarray:
        """The scripted baseline's action at the current time (open-loop plan, closed-loop IK)."""
        p, g, _ = C.target_at(np, *self.plan, self.t + C.CONTROL_DT)
        return np.concatenate([p, [g]])

    def compute_ctrl(self, action: np.ndarray) -> np.ndarray:
        m, d = self.model, self.data
        mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.ctrl_sid)
        R = d.site_xmat[self.ctrl_sid].reshape(3, 3)
        ctrl = np.empty(m.nu)
        ctrl[:7], self._e_int = C.arm_ctrl(np, d.qpos[:7], d.site_xpos[self.ctrl_sid], R, self._jacp[:, :7],
                              self._jacr[:, :7], d.qfrc_bias[:7], np.asarray(action[:3], float), R_DOWN,
                              self.ctrl_lo, self.ctrl_hi, self._e_int, self._err_max())
        ctrl[7] = C.grip_ctrl(np, float(np.clip(action[3], 0.0, 1.0)))
        return ctrl

    def _err_max(self) -> float:
        """Error saturation of the scripted plan's current segment (free-motion value otherwise)."""
        if getattr(self, "plan", None) is None:
            return C.ERR_FREE
        return float(C.target_at(np, *self.plan, self.t + C.CONTROL_DT)[2])

    def step(self, action: np.ndarray):
        m, d = self.model, self.data
        d.ctrl[:] = self.compute_ctrl(action)
        t0 = time.perf_counter()
        for _ in range(self.n_substeps):
            mujoco.mj_step(m, d)
            self._n_steps += 1
            self._niter += int(d.solver_niter[0])
            self._ncon_max = max(self._ncon_max, int(d.ncon))
            if self.track_contacts and d.ncon:
                dist = d.contact.dist[:d.ncon]
                pen = -dist[dist < 0]
                if pen.size:
                    self._pen_max = max(self._pen_max, float(pen.max()))
                    self._pen_sum += float(pen.sum())
                    self._pen_n += int(pen.size)
        self._wall += time.perf_counter() - t0
        self._k += 1
        self.t = self._k * self.n_substeps * m.opt.timestep  # tick count x tick length (no drift)
        if not np.all(np.isfinite(d.qpos)) or self._bad_warnings():
            self._unstable = True
        done = self.t >= self.horizon - 1e-9 or self._unstable
        return self.obs(), self.reward(), done, {"t": self.t}

    def rollout(self, seed: int, record=None, draw: dict | None = None):
        """Run the scripted baseline for one episode; returns the metrics dict."""
        self.reset(seed, draw)
        done = False
        while not done:
            _, _, done, _ = self.step(self.scripted_action())
            if record is not None:
                record(self)
        out = self.metrics()
        out["seed"] = int(seed)
        out["dr"] = self.draw
        return out

    def _bad_warnings(self) -> bool:
        w = self.data.warning
        bad = (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQPOS,
               mujoco.mjtWarning.mjWARN_BADQVEL)
        return any(int(w[int(k)].number) > self._warn0[int(k)] for k in bad)

    # ------------------------------------------------------------ task state
    def tcp(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_sid].copy()

    def finger_width(self) -> float:
        return float(self.data.qpos[7] + self.data.qpos[8])

    def privileged(self) -> np.ndarray:
        d = self.data
        if self.task == "peg_in_hole":
            return np.concatenate([d.site_xpos[self.tip_sid], d.site_xpos[self.hole_sid]])
        if self.task == "drawer":
            return np.concatenate([[d.qpos[self.drawer_qadr], d.qvel[self.drawer_dadr]], d.site_xpos[self.handle_sid]])
        return np.concatenate([d.qpos[a:a + 7] for a in self.block_qadr])

    def obs(self) -> dict:
        """state = [tcp xyz (3), finger width (1), arm q (7), arm qdot (7), task state]

        task state: peg tip xyz + socket top xyz (6) | drawer opening, opening rate,
        handle xyz (5) | 3 x block pose [xyz, quat wxyz] (21).
        """
        d = self.data
        s = np.concatenate([self.tcp(), [self.finger_width()], d.qpos[:7], d.qvel[:7], self.privileged()])
        return {"state": s}

    def peg_depth(self) -> float:
        """Peg tip depth below the socket top (m); positive once inside."""
        d = self.data
        return float(d.site_xpos[self.hole_sid][2] - d.site_xpos[self.tip_sid][2])

    def peg_lateral(self) -> float:
        d = self.data
        return float(np.linalg.norm(d.site_xpos[self.tip_sid][:2] - d.site_xpos[self.hole_sid][:2]))

    def drawer_opening(self) -> float:
        return float(-self.data.qpos[self.drawer_qadr])

    def block_pos(self) -> np.ndarray:
        return np.stack([self.data.qpos[a:a + 3] for a in self.block_qadr])

    def success(self) -> bool:
        if self._unstable:
            return False
        if self.task == "peg_in_hole":
            inner = S.PEG_HALF + S.HOLE_CLEARANCE
            return self.peg_depth() >= C.PEG_SUCCESS_DEPTH and self.peg_lateral() < inner
        if self.task == "drawer":
            return self.drawer_opening() >= C.DRAWER_SUCCESS
        b = self.block_pos()
        ok = True
        for lvl in (1, 2):
            ok &= np.linalg.norm(b[lvl, :2] - b[lvl - 1, :2]) < C.STACK_XY_TOL
            ok &= abs(b[lvl, 2] - (S.BLOCK_HALF + 2 * S.BLOCK_HALF * lvl)) < C.STACK_Z_TOL
        return bool(ok)

    def reward(self) -> float:
        """Dense shaping in [-inf, 0] plus 1 on success."""
        if self.task == "peg_in_hole":
            dense = -abs(C.PEG_INSERT_DEPTH - self.peg_depth()) - self.peg_lateral()
        elif self.task == "drawer":
            dense = -abs(C.DRAWER_PULL - self.drawer_opening())
        else:
            b = self.block_pos()
            dense = -sum(np.linalg.norm(b[l] - (b[0] + [0, 0, 2 * S.BLOCK_HALF * l])) for l in (1, 2))
        return float(dense + (1.0 if self.success() else 0.0))

    def metrics(self) -> dict:
        out = {
            "task": self.task, "success": bool(self.success()), "unstable": bool(self._unstable),
            "pen_max_mm": 1e3 * self._pen_max,
            "pen_mean_mm": 1e3 * self._pen_sum / self._pen_n if self._pen_n else 0.0,
            "n_steps": self._n_steps, "wall_s": self._wall, "sim_s": self.t,
            "solver_iter_mean": self._niter / max(self._n_steps, 1), "ncon_max": self._ncon_max,
            "timestep": float(self.model.opt.timestep),
        }
        if self.task == "peg_in_hole":
            out.update(peg_depth_mm=1e3 * self.peg_depth(), peg_lateral_mm=1e3 * self.peg_lateral())
        elif self.task == "drawer":
            out.update(drawer_opening_m=self.drawer_opening())
        else:
            b = self.block_pos()
            out.update(stack_xy_err_mm=[1e3 * float(np.linalg.norm(b[l, :2] - b[l - 1, :2])) for l in (1, 2)],
                       block_z_mm=[1e3 * float(z) for z in b[:, 2]])
        return out
