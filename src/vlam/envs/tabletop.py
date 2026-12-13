"""Tabletop manipulation environment: Franka Panda + 3 coloured cubes, bin, drawer, push pad.

Action (4-D, 10 Hz): absolute TCP target position [x, y, z] in metres (world frame)
plus a gripper command g in [0, 1] (g > 0.5 closes). The gripper keeps a fixed
top-down orientation; targets are converted to joint position targets with
damped-least-squares IK and interpolated over the physics substeps.

Observation: dict with
  state  (11,): TCP xyz, finger opening (m), 7 arm joint angles
  images {camera: HxWx3 uint8} for the configured cameras.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np

from vlam.envs import scene as S
from vlam.envs.ik import ARM_JOINTS, DiffIK
from vlam.envs.tasks import COLORS

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
HOME_TCP = np.array([0.42, 0.0, 0.28])
WS_LO = np.array([0.22, -0.42, 0.005])
WS_HI = np.array([0.78, 0.42, 0.40])
MAX_STEP = 0.05  # max TCP target change per control step (m), safety clip

STATE_DIM = 11
ACTION_DIM = 4


class TabletopEnv:
    def __init__(self, image_size: int = 96, cameras=("front", "wrist"), control_hz: int = 10,
                 render: bool = True):
        self.model = S.build_model()
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.cameras = tuple(cameras)
        self.render_enabled = render
        self.n_substeps = int(round(1.0 / control_hz / self.model.opt.timestep))
        self._renderer = None
        self._big_renderer = None

        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.arm_qadr = np.array([m.jnt_qposadr[jid(j)] for j in ARM_JOINTS])
        self.finger_qadr = np.array([m.jnt_qposadr[jid(f"finger_joint{i}")] for i in (1, 2)])
        self.cube_qadr = [m.jnt_qposadr[jid(f"cube{i}_free")] for i in range(S.N_CUBES)]
        self.cube_dadr = [m.jnt_dofadr[jid(f"cube{i}_free")] for i in range(S.N_CUBES)]
        self.cube_geom = [gid(f"cube{i}_geom") for i in range(S.N_CUBES)]
        self.cube_body = [bid(f"cube{i}") for i in range(S.N_CUBES)]
        self.drawer_qadr = m.jnt_qposadr[jid("drawer_slide")]
        self.bin_body = bid("bin")
        self.pad_body = bid("pad")
        self.frame_body = bid("drawer_frame")
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.handle_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "drawer_handle_site")
        finger_bodies = {bid("left_finger"), bid("right_finger"), bid("hand")}
        self.finger_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in finger_bodies}

        # Fixed top-down TCP orientation, taken from the home posture.
        self.ik = DiffIK(m, rest_q=HOME_Q)
        _, self.tcp_quat = self.ik.fk(HOME_Q)
        self.color_of = ["red", "green", "blue"]
        self._q_cmd = HOME_Q.copy()
        self.grip_cmd = 0.0
        self.t = 0

    # ----------------------------------------------------------------- reset
    def reset(self, seed: int | None = None, start_jitter: bool = True) -> dict:
        rng = np.random.default_rng(seed)
        self.rng = rng
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        # Layout randomisation (static bodies moved through model.body_pos).
        bin_xy = np.array([0.55, -0.30]) + rng.uniform([-0.04, -0.03], [0.04, 0.03])
        m.body_pos[self.bin_body] = [bin_xy[0], bin_xy[1], 0.0]
        frame_xy = np.array([0.64, 0.30]) + rng.uniform([-0.02, -0.03], [0.02, 0.03])
        m.body_pos[self.frame_body] = [frame_xy[0], frame_xy[1], 0.0]
        pad_xy = rng.uniform([0.38, -0.14], [0.60, 0.14])
        m.body_pos[self.pad_body] = [pad_xy[0], pad_xy[1], 0.0]

        names = list(COLORS)
        chosen = rng.choice(len(names), size=S.N_CUBES, replace=False)
        self.color_of = [names[i] for i in chosen]
        for i, c in enumerate(self.color_of):
            m.geom_rgba[self.cube_geom[i]] = [*COLORS[c], 1.0]

        placed = []
        for i in range(S.N_CUBES):
            for _ in range(1000):
                xy = rng.uniform([0.36, -0.17], [0.62, 0.17])
                if np.linalg.norm(xy - pad_xy) < 0.085:
                    continue
                if all(np.linalg.norm(xy - p) > 0.085 for p in placed):
                    break
            placed.append(xy)
            yaw = rng.uniform(-np.deg2rad(20), np.deg2rad(20))
            qa = self.cube_qadr[i]
            d.qpos[qa:qa + 3] = [xy[0], xy[1], S.CUBE_HALF]
            d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        d.qpos[self.drawer_qadr] = 0.0
        start = HOME_TCP + (rng.uniform([-0.04, -0.06, -0.03], [0.04, 0.06, 0.03]) if start_jitter else 0.0)
        q = self.ik.solve(HOME_Q, start, self.tcp_quat, iters=100)
        d.qpos[self.arm_qadr] = q
        d.qpos[self.finger_qadr] = 0.04
        self._q_cmd = q.copy()
        self.grip_cmd = 0.0
        d.ctrl[:7] = q
        d.ctrl[7] = 255.0
        mujoco.mj_forward(m, d)
        for _ in range(50):  # let contacts settle
            mujoco.mj_step(m, d)
        self.t = 0
        return self.get_obs()

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray) -> dict:
        a = np.asarray(action, dtype=float)
        tcp = self.tcp_pos()
        target = np.clip(a[:3], tcp - MAX_STEP, tcp + MAX_STEP)
        target = np.clip(target, WS_LO, WS_HI)
        self.grip_cmd = 1.0 if a[3] > 0.5 else 0.0
        q_goal = self.ik.solve(self._q_cmd, target, self.tcp_quat)
        q_prev = self._q_cmd
        m, d = self.model, self.data
        d.ctrl[7] = 0.0 if self.grip_cmd > 0.5 else 255.0
        for k in range(self.n_substeps):
            alpha = min(1.0, (k + 1) / (0.6 * self.n_substeps))
            d.ctrl[:7] = q_prev + alpha * (q_goal - q_prev)
            mujoco.mj_step(m, d)
        self._q_cmd = q_goal
        self.t += 1
        return self.get_obs()

    # ------------------------------------------------------------ observation
    def get_state(self) -> np.ndarray:
        d = self.data
        return np.concatenate([
            self.tcp_pos(),
            [d.qpos[self.finger_qadr].sum()],
            d.qpos[self.arm_qadr],
        ]).astype(np.float32)

    def get_obs(self) -> dict:
        obs = {"state": self.get_state()}
        if self.render_enabled:
            obs["images"] = {c: self.render(c) for c in self.cameras}
        return obs

    def render(self, camera: str, size: int | None = None, width: int | None = None,
               height: int | None = None) -> np.ndarray:
        if width is not None:
            if self._big_renderer is None or (self._big_renderer.width, self._big_renderer.height) != (width, height):
                self._big_renderer = mujoco.Renderer(self.model, height, width)
            r = self._big_renderer
        else:
            if self._renderer is None:
                s = size or self.image_size
                self._renderer = mujoco.Renderer(self.model, s, s)
            r = self._renderer
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def close(self):
        for r in (self._renderer, self._big_renderer):
            if r is not None:
                r.close()
        self._renderer = self._big_renderer = None

    # ------------------------------------------------------ privileged state
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def finger_width(self) -> float:
        return float(self.data.qpos[self.finger_qadr].sum())

    def colors_present(self) -> list[str]:
        return list(self.color_of)

    def _cube_idx(self, color: str) -> int:
        return self.color_of.index(color)

    def cube_pos(self, color: str) -> np.ndarray:
        qa = self.cube_qadr[self._cube_idx(color)]
        return self.data.qpos[qa:qa + 3].copy()

    def bin_pos(self) -> np.ndarray:
        return self.model.body_pos[self.bin_body].copy()

    def pad_pos(self) -> np.ndarray:
        return self.model.body_pos[self.pad_body].copy()

    def handle_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.handle_site].copy()

    def drawer_opening(self) -> float:
        return float(-self.data.qpos[self.drawer_qadr])

    def gripper_touching(self, color: str) -> bool:
        g = self.cube_geom[self._cube_idx(color)]
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == g and c.geom2 in self.finger_geoms) or (c.geom2 == g and c.geom1 in self.finger_geoms):
                return True
        return False

    def snapshot(self) -> dict:
        """Full privileged scene state (for logging / determinism tests)."""
        return {
            "qpos": self.data.qpos.copy(),
            "colors": list(self.color_of),
            "bin": self.bin_pos(),
            "pad": self.pad_pos(),
            "frame": self.model.body_pos[self.frame_body].copy(),
        }


def default_gl():
    os.environ.setdefault("MUJOCO_GL", "egl")
