"""Damped-least-squares differential IK for the Panda TCP site (position + orientation)."""

from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]


class DiffIK:
    """Iterative DLS IK on a scratch MjData so the simulation state is never touched.

    Solves for the 7 arm joints so that the TCP site reaches ``target_pos`` with
    orientation ``target_quat``; a null-space term pulls the arm towards a rest
    posture so the redundant DoF does not drift between calls.
    """

    def __init__(self, model: mujoco.MjModel, site: str = "tcp", damping: float = 1e-2,
                 rest_q: np.ndarray | None = None, nullspace_gain: float = 0.05):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        self.qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ARM_JOINTS])
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        self.lo = model.jnt_range[jids, 0]
        self.hi = model.jnt_range[jids, 1]
        self.damping = damping
        self.rest_q = rest_q
        self.ns_gain = nullspace_gain
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return pos, quat

    def solve(self, q_init: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray,
              iters: int = 30, tol: float = 2e-4, rot_weight: float = 0.5) -> np.ndarray:
        q = np.array(q_init, dtype=float).copy()
        err = np.zeros(6)
        cur_quat = np.zeros(4)
        neg = np.zeros(4)
        dq_quat = np.zeros(4)
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site_id]
            mujoco.mju_mat2Quat(cur_quat, self.data.site_xmat[self.site_id])
            err[:3] = target_pos - pos
            mujoco.mju_negQuat(neg, cur_quat)
            mujoco.mju_mulQuat(dq_quat, target_quat, neg)
            mujoco.mju_quat2Vel(err[3:], dq_quat, 1.0)
            err[3:] *= rot_weight
            if np.linalg.norm(err[:3]) < tol and np.linalg.norm(err[3:]) < 5 * tol:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dadr], rot_weight * self._jacr[:, self.dadr]])
            JJt = J @ J.T + (self.damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            if self.rest_q is not None:
                Jpinv = J.T @ np.linalg.inv(JJt)
                N = np.eye(7) - Jpinv @ J
                dq += N @ (self.ns_gain * (self.rest_q - q))
            q = np.clip(q + dq, self.lo, self.hi)
        return q
