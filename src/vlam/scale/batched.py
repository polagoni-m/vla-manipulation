"""Batched controller, observation, reward and success for NumPy and JAX (leading dimension N).

Same definitions as ``contact/control.py`` and ``contact/env.py``, which handle one environment
at a time; the tests compare the two. ``warp_kernels.py`` is the Warp version.
"""

from __future__ import annotations

import numpy as np

from vlam.contact import control as C
from vlam.contact import scenes as S
from vlam.contact.env import R_DOWN
from vlam.scale import params as P
from vlam.scale.model import INNER, TaskModel

BLOCK_Z = tuple(S.BLOCK_HALF * (1 + 2 * k) for k in range(3))


def plan_action(xp, tm: TaskModel, p, tick):
    """Scripted action (N, 4) = target xyz + gripper, and the error saturation (N,)."""
    k = xp.clip(tick, 0, tm.ticks - 1)
    tgt = xp.asarray(tm.tab_base)[k]
    coef = xp.asarray(tm.tab_coef)[k]                                # (N, n_obj)
    xy = p[:, P.LAYOUT:P.LAYOUT + 2 * tm.n_obj].reshape(p.shape[0], tm.n_obj, 2)
    xy = xy + p[:, None, P.ERR_X:P.ERR_Y + 1]                        # what the controller believes
    dxy = xp.sum(coef[:, :, None] * xy, axis=1)
    act = xp.concatenate([tgt[:, :2] + dxy, tgt[:, 2:3], xp.asarray(tm.tab_grip)[k][:, None]], axis=1)
    return act, xp.asarray(tm.tab_emax)[k]


def controller(xp, tm: TaskModel, action, emax, q7, pos, R, jac, bias7, e_int):
    """Damped-least-squares IK step + gravity compensation. Returns (ctrl (N, 8), e_int)."""
    e_p = action[:, :3] - pos
    n = xp.sqrt(xp.sum(e_p * e_p, axis=1))
    e_p = e_p * xp.minimum(1.0, emax / xp.maximum(n, 1e-12))[:, None]
    e_int = xp.clip(e_int + C.KI * C.CONTROL_DT * e_p * (xp.abs(e_p) < C.INT_ZONE), -C.INT_MAX, C.INT_MAX)
    Rd = xp.asarray(R_DOWN)
    # 0.5 * sum over axes of (current axis x desired axis)
    e_r = 0.5 * xp.sum(xp.cross(xp.swapaxes(R, 1, 2), xp.broadcast_to(Rd.T[None], R.shape), axis=2), axis=1)
    e = xp.concatenate([e_p + e_int, e_r], axis=1)
    A = jac @ xp.swapaxes(jac, 1, 2) + (C.IK_DAMPING ** 2) * xp.eye(6)[None]
    dq = (xp.swapaxes(jac, 1, 2) @ xp.linalg.solve(A, e[:, :, None]))[:, :, 0]
    dq = xp.clip(dq, -C.MAX_DQ, C.MAX_DQ)
    arm = xp.clip(q7 + dq + bias7 / xp.asarray(C.ARM_KP), xp.asarray(tm.ctrl_lo), xp.asarray(tm.ctrl_hi))
    grip = C.GRIP_OPEN * (1.0 - xp.clip(action[:, 3:4], 0.0, 1.0))
    return xp.concatenate([arm, grip], axis=1), e_int


def observe(xp, tm: TaskModel, p, qpos, qvel, tcp, ctrl_pos, handle):
    """Same layout as ContactEnv.obs()["state"]."""
    parts = [tcp, (qpos[:, 7] + qpos[:, 8])[:, None], qpos[:, :7], qvel[:, :7]]
    if tm.task == "peg_in_hole":
        parts += [ctrl_pos, tm.object_top(xp, p)]
    elif tm.task == "drawer":
        parts += [qpos[:, 9:10], qvel[:, 9:10], handle]
    else:
        parts += [qpos[:, 9:30]]
    return xp.concatenate(parts, axis=1)


def outcome(xp, tm: TaskModel, p, qpos, ctrl_pos):
    """(success, reward, measures (N, 3)) from the task state.

    measures: peg depth, peg lateral offset, 0 | opening, 0, 0 | xy offset of block 1 on 0,
    of block 2 on 1, largest height error. All in metres."""
    if tm.task == "peg_in_hole":
        top = tm.object_top(xp, p)
        depth = top[:, 2] - ctrl_pos[:, 2]
        lat = xp.sqrt(xp.sum((ctrl_pos[:, :2] - top[:, :2]) ** 2, axis=1))
        ok = (depth >= C.PEG_SUCCESS_DEPTH) & (lat < INNER)
        dense = -xp.abs(C.PEG_INSERT_DEPTH - depth) - lat
        meas = xp.stack([depth, lat, xp.zeros_like(lat)], axis=1)
    elif tm.task == "drawer":
        op = -qpos[:, 9]
        ok = op >= C.DRAWER_SUCCESS
        dense = -xp.abs(C.DRAWER_PULL - op)
        meas = xp.stack([op, xp.zeros_like(op), xp.zeros_like(op)], axis=1)
    else:
        b = [qpos[:, 9 + 7 * i:12 + 7 * i] for i in range(3)]
        d1 = xp.sqrt(xp.sum((b[1][:, :2] - b[0][:, :2]) ** 2, axis=1))
        d2 = xp.sqrt(xp.sum((b[2][:, :2] - b[1][:, :2]) ** 2, axis=1))
        z1, z2 = xp.abs(b[1][:, 2] - BLOCK_Z[1]), xp.abs(b[2][:, 2] - BLOCK_Z[2])
        ok = (d1 < C.STACK_XY_TOL) & (d2 < C.STACK_XY_TOL) & (z1 < C.STACK_Z_TOL) & (z2 < C.STACK_Z_TOL)
        dense = 0.0
        for k in (1, 2):
            g = b[k] - b[0] - xp.asarray(np.array([0.0, 0.0, 2 * S.BLOCK_HALF * k]))
            dense = dense - xp.sqrt(xp.sum(g * g, axis=1))
        meas = xp.stack([d1, d2, xp.maximum(z1, z2)], axis=1)
    return ok, dense, meas
