"""Scripted baselines and the Cartesian controller, written once for NumPy and JAX.

Every function takes an array namespace ``xp`` (``numpy`` or ``jax.numpy``), so the CPU
environment and the batched MJX rollout run exactly the same controller and the same
waypoint plans. A plan is four arrays: arrival times ``T`` (K,), TCP waypoints ``W`` (K, 3),
a gripper command ``G`` (K,) and a position-error saturation ``E`` (K,); G and E hold
during the segment that ends at waypoint k.
Between waypoints the target follows a minimum-jerk profile.

The controller is one damped-least-squares IK step per control tick plus gravity
compensation through the position servos: ``ctrl = q + dq + qfrc_bias / kp``. The
servos are the menagerie Panda position actuators, so contact forces make the arm
comply instead of tracking rigidly.
"""

from __future__ import annotations

from vlam.contact import scenes as S

CONTROL_DT = 0.02          # 50 Hz control; physics substeps = CONTROL_DT / timestep
IK_DAMPING = 0.05
MAX_DQ = 0.15              # rad per control tick
ERR_FREE = 0.05            # m, saturation of the Cartesian position error in free motion
ERR_INSERT = 0.01          # m, saturation during peg insertion (force-limited insertion)
INT_ZONE = 0.005           # m, integrate only while the error is below this
KI = 4.0                   # 1/s, integral gain on the (saturated) position error
INT_MAX = 0.001            # m, clamp on the integral contribution
GRIP_OPEN = 0.04           # finger position target (m per finger)

# Nominal kp of the 7 arm position actuators in mjx_panda.xml (gravity compensation uses
# these nominal values even when actuator gains are randomised).
ARM_KP = (1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0)

# --- plans -------------------------------------------------------------------
PEG_Z_ABOVE = 0.04
PEG_INSERT_DEPTH = 0.035   # commanded tip depth below the socket top (socket is 40 mm deep)
PEG_SUCCESS_DEPTH = 0.025

STACK_CARRY_Z = 0.15
STACK_DROP = 0.003
STACK_XY_TOL = 0.015
STACK_Z_TOL = 0.006

DRAWER_PULL = 0.16
DRAWER_SUCCESS = 0.12
DRAWER_GRASP_DZ = -0.005


def _pt(xp, x, y, z):
    return xp.stack([x, y, z])


def plan_peg(xp, home_tcp, hole_top):
    """Approach above the socket, descend, settle 0.4 s, insert 4 cm in 2 s, hold.

    The waypoints are for the peg tip (the controlled point in this task), so orientation
    errors under contact load do not shift the tip sideways. ``home_tcp`` is the tip at home.
    """
    off = 0.0
    hx, hy, hz = hole_top[0], hole_top[1], hole_top[2]
    W = xp.stack([
        home_tcp,
        _pt(xp, hx, hy, hz + PEG_Z_ABOVE + off),
        _pt(xp, hx, hy, hz + 0.005 + off),
        _pt(xp, hx, hy, hz + 0.005 + off),
        _pt(xp, hx, hy, hz - PEG_INSERT_DEPTH + off),
        _pt(xp, hx, hy, hz - PEG_INSERT_DEPTH + off),
    ])
    T = xp.asarray([0.0, 1.5, 2.2, 2.6, 4.6, 5.0])
    G = xp.zeros(6)
    E = xp.asarray([ERR_FREE, ERR_FREE, ERR_FREE, ERR_INSERT, ERR_INSERT, ERR_INSERT])
    return T, W, G, E


def plan_stack3(xp, home_tcp, block_pos):
    """block_pos: (3, 3) initial block centres. Put block1 on block0, then block2 on block1."""
    pts, times, grips = [home_tcp], [0.0], [0.0]
    t = 0.0
    base = block_pos[0]
    z0 = S.BLOCK_HALF
    for level, i in ((1, 1), (2, 2)):
        b = block_pos[i]
        place_z = z0 + 2 * S.BLOCK_HALF * level + STACK_DROP
        seq = [
            (_pt(xp, b[0], b[1], xp.asarray(STACK_CARRY_Z - 0.03)), 1.2 if level == 1 else 1.0, 0.0),
            (_pt(xp, b[0], b[1], z0), 0.6, 0.0),
            (_pt(xp, b[0], b[1], z0), 0.4, 1.0),
            (_pt(xp, b[0], b[1], xp.asarray(STACK_CARRY_Z)), 0.6, 1.0),
            (_pt(xp, base[0], base[1], place_z + 0.05), 1.0, 1.0),
            (_pt(xp, base[0], base[1], place_z), 0.6, 1.0),
            (_pt(xp, base[0], base[1], place_z), 0.4, 0.0),
            (_pt(xp, base[0], base[1], xp.asarray(STACK_CARRY_Z)), 0.6, 0.0),
        ]
        for p, dur, g in seq:
            t += dur
            pts.append(p)
            times.append(t)
            grips.append(g)
    pts.append(pts[-1])
    times.append(t + 1.0)  # settle with the gripper away
    grips.append(0.0)
    return xp.asarray(times), xp.stack(pts), xp.asarray(grips), xp.full((len(times),), ERR_FREE)


def plan_drawer(xp, home_tcp, handle_pos):
    hx, hy, hz = handle_pos[0], handle_pos[1], handle_pos[2]
    gz = hz + DRAWER_GRASP_DZ
    W = xp.stack([
        home_tcp,
        _pt(xp, hx, hy, gz + 0.08),
        _pt(xp, hx, hy, gz),
        _pt(xp, hx, hy, gz),
        _pt(xp, hx - DRAWER_PULL, hy, gz),
        _pt(xp, hx - DRAWER_PULL, hy, gz),
        _pt(xp, hx - DRAWER_PULL, hy, gz),
        _pt(xp, hx - DRAWER_PULL, hy, gz + 0.08),
    ])
    T = xp.asarray([0.0, 1.2, 1.8, 2.2, 5.4, 5.7, 6.0, 6.4])
    G = xp.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    return T, W, G, xp.full((8,), ERR_FREE)


def episode_length(task: str) -> float:
    import numpy as np
    z = np.zeros(3)
    if task == "peg_in_hole":
        T = plan_peg(np, z, z)[0]
    elif task == "stack3":
        T = plan_stack3(np, z, np.zeros((3, 3)))[0]
    else:
        T = plan_drawer(np, z, z)[0]
    return float(T[-1])


def target_at(xp, T, W, G, E, t):
    """Minimum-jerk target, gripper command and error saturation at time t (scalar)."""
    K = T.shape[0]
    k = xp.clip(xp.searchsorted(T, t, side="right"), 1, K - 1)
    t0, t1 = T[k - 1], T[k]
    s = xp.clip((t - t0) / xp.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    sm = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
    p = W[k - 1] + sm * (W[k] - W[k - 1])
    return p, G[k], E[k]


def _cross(xp, a, b):
    return xp.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def rot_error(xp, R, R_des):
    """Small-angle orientation error (world frame) taking R to R_des; columns are frame axes."""
    e = _cross(xp, R[:, 0], R_des[:, 0]) + _cross(xp, R[:, 1], R_des[:, 1]) + _cross(xp, R[:, 2], R_des[:, 2])
    return 0.5 * e


def arm_ctrl(xp, q, tcp, R, jacp7, jacr7, bias7, p_des, R_des, ctrl_lo, ctrl_hi, e_int, err_max,
             kp=ARM_KP):
    """One DLS IK step + gravity compensation -> position-servo targets for the 7 arm joints.

    The position error is saturated at ``err_max`` (per plan segment: small during peg
    insertion, which bounds the force the arm applies when the peg is blocked) and a clamped
    integral term, integrated per axis only while that axis error is below ``INT_ZONE``
    (anti-windup),
    removes the steady-state offset of the position servos. Returns ``(ctrl, e_int)``.
    jacp7, jacr7: (3, 7) translational/rotational Jacobians of the controlled site.
    """
    e_p = p_des - tcp
    n = xp.sqrt(xp.sum(e_p * e_p))
    e_p = e_p * xp.minimum(1.0, err_max / xp.maximum(n, 1e-12))
    e_int = xp.clip(e_int + KI * CONTROL_DT * e_p * (xp.abs(e_p) < INT_ZONE), -INT_MAX, INT_MAX)
    e = xp.concatenate([e_p + e_int, rot_error(xp, R, R_des)])
    J = xp.concatenate([jacp7, jacr7], axis=0)
    A = J @ J.T + (IK_DAMPING ** 2) * xp.eye(6)
    dq = J.T @ xp.linalg.solve(A, e)
    dq = xp.clip(dq, -MAX_DQ, MAX_DQ)
    ctrl = q + dq + bias7 / xp.asarray(kp)
    return xp.clip(ctrl, ctrl_lo, ctrl_hi), e_int


def grip_ctrl(xp, g):
    return GRIP_OPEN * (1.0 - g)
