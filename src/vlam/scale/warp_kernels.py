"""Warp kernels for everything around the physics step: scripted plan, IK controller, tracking,
reward and termination, episode sampling, model randomization, reset and observation.

They implement the definitions of ``batched.py`` and ``params.py`` per environment on the device,
so a control tick runs without touching the host. The tests compare each piece with the NumPy
version.
"""

import warp as wp
from mujoco_warp._src.types import vec10  # the 10-vector type of the actuator parameters

from vlam.contact import control as C
from vlam.contact import scenes as S
from vlam.scale import params as P
from vlam.scale.model import INNER

wp.set_module_options({"enable_backward": False})


class vec7(wp.types.vector(length=7, dtype=wp.float32)):
    pass


class mat67(wp.types.matrix(shape=(6, 7), dtype=wp.float32)):
    pass


class mat66(wp.types.matrix(shape=(6, 6), dtype=wp.float32)):
    pass


class vec6(wp.types.vector(length=6, dtype=wp.float32)):
    pass


PEG, STACK, DRAWER = wp.constant(0), wp.constant(1), wp.constant(2)
TASK_ID = {"peg_in_hole": 0, "stack3": 1, "drawer": 2}
KP = wp.constant(vec7(*C.ARM_KP))
PCG_MUL, PCG_INC = wp.constant(wp.uint32(747796405)), wp.constant(wp.uint32(2891336453))
PCG_OUT = wp.constant(wp.uint32(277803737))
U28, U22, U8, U4 = (wp.constant(wp.uint32(k)) for k in (28, 22, 8, 4))
X_LO, X_W = wp.constant(P.STACK_X[0]), wp.constant(P.STACK_X[1] - P.STACK_X[0])
Y_LO, Y_W = wp.constant(P.STACK_Y[0]), wp.constant(P.STACK_Y[1] - P.STACK_Y[0])
BADQACC = wp.constant(1 << 12)       # mujoco_warp OverflowType bits
ITER_BITS = wp.constant((1 << 9) | (1 << 10))
SOLVER_ITER = wp.constant(1 << 9)
F_UNSTABLE, F_OVERFLOW, F_SOLVER = wp.constant(1), wp.constant(2), wp.constant(4)


@wp.struct
class Cfg:
    task: int
    n_obj: int
    ticks: int           # rows of the plan tables
    auto_reset: int
    num_envs: int
    seed: wp.uint32
    tcp_sid: int
    ctrl_sid: int
    obj_sid: int
    root_bid: int
    place_bid: int
    peg_gid: int
    nq: int
    nv: int
    log_cap: int
    obj_offset: wp.vec3
    object_xy: float
    object_yaw: float
    moving: float
    arm: float


# ------------------------------------------------------------------ sampling
@wp.func
def pcg(x: wp.uint32) -> wp.uint32:
    s = x * PCG_MUL + PCG_INC
    w = ((s >> ((s >> U28) + U4)) ^ s) * PCG_OUT
    return (w >> U22) ^ w


@wp.func
def uniform(seed: wp.uint32, episode: int, stream: int) -> float:
    h = pcg(wp.uint32(episode) + pcg(wp.uint32(stream) + pcg(seed)))
    return float(h >> U8) * (1.0 / 16777216.0)


@wp.kernel
def sample_params(c: Cfg, mask: wp.array[int], episode: wp.array[int], lo: wp.array[float], hi: wp.array[float],
                  p: wp.array2d[float]):
    w = wp.tid()
    if mask[w] == 0:
        return
    ep = episode[w]
    for k in range(P.LAYOUT):
        p[w, k] = lo[k] + uniform(c.seed, ep, k) * (hi[k] - lo[k])
    for k in range(P.LAYOUT, P.NPARAM):
        p[w, k] = 0.0
    vx = 2.0 * uniform(c.seed, ep, P.LAYOUT) - 1.0
    vy = 2.0 * uniform(c.seed, ep, P.LAYOUT + 1) - 1.0
    if c.task == PEG:
        p[w, P.LAYOUT] = 0.55 + c.object_xy * vx
    elif c.task == DRAWER:
        p[w, P.LAYOUT] = 0.66 + 0.5 * c.object_xy * vx
    else:
        p[w, P.LAYOUT] = 0.55 + c.object_xy * vx
    p[w, P.LAYOUT + 1] = c.object_xy * vy
    if c.task == STACK:
        for b in range(1, 3):
            for t in range(P.STACK_TRIES):
                st = P.TRY_STREAM + 2 * ((b - 1) * P.STACK_TRIES + t)
                x = X_LO + X_W * uniform(c.seed, ep, st)
                y = Y_LO + Y_W * uniform(c.seed, ep, st + 1)
                clear = True
                for q in range(b):
                    if (wp.abs(x - p[w, P.LAYOUT + 2 * q]) <= P.CLEAR_X
                            and wp.abs(y - p[w, P.LAYOUT + 2 * q + 1]) <= P.CLEAR_Y):
                        clear = False
                p[w, P.LAYOUT + 2 * b] = x
                p[w, P.LAYOUT + 2 * b + 1] = y
                if clear:
                    break
        for i in range(3):
            p[w, P.LAYOUT + 6 + i] = c.object_yaw * (2.0 * uniform(c.seed, ep, P.LAYOUT + 6 + i) - 1.0)


# -------------------------------------------------- model fields (per episode)
@wp.kernel
def field_geom_friction(mask: wp.array[int], p: wp.array2d[float], base: wp.array[wp.vec3], out: wp.array2d[wp.vec3]):
    w, i = wp.tid()
    if mask[w] != 0:
        b = base[i]
        out[w, i] = wp.vec3(b[0] * p[w, P.FRICTION], b[1], b[2])


@wp.kernel
def field_scalar(mask: wp.array[int], p: wp.array2d[float], col: int, base: wp.array[float], out: wp.array2d[float]):
    """out = base * p[col]  (joint damping, drawer dry friction)."""
    w, i = wp.tid()
    if mask[w] != 0:
        out[w, i] = base[i] * p[w, col]


@wp.kernel
def field_gain(mask: wp.array[int], p: wp.array2d[float], base_g: wp.array[vec10], base_b: wp.array[vec10],
               gain: wp.array2d[vec10], bias: wp.array2d[vec10]):
    w, i = wp.tid()
    if mask[w] == 0:
        return
    # Copy first, then edit the copy. With `g, b = base_g[i], base_b[i]` Warp 1.20 binds g and b to
    # the array elements, so editing them changes the shared nominal values for every world.
    gain[w, i] = base_g[i]
    bias[w, i] = base_b[i]
    if i < 7:
        gain[w, i][0] = base_g[i][0] * p[w, P.GAIN]
        bias[w, i][1] = base_b[i][1] * p[w, P.GAIN]


@wp.kernel
def field_mass(c: Cfg, mask: wp.array[int], p: wp.array2d[float], own: wp.array[float], sub: wp.array[float],
               mass0: wp.array[float], inertia0: wp.array[wp.vec3], sub0: wp.array[float], inv0: wp.array[wp.vec2],
               mass: wp.array2d[float], inertia: wp.array2d[wp.vec3], submass: wp.array2d[float],
               inv: wp.array2d[wp.vec2]):
    w, i = wp.tid()
    if mask[w] == 0:
        return
    f = p[w, P.MASS]
    k = 1.0 + own[i] * (f - 1.0)
    r = 1.0 + own[i] * ((c.moving + c.arm) / (f * c.moving + c.arm) - 1.0)
    mass[w, i] = mass0[i] * k
    inertia[w, i] = inertia0[i] * k
    submass[w, i] = sub0[i] + sub[i] * (f - 1.0)
    inv[w, i] = inv0[i] * r


@wp.kernel
def field_dof_invweight(c: Cfg, mask: wp.array[int], p: wp.array2d[float], dofs: wp.array[float],
                        base: wp.array[float], out: wp.array2d[float]):
    w, i = wp.tid()
    if mask[w] != 0:
        r = (c.moving + c.arm) / (p[w, P.MASS] * c.moving + c.arm)
        out[w, i] = base[i] * (1.0 + dofs[i] * (r - 1.0))


@wp.kernel
def field_place(c: Cfg, mask: wp.array[int], p: wp.array2d[float], base: wp.array[wp.vec3],
                body_pos: wp.array2d[wp.vec3]):
    w = wp.tid()
    if mask[w] != 0:
        body_pos[w, c.place_bid] = wp.vec3(p[w, P.LAYOUT], p[w, P.LAYOUT + 1], base[c.place_bid][2])


@wp.kernel
def place_static_geoms(c: Cfg, mask: wp.array[int], body_pos: wp.array2d[wp.vec3], geom_bodyid: wp.array[int],
                       geom_pos: wp.array2d[wp.vec3], geom_xpos: wp.array2d[wp.vec3]):
    """Move the collision geometry of the placed body.

    MuJoCo Warp computes the world pose of geoms on world-fixed bodies once, in ``make_data``.
    Changing ``body_pos`` afterwards moves the body and its sites but not those geoms, without any
    error. The placed bodies have no rotation, so the offset is a translation."""
    w, g = wp.tid()
    if mask[w] != 0 and geom_bodyid[g] == c.place_bid:
        geom_xpos[w, g] = body_pos[w, c.place_bid] + geom_pos[w % geom_pos.shape[0], g]


@wp.kernel
def field_peg(c: Cfg, mask: wp.array[int], p: wp.array2d[float], size: wp.array2d[wp.vec3],
              rbound: wp.array2d[float], aabb: wp.array3d[wp.vec3]):
    w = wp.tid()
    if mask[w] == 0:
        return
    h = INNER - p[w, P.CLEARANCE]
    s = wp.vec3(h, h, S.PEG_HALF_LEN)
    size[w, c.peg_gid] = s
    rbound[w, c.peg_gid] = wp.length(s)
    aabb[w, c.peg_gid, 1] = s


# --------------------------------------------------------------------- reset
@wp.kernel
def reset_state(c: Cfg, mask: wp.array[int], p: wp.array2d[float], home_qpos: wp.array[float],
                home_cdof: wp.array[wp.spatial_vector], home_bias: wp.array[float], home_tcp: wp.vec3,
                home_ctrl_pos: wp.vec3, home_quat: wp.quat, home_com: wp.vec3,
                qpos: wp.array2d[float], qvel: wp.array2d[float], warmstart: wp.array2d[float],
                site_xpos: wp.array2d[wp.vec3], site_xquat: wp.array2d[wp.quat],
                cdof: wp.array2d[wp.spatial_vector], subtree_com: wp.array2d[wp.vec3], bias: wp.array2d[float],
                time: wp.array[float], overflow: wp.array[int], tick: wp.array[int], e_int: wp.array[wp.vec3],
                acc: wp.array2d[float], finished: wp.array[int]):
    """Put the environment at the start of its episode, including the kinematics the first
    controller call reads (all episodes start from the same arm configuration)."""
    w = wp.tid()
    if mask[w] == 0:
        return
    for i in range(c.nq):
        qpos[w, i] = home_qpos[i]
    for i in range(c.nv):
        qvel[w, i] = 0.0
        warmstart[w, i] = 0.0
    if c.task == STACK:
        for b in range(3):
            a = 9 + 7 * b
            half = 0.5 * p[w, P.LAYOUT + 6 + b]
            qpos[w, a] = p[w, P.LAYOUT + 2 * b]
            qpos[w, a + 1] = p[w, P.LAYOUT + 2 * b + 1]
            qpos[w, a + 2] = S.BLOCK_HALF
            qpos[w, a + 3] = wp.cos(half)
            qpos[w, a + 4] = 0.0
            qpos[w, a + 5] = 0.0
            qpos[w, a + 6] = wp.sin(half)
    site_xpos[w, c.tcp_sid] = home_tcp
    site_xpos[w, c.ctrl_sid] = home_ctrl_pos
    site_xquat[w, c.ctrl_sid] = home_quat
    if c.obj_sid >= 0:
        site_xpos[w, c.obj_sid] = c.obj_offset + wp.vec3(p[w, P.LAYOUT], p[w, P.LAYOUT + 1], 0.0)
    for i in range(7):
        cdof[w, i] = home_cdof[i]
        bias[w, i] = home_bias[i]
    subtree_com[w, c.root_bid] = home_com
    time[w] = 0.0
    overflow[w] = 0
    tick[w] = 0
    e_int[w] = wp.vec3(0.0)
    finished[w] = 0
    for i in range(4):
        acc[w, i] = 0.0


# ---------------------------------------------------------------- controller
@wp.kernel
def plan_action(c: Cfg, tick: wp.array[int], p: wp.array2d[float], base: wp.array[wp.vec3], coef: wp.array2d[float],
                grip: wp.array[float], action: wp.array[wp.vec4]):
    w = wp.tid()
    k = wp.min(tick[w], c.ticks - 1)
    x = base[k][0]
    y = base[k][1]
    for i in range(c.n_obj):
        x += coef[k, i] * (p[w, P.LAYOUT + 2 * i] + p[w, P.ERR_X])
        y += coef[k, i] * (p[w, P.LAYOUT + 2 * i + 1] + p[w, P.ERR_Y])
    action[w] = wp.vec4(x, y, base[k][2], grip[k])


@wp.func
def quat_axes(q: wp.quat) -> wp.mat33:
    """Rotation matrix of a MuJoCo quaternion (component order w, x, y, z)."""
    a, b, c, d = q[0], q[1], q[2], q[3]
    return wp.mat33(a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c),
                    2.0 * (b * c + a * d), a * a - b * b + c * c - d * d, 2.0 * (c * d - a * b),
                    2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a - b * b - c * c + d * d)


@wp.func
def chol_solve(A_in: mat66, b: vec6) -> vec6:
    """Solve A x = b for symmetric positive definite A."""
    A = A_in
    for j in range(6):
        s = A[j, j]
        for k in range(j):
            s -= A[j, k] * A[j, k]
        ljj = wp.sqrt(wp.max(s, 1e-12))
        A[j, j] = ljj
        for i in range(j + 1, 6):
            t = A[i, j]
            for k in range(j):
                t -= A[i, k] * A[j, k]
            A[i, j] = t / ljj
    x = b
    for i in range(6):
        t = x[i]
        for k in range(i):
            t -= A[i, k] * x[k]
        x[i] = t / A[i, i]
    for ii in range(6):
        i = 5 - ii
        t = x[i]
        for k in range(i + 1, 6):
            t -= A[k, i] * x[k]
        x[i] = t / A[i, i]
    return x


@wp.kernel
def controller(c: Cfg, tick: wp.array[int], action: wp.array[wp.vec4], emax: wp.array[float],
               ctrl_lo: wp.array[float], ctrl_hi: wp.array[float], qpos: wp.array2d[float],
               site_xpos: wp.array2d[wp.vec3], site_xquat: wp.array2d[wp.quat],
               cdof: wp.array2d[wp.spatial_vector], subtree_com: wp.array2d[wp.vec3], bias: wp.array2d[float],
               e_int: wp.array[wp.vec3], ctrl: wp.array2d[float]):
    w = wp.tid()
    k = wp.min(tick[w], c.ticks - 1)
    a = action[w]
    pos = site_xpos[w, c.ctrl_sid]
    ep = wp.vec3(a[0], a[1], a[2]) - pos
    ep = ep * wp.min(1.0, emax[k] / wp.max(wp.length(ep), 1e-12))
    ei = e_int[w]
    for i in range(3):
        if wp.abs(ep[i]) < C.INT_ZONE:
            ei[i] = ei[i] + C.KI * C.CONTROL_DT * ep[i]
        ei[i] = wp.clamp(ei[i], -C.INT_MAX, C.INT_MAX)
    e_int[w] = ei
    R = quat_axes(site_xquat[w, c.ctrl_sid])
    # desired axes (columns of R_DOWN): x -> +y, y -> +x, z -> -z
    er = 0.5 * (wp.cross(wp.vec3(R[0, 0], R[1, 0], R[2, 0]), wp.vec3(0.0, 1.0, 0.0))
                + wp.cross(wp.vec3(R[0, 1], R[1, 1], R[2, 1]), wp.vec3(1.0, 0.0, 0.0))
                + wp.cross(wp.vec3(R[0, 2], R[1, 2], R[2, 2]), wp.vec3(0.0, 0.0, -1.0)))
    e = vec6(ep[0] + ei[0], ep[1] + ei[1], ep[2] + ei[2], er[0], er[1], er[2])
    off = pos - subtree_com[w, c.root_bid]
    J = mat67()
    for j in range(7):
        ang = wp.spatial_top(cdof[w, j])
        lin = wp.spatial_bottom(cdof[w, j]) + wp.cross(ang, off)
        for i in range(3):
            J[i, j] = lin[i]
            J[i + 3, j] = ang[i]
    A = J @ wp.transpose(J)
    AA = mat66()
    for i in range(6):
        for j in range(6):
            AA[i, j] = A[i, j]
        AA[i, i] = AA[i, i] + C.IK_DAMPING * C.IK_DAMPING
    x = chol_solve(AA, e)
    for j in range(7):
        dq = 0.0
        for i in range(6):
            dq += J[i, j] * x[i]
        dq = wp.clamp(dq, -C.MAX_DQ, C.MAX_DQ)
        ctrl[w, j] = wp.clamp(qpos[w, j] + dq + bias[w, j] / KP[j], ctrl_lo[j], ctrl_hi[j])
    ctrl[w, 7] = C.GRIP_OPEN * (1.0 - wp.clamp(a[3], 0.0, 1.0))


# ------------------------------------------------------------------ tracking
@wp.kernel
def track_contacts(nacon: wp.array[int], dist: wp.array[float], world: wp.array[int], acc: wp.array2d[float],
                   ncon: wp.array[int]):
    i = wp.tid()
    if i < wp.min(nacon[0], dist.shape[0]):
        w = world[i]
        wp.atomic_add(ncon, w, 1)
        wp.atomic_max(acc, w, 1, -dist[i])


@wp.kernel
def track_counts(nefc: wp.array[int], acc: wp.array2d[float], ncon: wp.array[int]):
    w = wp.tid()
    acc[w, 2] = wp.max(acc[w, 2], float(ncon[w]))
    acc[w, 3] = wp.max(acc[w, 3], float(nefc[w]))
    ncon[w] = 0


@wp.kernel
def track_pool(nacon: wp.array[int], ncollision: wp.array[int], high: wp.array[int]):
    """High-water marks of the two shared contact buffers over the life of the environment."""
    high[0] = wp.max(high[0], nacon[0])
    high[1] = wp.max(high[1], ncollision[0])


@wp.kernel
def replay_ctrl(table: wp.array3d[float], k: wp.array[int], ctrl: wp.array2d[float]):
    w, i = wp.tid()
    ctrl[w, i] = table[k[0], w, i]


@wp.kernel
def advance_index(k: wp.array[int]):
    k[0] = k[0] + 1


# --------------------------------------------------------- end of the tick
@wp.kernel
def finish(c: Cfg, max_ticks: wp.array[int], p: wp.array2d[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
           site_xpos: wp.array2d[wp.vec3], overflow: wp.array[int], tick: wp.array[int], episode: wp.array[int],
           acc: wp.array2d[float], finished: wp.array[int],
           reward: wp.array[float], done: wp.array[int], success: wp.array[int], ended: wp.array[int],
           any_done: wp.array[int], count: wp.array[int], log_i: wp.array3d[int], log_f: wp.array3d[float]):
    w = wp.tid()
    tick[w] = tick[w] + 1
    bits = overflow[w]
    bad = (bits & BADQACC) != 0
    for i in range(c.nq):
        if not wp.isfinite(qpos[w, i]):
            bad = True
    for i in range(c.nv):
        if not wp.isfinite(qvel[w, i]):
            bad = True
    ok = False
    dense = 0.0
    m = wp.vec3(0.0)
    if c.task == PEG:
        tip = site_xpos[w, c.ctrl_sid]
        depth = c.obj_offset[2] - tip[2]
        lat = wp.length(wp.vec2(tip[0] - (p[w, P.LAYOUT] + c.obj_offset[0]),
                                tip[1] - (p[w, P.LAYOUT + 1] + c.obj_offset[1])))
        ok = depth >= C.PEG_SUCCESS_DEPTH and lat < INNER
        dense = -wp.abs(C.PEG_INSERT_DEPTH - depth) - lat
        m = wp.vec3(depth, lat, 0.0)
    elif c.task == DRAWER:
        op = -qpos[w, 9]
        ok = op >= C.DRAWER_SUCCESS
        dense = -wp.abs(C.DRAWER_PULL - op)
        m = wp.vec3(op, 0.0, 0.0)
    else:
        b0 = wp.vec3(qpos[w, 9], qpos[w, 10], qpos[w, 11])
        b1 = wp.vec3(qpos[w, 16], qpos[w, 17], qpos[w, 18])
        b2 = wp.vec3(qpos[w, 23], qpos[w, 24], qpos[w, 25])
        d1 = wp.length(wp.vec2(b1[0] - b0[0], b1[1] - b0[1]))
        d2 = wp.length(wp.vec2(b2[0] - b1[0], b2[1] - b1[1]))
        z1 = wp.abs(b1[2] - 3.0 * S.BLOCK_HALF)
        z2 = wp.abs(b2[2] - 5.0 * S.BLOCK_HALF)
        ok = d1 < C.STACK_XY_TOL and d2 < C.STACK_XY_TOL and z1 < C.STACK_Z_TOL and z2 < C.STACK_Z_TOL
        dense = (-wp.length(b1 - b0 - wp.vec3(0.0, 0.0, 2.0 * S.BLOCK_HALF))
                 - wp.length(b2 - b0 - wp.vec3(0.0, 0.0, 4.0 * S.BLOCK_HALF)))
        m = wp.vec3(d1, d2, wp.max(z1, z2))
    if bad:
        ok = False
        dense = 0.0
    r = dense + float(int(ok))
    acc[w, 0] = acc[w, 0] + r
    end = bad or tick[w] >= max_ticks[w]
    reward[w] = r
    success[w] = int(ok)
    done[w] = int(end)
    ended[w] = episode[w]
    if end and finished[w] == 0:
        flags = 0
        if bad:
            flags |= F_UNSTABLE
        if (bits & ~(BADQACC | ITER_BITS)) != 0:
            flags |= F_OVERFLOW
        if (bits & SOLVER_ITER) != 0:
            flags |= F_SOLVER
        s = count[w] % c.log_cap
        log_i[w, s, 0] = episode[w]
        log_i[w, s, 1] = int(ok)
        log_i[w, s, 2] = flags
        log_i[w, s, 3] = tick[w]
        for i in range(3):
            log_f[w, s, i] = m[i]
        for i in range(4):
            log_f[w, s, 3 + i] = acc[w, i]
        count[w] = count[w] + 1
        finished[w] = 1
    if end and c.auto_reset != 0:
        any_done[0] = 1
        episode[w] = episode[w] + c.num_envs


@wp.kernel
def observe(c: Cfg, p: wp.array2d[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
            site_xpos: wp.array2d[wp.vec3], obs: wp.array2d[float]):
    w = wp.tid()
    tcp = site_xpos[w, c.tcp_sid]
    for i in range(3):
        obs[w, i] = tcp[i]
    obs[w, 3] = qpos[w, 7] + qpos[w, 8]
    for i in range(7):
        obs[w, 4 + i] = qpos[w, i]
        obs[w, 11 + i] = qvel[w, i]
    if c.task == PEG:
        tip = site_xpos[w, c.ctrl_sid]
        for i in range(3):
            obs[w, 18 + i] = tip[i]
        obs[w, 21] = p[w, P.LAYOUT] + c.obj_offset[0]
        obs[w, 22] = p[w, P.LAYOUT + 1] + c.obj_offset[1]
        obs[w, 23] = c.obj_offset[2]
    elif c.task == DRAWER:
        h = site_xpos[w, c.obj_sid]
        obs[w, 18] = qpos[w, 9]
        obs[w, 19] = qvel[w, 9]
        for i in range(3):
            obs[w, 20 + i] = h[i]
    else:
        for i in range(21):
            obs[w, 18 + i] = qpos[w, 9 + i]
