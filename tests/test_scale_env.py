"""Batched environments: API, controller, resets, failure detection and backend agreement.

Warp runs on its CPU device here, so the whole file works without a GPU. MJX is checked on the
drawer task only (compiling the others on a CPU takes minutes)."""

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("jax")

from vlam.contact import control as C  # noqa: E402
from vlam.contact import scenes as S  # noqa: E402
from vlam.contact.env import R_DOWN, ContactEnv  # noqa: E402
from vlam.scale import batched as B  # noqa: E402
from vlam.scale import make_env  # noqa: E402
from vlam.scale import params as P  # noqa: E402
from vlam.scale.api import OVERFLOW, UNSTABLE  # noqa: E402
from vlam.scale.model import OBS_DIM, TaskModel  # noqa: E402

TASKS = S.TASKS


def make(task, backend, n, **kw):
    if backend == "warp":
        kw.setdefault("device", "cpu")
    return make_env(task, backend, n, **kw)


def draw_for(task, p):
    """The ContactEnv draw with the same layout and nominal physics."""
    d = dict(task=task, config="t", friction=1.0, mass=1.0, damping=1.0, frictionloss=1.0, actuator_gain=1.0,
             timestep=1.0)
    lay = p[P.LAYOUT:]
    if task == "peg_in_hole":
        d["hole_xy"] = lay[:2].tolist()
    elif task == "drawer":
        d["frame_xy"] = lay[:2].tolist()
    else:
        d["block_xy"], d["block_yaw"] = lay[:6].reshape(3, 2).tolist(), lay[6:9].tolist()
    return d


# --------------------------------------------------------------- definitions
@pytest.mark.parametrize("task", TASKS)
def test_cpu_backend_reproduces_contact_env(task):
    """Same observations and rewards as the single-environment suite, step by step."""
    env = make(task, "cpu", 2, ranges="nominal", seed=9, auto_reset=False)
    obs = env.reset()
    refs = []
    for i in range(2):
        e = ContactEnv(task, track_contacts=False)
        o, _ = e.reset(0, draw=draw_for(task, env.params()[i]))
        np.testing.assert_allclose(obs[i], o["state"], atol=1e-10)
        refs.append(e)
    for _ in range(env.tm.ticks):
        s = env.step()
        for i, e in enumerate(refs):
            o, r, done, _ = e.step(e.scripted_action())
            np.testing.assert_allclose(s.obs[i], o["state"], atol=1e-7)
            assert s.reward[i] == pytest.approx(r, abs=1e-7)
            assert bool(s.done[i]) == done
    assert s.success.tolist() == [e.success() for e in refs] == [True, True]


@pytest.mark.parametrize("task", TASKS)
def test_plan_tables_match_the_scripted_plan(task):
    tm = TaskModel(task)
    p = P.sample(np, task, 1, np.arange(5), P.WIDE)
    for i in range(5):
        xy = p[i, P.LAYOUT:P.LAYOUT + 2 * tm.n_obj].reshape(-1, 2) + p[i, P.ERR_X:P.ERR_Y + 1]
        T, W, G, E = tm._plan(xy)
        for k in range(0, tm.ticks, 7):
            act, emax = B.plan_action(np, tm, p[i:i + 1], np.array([k]))
            want, g, e = C.target_at(np, T, W, G, E, k * tm.tick_dt + C.CONTROL_DT)
            np.testing.assert_allclose(act[0], [*want, g], atol=1e-12)
            assert emax[0] == e


@pytest.mark.parametrize("task", TASKS)
def test_warp_plan_applies_the_pose_error(task):
    """The Warp kernel's scripted action equals the NumPy one for randomized episodes."""
    import warp as wp

    from vlam.scale import warp_kernels as K

    n = 6
    env = make(task, "warp", n, seed=2, ranges="wide")
    env.reset()
    tick = np.linspace(0, env.tm.ticks + 5, n).astype(np.int32)
    env.tick.assign(tick)
    wp.launch(K.plan_action, n, [env.c, env.tick, env.p, env.tab["base"], env.tab["coef"], env.tab["grip"], env.action],
              device="cpu")
    want, _ = B.plan_action(np, env.tm, P.sample(np, task, 2, np.arange(n), P.WIDE), tick)
    np.testing.assert_allclose(env.action.numpy(), want, atol=2e-7)


def test_controller_matches_the_reference_in_numpy_and_warp():
    """Random states: batched NumPy and the Warp kernel against control.arm_ctrl."""
    import warp as wp

    from vlam.scale import warp_kernels as K

    n = 16
    env = make("drawer", "warp", n, seed=1)
    env.reset()
    tm, d = env.tm, env.d
    rng = np.random.default_rng(0)
    q7 = S.HOME_Q + rng.uniform(-0.2, 0.2, (n, 7))
    pos = env.tm.home["ctrl_pos"] + rng.uniform(-0.03, 0.03, (n, 3))
    quat = tm.home["quat"] + rng.uniform(-0.05, 0.05, (n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    cdof = tm.home["cdof"] + rng.uniform(-0.1, 0.1, (n, 7, 6))
    com = tm.home["com"] + rng.uniform(-0.05, 0.05, (n, 3))
    bias = rng.uniform(-20, 20, (n, 7))
    e_int = rng.uniform(-1e-3, 1e-3, (n, 3))
    tick = rng.integers(0, tm.ticks, n)
    act = np.concatenate([pos + rng.uniform(-0.06, 0.06, (n, 3)) * (np.arange(n) % 3 > 0)[:, None]
                          + rng.uniform(-3e-3, 3e-3, (n, 3)), rng.uniform(-0.2, 1.2, (n, 1))], axis=1)
    import mujoco
    R = np.empty((n, 9))
    for i in range(n):
        mujoco.mju_quat2Mat(R[i], quat[i])
    R = R.reshape(n, 3, 3)
    ang, lin = cdof[:, :, :3], cdof[:, :, 3:] + np.cross(cdof[:, :, :3], (pos - com)[:, None])
    jac = np.concatenate([lin, ang], axis=2).transpose(0, 2, 1)
    emax = tm.tab_emax[tick]
    ctrl, ei = B.controller(np, tm, act, emax, q7, pos, R, jac, bias, e_int)
    for i in range(n):
        want, wi = C.arm_ctrl(np, q7[i], pos[i], R[i], jac[i, :3], jac[i, 3:], bias[i], act[i, :3], R_DOWN,
                              tm.ctrl_lo, tm.ctrl_hi, e_int[i], emax[i])
        np.testing.assert_allclose(ctrl[i, :7], want, atol=1e-12)
        np.testing.assert_allclose(ei[i], wi, atol=1e-15)
        assert ctrl[i, 7] == pytest.approx(C.grip_ctrl(np, np.clip(act[i, 3], 0, 1)))

    def put(arr, idx, val):
        a = arr.numpy()
        a[idx] = val
        arr.assign(a)

    put(d.qpos, np.s_[:, :7], q7), put(d.site_xpos, np.s_[:, tm.ctrl_sid], pos)
    put(d.site_xquat, np.s_[:, tm.ctrl_sid], quat), put(d.cdof, np.s_[:, :7], cdof)
    put(d.subtree_com, np.s_[:, tm.root_bid], com), put(d.qfrc_bias, np.s_[:, :7], bias)
    env.e_int.assign(e_int.astype(np.float32)), env.tick.assign(tick.astype(np.int32))
    env.action.assign(act.astype(np.float32))
    wp.launch(K.controller, n, [env.c, env.tick, env.action, env.tab["emax"], env.ctrl_lo, env.ctrl_hi, d.qpos,
              d.site_xpos, d.site_xquat, d.cdof, d.subtree_com, d.qfrc_bias, env.e_int, d.ctrl], device="cpu")
    np.testing.assert_allclose(d.ctrl.numpy(), ctrl, atol=2e-5)
    np.testing.assert_allclose(env.e_int.numpy(), ei, atol=1e-7)


@pytest.mark.parametrize("backend", ["cpu", "warp"])
@pytest.mark.parametrize("task", TASKS)
def test_success_and_reward_on_constructed_states(task, backend):
    """Move the objects into and just outside the success region and step once."""
    tm = TaskModel(task)
    n = 4
    p = np.repeat(P.nominal_params(task), n, axis=0)
    env = make(task, backend, n, auto_reset=False)
    env.reset(params=p)
    q = np.tile(tm.init_qpos(np, p[:1]), (n, 1))
    if task == "drawer":
        want = [False, False, True, True]
        q[:, 9] = [0.0, -(C.DRAWER_SUCCESS - 0.002), -(C.DRAWER_SUCCESS + 0.002), -C.DRAWER_PULL]
    elif task == "stack3":
        want = [True, False, False, False]
        for i in range(3):
            q[:, tm.obj_qadr[i]:tm.obj_qadr[i] + 3] = [0.6, 0.15, S.BLOCK_HALF * (1 + 2 * i)]
        q[1, tm.obj_qadr[2]] += C.STACK_XY_TOL + 0.001      # top block too far sideways
        q[2, tm.obj_qadr[1]] += C.STACK_XY_TOL + 0.001      # middle block too far sideways
        q[3, tm.obj_qadr[2] + 2] += C.STACK_Z_TOL + 0.006   # top block above its resting height
    else:
        want = [False] * n                                   # the arm is at home, far above the socket
    env.set_state(q, np.zeros((n, tm.model.nv)))
    s = env.step()
    assert s.success.tolist() == want
    ok, dense, meas = B.outcome(np, tm, p, env.get_state()["qpos"].astype(float),
                                s.obs[:, 18:21].astype(float) if task == "peg_in_hole" else np.zeros((n, 3)))
    np.testing.assert_allclose(s.reward, dense + np.array(want), atol=1e-5)


def test_peg_success_needs_depth_and_alignment():
    tm = TaskModel("peg_in_hole")
    p = np.repeat(P.nominal_params("peg_in_hole"), 5, axis=0)
    top = tm.object_top(np, p)
    tip = top.copy()
    tip[:, 2] -= [0.0249, 0.0251, 0.035, 0.035, -0.01]
    tip[:, 0] += [0.0, 0.0, 0.0104, 0.0106, 0.0]
    ok, dense, meas = B.outcome(np, tm, p, np.zeros((5, 9)), tip)
    assert ok.tolist() == [False, True, True, False, False]
    np.testing.assert_allclose(dense, [-0.0101, -0.0099, -0.0104, -0.0106, -0.045], atol=1e-9)
    np.testing.assert_allclose(meas[:, 0], [0.0249, 0.0251, 0.035, 0.035, -0.01], atol=1e-12)


# ------------------------------------------------------------- API contract
@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_shapes_and_argument_checks(backend):
    env = make("drawer", backend, 3)
    obs = env.reset()
    assert obs.shape == (3, OBS_DIM["drawer"]) == (3, env.obs_dim)
    s = env.step(np.tile([0.5, 0.0, 0.3, 0.0], (3, 1)))
    assert s.obs.shape == obs.shape and s.reward.shape == s.done.shape == s.success.shape == (3,)
    assert s.done.dtype == bool and s.episode.tolist() == [0, 1, 2]
    for bad in (np.zeros((3, 3)), np.zeros(4), np.zeros((2, 4))):
        with pytest.raises(ValueError):
            env.step(bad)
    with pytest.raises(ValueError):
        env.reset(episodes=np.arange(4))
    with pytest.raises(ValueError):
        env.reset(params=np.zeros((3, 4)))
    with pytest.raises(ValueError):
        env.step_ctrl(np.zeros((3, 7)))


def test_constructor_checks():
    for kw in (dict(task="nope"), dict(backend="nope"), dict(num_envs=0), dict(track="sometimes"), dict(max_ticks=0)):
        a = {"task": "drawer", "backend": "cpu", "num_envs": 2, **kw}
        with pytest.raises(ValueError):
            make_env(a.pop("task"), a.pop("backend"), a.pop("num_envs"), **a)
    with pytest.raises(ValueError):
        make_env("drawer", "warp", 1, device="cpu", mjw_options={"no_such_option": 1})


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_custom_actions_drive_the_arm(backend):
    env = make("drawer", backend, 2, auto_reset=False)
    start = env.reset()[:, :3]
    goal = start + [[0.03, 0.02, 0.02], [-0.02, 0.0, 0.03]]
    for _ in range(80):
        s = env.step(np.concatenate([goal, [[0.0], [1.0]]], axis=1))
    np.testing.assert_allclose(s.obs[:, :3], goal, atol=2e-3)
    assert s.obs[0, 3] > 0.075 and s.obs[1, 3] < 0.02   # open and closed gripper


# --------------------------------------------------------- seeding and resets
@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_replay_is_exact_and_independent_of_the_slot(backend):
    def run(episodes, ticks=60):
        env = make("stack3", backend, len(episodes), seed=5, ranges="full")
        env.reset(episodes=np.asarray(episodes))
        for _ in range(ticks):
            s = env.step()
        return s.obs

    a, b, c = run([0, 1, 2, 3]), run([0, 1, 2, 3]), run([3, 0, 1, 2])
    assert np.array_equal(a, b)
    np.testing.assert_allclose(c[[1, 2, 3, 0]], a, atol=0 if backend == "cpu" else 1e-4)
    assert np.abs(a[0] - a[1]).max() > 1e-3


@pytest.mark.parametrize("backend", ["cpu", "warp", "mjx"])
def test_auto_reset_starts_the_next_episode(backend):
    n, limit = 3, np.array([4, 6, 10])
    env = make("drawer", backend, n, seed=3, ranges="full", max_ticks=limit)
    first = env.reset()
    seen = []
    for k in range(1, 13):
        s = env.step()
        assert s.done.tolist() == [k % m == 0 for m in limit]
        for i in np.flatnonzero(s.done):
            seen.append((k, int(i), int(s.episode[i])))
            # the observation already belongs to the next episode of this slot
            nxt = int(s.episode[i]) + n
            fresh = make("drawer", "cpu", 1, seed=3, ranges="full").reset(episodes=np.array([nxt]))[0]
            np.testing.assert_allclose(s.obs[i], fresh, atol=2e-6)
            np.testing.assert_allclose(env.params()[i], P.sample(np, "drawer", 3, np.array([nxt]), P.FULL)[0], atol=1e-6)
    assert seen == [(4, 0, 0), (6, 1, 1), (8, 0, 3), (10, 2, 2), (12, 0, 6), (12, 1, 4)]
    assert np.abs(first - s.obs).max() > 1e-3
    r = env.drain()
    assert r["episode"].tolist() == [0, 1, 2, 3, 4, 6] and r["ticks"].tolist() == [4, 6, 10, 4, 6, 4]
    assert env.drain()["episode"].size == 0


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_an_episode_after_auto_reset_equals_the_same_episode_from_a_fresh_start(backend):
    """No state may leak through a reset: warm start, integrator, controller integral, model."""
    n = 2
    env = make("drawer", backend, n, seed=8, ranges="full", max_ticks=130, track="step")
    env.reset()
    env.run(130)               # both slots now start episodes 2 and 3
    a = [env.step() for _ in range(129)]
    fresh = make("drawer", backend, n, seed=8, ranges="full", max_ticks=130, track="step")
    fresh.reset(episodes=np.array([2, 3]))
    b = [fresh.step() for _ in range(129)]
    tol = 1e-9 if backend == "cpu" else 2e-4
    np.testing.assert_allclose(a[-1].obs, b[-1].obs, atol=tol)
    np.testing.assert_allclose(a[0].obs, b[0].obs, atol=min(tol, 1e-5))
    np.testing.assert_allclose([s.reward for s in a], [s.reward for s in b], atol=tol)


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_without_auto_reset_each_episode_is_logged_once(backend):
    env = make("drawer", backend, 2, auto_reset=False, max_ticks=3)
    env.reset()
    done = [env.step().done.all() for _ in range(6)]
    assert done == [False, False, True, True, True, True]
    assert env.drain()["episode"].tolist() == [0, 1]
    with pytest.raises(RuntimeError):
        env.run_episodes(4)


def test_log_overrun_is_an_error_not_a_loss():
    env = make("drawer", "warp", 1, max_ticks=1, log_capacity=4)
    env.reset()
    env.run(4)
    assert env.drain()["episode"].tolist() == [0, 1, 2, 3]
    env.run(5)
    with pytest.raises(RuntimeError, match="overran"):
        env.drain()


@pytest.mark.parametrize("backend", ["cpu", "warp", "mjx"])
def test_unstable_environment_is_flagged_and_recovers_alone(backend):
    kw = dict(seed=1, ranges="full", max_ticks=30)
    env, clean = make("drawer", backend, 3, **kw), make("drawer", backend, 3, **kw)
    env.reset(), clean.reset()
    for _ in range(5):
        env.step(), clean.step()
    env.inject_velocity(1, np.nan)
    s, c = env.step(), clean.step()
    assert s.done.tolist() == [False, True, False] and not s.success.any()
    assert np.isfinite(s.obs).all() and np.isfinite(s.reward).all()
    np.testing.assert_allclose(s.obs[[0, 2]], c.obs[[0, 2]], atol=1e-6)
    r = env.drain()
    assert r["episode"].tolist() == [1] and r["flags"][0] & UNSTABLE and r["ticks"][0] == 6
    for _ in range(10):
        s = env.step()
    assert np.isfinite(s.obs).all() and s.episode.tolist() == [0, 4, 2]


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_an_unstable_episode_is_never_a_success(backend, monkeypatch):
    """The simulator reports a bad acceleration while the drawer stands open: flagged, no success."""
    import mujoco

    env = make("drawer", backend, 2, auto_reset=False)
    env.reset()
    q = env.get_state()["qpos"].copy()
    q[:, 9] = -1.2 * C.DRAWER_SUCCESS
    env.set_state(q, np.zeros((2, env.tm.model.nv)))
    if backend == "cpu":
        from types import SimpleNamespace

        from vlam.scale import cpu_env

        def step(m, d, n):      # leaves the state as it is; the first environment gets the warning
            if d is env._shard.data[0]:
                d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number += 1
        monkeypatch.setattr(cpu_env, "mujoco", SimpleNamespace(**{**vars(mujoco), "mj_step": step}))
    else:
        from vlam.scale.warp_kernels import BADQACC
        env.d.overflow.assign(np.array([BADQACC, 0], dtype=np.int32))
    s = env.step()
    assert s.success.tolist() == [False, True]
    assert s.done.tolist() == [True, False] and s.reward[0] == 0.0
    r = env.drain()
    assert r["episode"].tolist() == [0] and r["success"].tolist() == [0] and r["flags"][0] & UNSTABLE


# ----------------------------------------------------------- buffer overflow
@pytest.mark.parametrize("kw", [dict(nconmax=6), dict(njmax=30)])
def test_full_buffers_are_flagged(kw):
    """Three resting blocks need 12 contacts and 48+ constraint rows."""
    small, ok = make("stack3", "warp", 2, max_ticks=3, **kw), make("stack3", "warp", 2, max_ticks=3)
    for env, want in ((small, True), (ok, False)):
        env.reset()
        env.run(3)
        flags = env.drain()["flags"]
        assert len(flags) == 2 and bool((flags & OVERFLOW).all()) == want == bool((flags & OVERFLOW).any())
    use = ok.buffer_use()
    assert 24 <= use["contacts"] <= use["capacity"]


def test_overflow_flag_clears_with_the_next_episode():
    env = make("stack3", "warp", 1, max_ticks=2)
    env.reset()
    env.d.overflow.fill_(1)
    env.run(4)
    flags = env.drain()["flags"]
    assert (flags & OVERFLOW > 0).tolist() == [True, False]


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_contact_tracking(backend):
    env = make("stack3", backend, 2, max_ticks=5, track="step")
    env.reset()
    env.run(5)
    r = env.drain()
    assert (r["ncon_max"] == 12).all()           # three resting blocks, four corners each
    assert (r["nefc_max"] >= 48).all()
    assert ((r["pen_max"] > 1e-6) & (r["pen_max"] < 1e-3)).all()


# -------------------------------------------------------------- agreement
def test_worker_pool_equals_in_process():
    kw = dict(seed=2, ranges="full", max_ticks=40, track="tick")
    with make("drawer", "cpu", 5, **kw) as a, make("drawer", "cpu", 5, workers=2, **kw) as b:
        ra, rb = a.run_episodes(10, chunk=20), b.run_episodes(10, chunk=20)
        for k in ra:
            assert np.array_equal(ra[k], rb[k]), k
        assert np.array_equal(a.fetch().obs, b.fetch().obs)


def test_worker_errors_reach_the_caller():
    with make("drawer", "cpu", 2, workers=1) as env:
        with pytest.raises(RuntimeError, match="worker failed"):
            env._all("run", "not a number")


@pytest.mark.parametrize("task,backend", [(t, "warp") for t in TASKS] + [("drawer", "mjx")])
def test_backend_agrees_with_c_mujoco_in_free_motion(task, backend):
    """Before contact the only difference is float32 (and, for MJX, how it integrates
    force-limited actuators, see docs/failure_modes.md)."""
    kw = dict(seed=6, ranges="full", auto_reset=False)
    a, b = make(task, "cpu", 3, **kw), make(task, backend, 3, **kw)
    a.reset(), b.reset()
    for _ in range(50):
        sa, sb = a.step(), b.step()
    np.testing.assert_allclose(sb.obs[:, :11], sa.obs[:, :11], atol=2e-4 if backend == "warp" else 5e-3)
    np.testing.assert_allclose(sb.reward, sa.reward, atol=2e-3)


@pytest.mark.parametrize("task", ["stack3", "drawer"])
def test_accelerations_agree_with_c_mujoco(task):
    """Unconstrained accelerations of objects with randomized mass, against C MuJoCo and against
    gravity. C MuJoCo reads their inertia from a derived constant, Warp rebuilds it."""
    n = 6
    p = np.repeat(P.nominal_params(task), n, axis=0)
    p[:, P.MASS] = np.linspace(0.5, 3.0, n)
    c, w = make(task, "cpu", n, auto_reset=False), make(task, "warp", n, auto_reset=False)
    c.reset(params=p), w.reset(params=p)
    st = c.get_state()
    q, v = st["qpos"].copy(), st["qvel"].copy()
    if task == "stack3":
        q[:, [11, 18, 25]] += 0.3       # blocks in free fall
    v[:, 9:] = 0.2
    for e in (c, w):
        e.set_state(q, v, ctrl=np.tile(c.tm.home["ctrl"], (n, 1)))
    want = c.get_state()["qacc_smooth"]
    np.testing.assert_allclose(w.get_state()["qacc_smooth"], want, rtol=1e-4, atol=2e-3)
    if task == "stack3":
        np.testing.assert_allclose(want[:, [11, 17, 23]], -9.81, rtol=1e-9)


@pytest.mark.parametrize("backend", ["warp", "mjx"])
def test_drawer_episode_has_the_same_outcome(backend):
    """One whole episode through grasp, pull and release."""
    kw = dict(seed=7, ranges="full", track="step")
    ra = make("drawer", "cpu", 2, **kw).run_episodes(2)
    rb = make("drawer", backend, 2, **kw).run_episodes(2)
    assert ra["success"].tolist() == rb["success"].tolist() == [1, 1]
    np.testing.assert_allclose(rb["m0"], ra["m0"], atol=5e-4)
    np.testing.assert_allclose(rb["pen_max"], ra["pen_max"], atol=3e-4)
    assert (rb["flags"] == 0).all()


def test_peg_contacts_match_c_mujoco_at_the_same_states():
    """Off-centre pegs at chamfer height: same contact pairs, same depth."""
    n = 6
    p = np.repeat(P.nominal_params("peg_in_hole"), n, axis=0)
    p[:, P.ERR_X] = np.linspace(0.0, 0.004, n)
    c = make("peg_in_hole", "cpu", n, auto_reset=False)
    c.reset(params=p)
    c.run(200)
    st = c.get_state()
    w = make("peg_in_hole", "warp", n, auto_reset=False)
    w.reset(params=p)
    w.set_state(st["qpos"], st["qvel"])
    c.set_state(st["qpos"], st["qvel"])
    touched = 0
    for (ga, da), (gb, db) in zip(c.contacts(), w.contacts()):
        # ignore grazing contacts within float32 position resolution
        pa = {tuple(sorted(g)) for g, d in zip(ga.tolist(), da) if d < -1.5e-7}
        pb = {tuple(sorted(g)) for g, d in zip(gb.tolist(), db) if d < -1.5e-7}
        assert pa == pb
        if pa:
            touched += 1
            assert db.min() == pytest.approx(da.min(), abs=3e-7)
    assert touched >= 4
