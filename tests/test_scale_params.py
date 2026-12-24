"""Episode sampling and model randomization: one definition, three implementations."""

import mujoco
import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vlam.contact import control as C  # noqa: E402
from vlam.contact import scenes as S  # noqa: E402
from vlam.scale import make_env  # noqa: E402
from vlam.scale import params as P  # noqa: E402
from vlam.scale.model import INNER, TaskModel  # noqa: E402

TASKS = S.TASKS


def test_generator_known_values_and_jax_bits():
    """Reference values of the PCG output hash, computed here with Python integers."""
    def pcg(x):
        s = (x * 747796405 + 2891336453) % 2 ** 32
        w = (((s >> ((s >> 28) + 4)) ^ s) * 277803737) % 2 ** 32
        return (w >> 22) ^ w

    x = np.array([0, 1, 2, 12345, 2 ** 31, 2 ** 32 - 1], dtype=np.uint32)
    want = [pcg(int(v)) for v in x]
    assert P.pcg(np, x).tolist() == want
    assert np.asarray(P.pcg(jnp, jnp.asarray(x))).tolist() == want
    u = P.uniform(np, 7, np.arange(1000)[:, None], np.arange(17)[None])
    expect = pcg(((3 + pcg((5 + pcg(7)) % 2 ** 32)) % 2 ** 32)) >> 8
    assert u[3, 5] == expect / 2 ** 24
    assert np.array_equal(u, np.asarray(P.uniform(jnp, 7, jnp.arange(1000)[:, None], jnp.arange(17)[None])))
    assert 0.0 <= u.min() and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.003
    assert abs(np.corrcoef(u.T) - np.eye(17)).max() < 0.15


@pytest.mark.parametrize("task", TASKS)
def test_parameters_agree_across_backends(task):
    ep = np.arange(500)
    ref = P.sample(np, task, 11, ep, P.WIDE)
    assert ref.shape == (500, P.NPARAM)
    jx = np.asarray(P.sample(jnp, task, 11, jnp.asarray(ep), P.WIDE))
    np.testing.assert_allclose(jx, ref, atol=5e-7, rtol=5e-7)
    n = 64
    env = make_env(task, "warp", n, device="cpu", seed=11, ranges="wide")
    env.reset(episodes=ep[-n:])
    np.testing.assert_allclose(env.params(), ref[-n:], atol=5e-7, rtol=5e-7)


@pytest.mark.parametrize("task", TASKS)
def test_parameters_depend_on_seed_and_episode_only(task):
    a = P.sample(np, task, 5, np.arange(40), P.WIDE)
    order = np.random.default_rng(0).permutation(40)
    assert np.array_equal(P.sample(np, task, 5, order, P.WIDE), a[order])
    assert np.array_equal(P.sample(np, task, 5, np.array([17]), P.WIDE)[0], a[17])
    assert not np.isclose(P.sample(np, task, 6, np.arange(40), P.WIDE)[:, 0], a[:, 0]).any()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("name", ["nominal", "full", "wide"])
def test_parameters_stay_in_range_and_fill_it(task, name):
    r = P.PRESETS[name]
    p = P.sample(np, task, 0, np.arange(4000), r)
    lo, hi = r.lo_hi()
    head = p[:, :P.LAYOUT]
    assert (head >= lo - 1e-12).all() and (head <= hi + 1e-12).all()
    wide = hi > lo
    span = (head.max(0) - head.min(0))[wide] / (hi - lo)[wide]
    assert (span > 0.99).all()
    xy = p[:, P.LAYOUT:P.LAYOUT + 2]
    centre = {"peg_in_hole": (0.55, 0.0), "stack3": (0.55, 0.0), "drawer": (0.66, 0.0)}[task]
    half = np.array([r.object_xy * (0.5 if task == "drawer" else 1.0), r.object_xy])
    assert (np.abs(xy - centre) <= half + 1e-12).all()
    assert (np.abs(xy - centre).max(0) > 0.98 * half).all()
    if task == "stack3":
        b = p[:, P.LAYOUT:P.LAYOUT + 6].reshape(-1, 3, 2)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            d = np.abs(b[:, i] - b[:, j])
            assert ((d[:, 0] > 0.13) | (d[:, 1] > 0.08)).all()
        assert np.abs(p[:, P.LAYOUT + 6:]).max() <= r.object_yaw + 1e-12
    else:
        assert (p[:, P.LAYOUT + 2:] == 0).all()


def test_full_ranges_match_the_cpu_suite():
    from vlam.contact.dr import DRConfig
    a, b = DRConfig.full(), P.FULL
    assert (a.friction, a.mass, a.damping, a.frictionloss, a.actuator_gain) == \
        (b.friction, b.mass, b.damping, b.frictionloss, b.gain)
    assert a.object_xy == b.object_xy and a.object_yaw == pytest.approx(b.object_yaw)


@pytest.mark.parametrize("task", TASKS)
def test_lean_model_has_the_same_dynamics(task):
    full, lean = S.build(task), S.build(task, lean=True)
    assert lean.nmesh == 0 and lean.ngeom < 15 < full.ngeom
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_invweight0", "dof_invweight0",
              "body_subtreemass", "dof_armature", "dof_damping", "actuator_gainprm", "jnt_range"):
        assert np.array_equal(getattr(full, f), getattr(lean, f)), f
    keep = (full.geom_contype != 0) | (full.geom_conaffinity != 0)
    for f in ("geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp", "geom_condim"):
        assert np.array_equal(getattr(full, f)[keep], getattr(lean, f)), f


@pytest.mark.parametrize("task", ["stack3", "drawer"])
def test_mass_randomization_matches_mj_setconst(task):
    """Scaling mass and inertia and then calling mj_setConst gives the same derived constants."""
    tm = TaskModel(task)
    p = P.nominal_params(task)
    p[0, P.MASS] = 2.5
    got = tm.fields(np, p)
    m = tm.model.__copy__()
    for b in tm.obj_bodies:
        m.body_mass[b] *= 2.5
        m.body_inertia[b] *= 2.5
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    for f in ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0"):
        np.testing.assert_allclose(got[f][0], getattr(m, f), rtol=1e-9, atol=1e-12, err_msg=f)


@pytest.mark.parametrize("task", TASKS)
def test_model_fields_agree_across_backends(task):
    env = make_env(task, "warp", 6, device="cpu", seed=2, ranges="wide")
    env.reset()
    tm = env.tm
    want = tm.fields(np, P.sample(np, task, 2, np.arange(6), P.WIDE))
    jx = tm.fields(jnp, P.sample(jnp, task, 2, jnp.arange(6), P.WIDE))
    assert set(want) == set(tm.field_names())
    for f, a in want.items():
        got = getattr(env.m, f).numpy().reshape(a.shape)
        tol = 1e-6 * max(1.0, np.abs(a).max())
        np.testing.assert_allclose(got, a, atol=tol, rtol=2e-6, err_msg=f"warp {f}")
        np.testing.assert_allclose(np.asarray(jx[f]), a, atol=tol, rtol=2e-6, err_msg=f"jax {f}")
    # each multiplier reaches its field, and only the intended entries
    k = 3
    p = env.params()[k]
    m = tm.model
    np.testing.assert_allclose(want["geom_friction"][k][:, 0], m.geom_friction[:, 0] * p[P.FRICTION], rtol=1e-6)
    assert np.array_equal(want["geom_friction"][k][:, 1:], m.geom_friction[:, 1:])
    np.testing.assert_allclose(want["actuator_gainprm"][k][:7, 0], np.array(C.ARM_KP) * p[P.GAIN], rtol=1e-6)
    np.testing.assert_allclose(want["actuator_biasprm"][k][:7, 1], -np.array(C.ARM_KP) * p[P.GAIN], rtol=1e-6)
    assert np.array_equal(want["actuator_gainprm"][k][7], m.actuator_gainprm[7])
    np.testing.assert_allclose(want["dof_damping"][k], m.dof_damping * p[P.DAMPING], rtol=1e-6)
    if task == "peg_in_hole":
        size = want["geom_size"][k][tm.peg_gid]
        assert size[0] == size[1] and INNER - size[0] == pytest.approx(p[P.CLEARANCE], abs=1e-9)
        assert want["geom_rbound"][k][tm.peg_gid] == pytest.approx(np.linalg.norm(size))


@pytest.mark.parametrize("task", TASKS)
def test_static_collision_geometry_follows_the_randomized_body(task):
    """MuJoCo Warp caches the world pose of geoms on fixed bodies; after a reset they must sit
    where C MuJoCo puts them."""
    kw = dict(seed=4, ranges="wide")
    c, w = make_env(task, "cpu", 4, **kw), make_env(task, "warp", 4, device="cpu", **kw)
    c.reset(), w.reset()
    q = c.get_state()
    w.set_state(q["qpos"], q["qvel"])
    want = np.stack([d.geom_xpos for d in c._shard.data])
    np.testing.assert_allclose(w.d.geom_xpos.numpy(), want, atol=1e-5)
