"""Contact suite: env API contracts, reset determinism, DR bounds, success detection,
and MJX-vs-CPU agreement (small N on the JAX CPU backend)."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vlam.contact import control as C  # noqa: E402
from vlam.contact import dr as DR  # noqa: E402
from vlam.contact import scenes as S  # noqa: E402
from vlam.contact.env import ContactEnv  # noqa: E402

STATE_DIM = {"peg_in_hole": 18 + 6, "stack3": 18 + 21, "drawer": 18 + 5}


def _gid(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)


@pytest.mark.parametrize("task", S.TASKS)
def test_scene_contact_parameters_match_table(task):
    m = S.build(task)
    kind = {"peg_in_hole": [("peg", "peg"), ("hole_wall0", "hole"), ("hole_chamfer0", "hole")],
            "stack3": [("block0_geom", "block"), ("block2_geom", "block")],
            "drawer": [("handle", "handle")]}[task] + [("floor", "floor")]
    for geom, k in kind:
        g = _gid(m, geom)
        c = S.CONTACT[k]
        assert m.geom_condim[g] == c["condim"]
        np.testing.assert_allclose(m.geom_friction[g], c["friction"])
        np.testing.assert_allclose(m.geom_solref[g], c["solref"])
        np.testing.assert_allclose(m.geom_solimp[g], c["solimp"])
        assert m.geom_margin[g] == c["margin"]
    assert m.opt.solver == S.SOLVERS["newton"] and m.opt.timestep == 0.002


def test_option_override():
    m = S.build("drawer", dict(timestep=0.005, solver="pgs", iterations=7))
    assert m.opt.timestep == 0.005 and m.opt.solver == mujoco.mjtSolver.mjSOL_PGS and m.opt.iterations == 7


def test_hole_clearance_is_half_a_millimetre():
    m = S.build("peg_in_hole")
    wall = _gid(m, "hole_wall0")  # +x wall: centre x = inner + wall/2
    inner = m.geom_pos[wall][0] - m.geom_size[wall][0]
    peg = _gid(m, "peg")
    assert inner - m.geom_size[peg][0] == pytest.approx(0.0005, abs=1e-9)


@pytest.mark.parametrize("task", S.TASKS)
def test_env_api_contract(task):
    env = ContactEnv(task)
    obs, info = env.reset(seed=1)
    assert obs["state"].shape == (STATE_DIM[task],)
    assert "dr" in info and info["dr"]["task"] == task
    act = env.scripted_action()
    assert act.shape == (4,)
    obs2, rew, done, inf = env.step(act)
    assert obs2["state"].shape == obs["state"].shape and np.all(np.isfinite(obs2["state"]))
    assert isinstance(rew, float) and done is False
    assert inf["t"] == pytest.approx(C.CONTROL_DT)
    assert env.n_substeps == 10
    ticks = 1
    while not done:
        _, _, done, _ = env.step(env.scripted_action())
        ticks += 1
    assert ticks == round(env.horizon / C.CONTROL_DT)


@pytest.mark.parametrize("task", S.TASKS)
def test_reset_is_deterministic(task):
    env = ContactEnv(task, dr=DR.DRConfig.full())
    a, ia = env.reset(seed=7)
    fa = {f: getattr(env.model, f).copy() for f in DR.Nominal.FIELDS}
    env.reset(seed=8)
    b, ib = env.reset(seed=7)
    np.testing.assert_array_equal(a["state"], b["state"])
    assert ia["dr"] == ib["dr"]
    for f, v in fa.items():
        np.testing.assert_array_equal(getattr(env.model, f), v)
    c, ic = env.reset(seed=8)
    assert ic["dr"] != ia["dr"]


def test_dr_draws_within_bounds_and_applied():
    cfg = DR.DRConfig.full()
    rng = np.random.default_rng(0)
    env = ContactEnv("stack3", dr=cfg)
    nom = DR.Nominal(S.build("stack3"))
    for _ in range(200):
        p = DR.sample(rng, "stack3", cfg)
        for k in DR.PHYS_KEYS:
            lo, hi = getattr(cfg, k)
            assert lo <= p[k] <= hi
        assert all(abs(y) <= cfg.object_yaw for y in p["block_yaw"])
        xy = np.array(p["block_xy"])
        assert all(DR.blocks_clear(xy[i], xy[j]) for i in range(3) for j in range(i))
    p = DR.sample(np.random.default_rng(1), "stack3", cfg)
    DR.apply_cpu(env.model, nom, "stack3", p)
    m = env.model
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block1")
    assert m.body_mass[b] == pytest.approx(nom.vals["body_mass"][b] * p["mass"])
    np.testing.assert_allclose(m.geom_friction[:, 0], nom.vals["geom_friction"][:, 0] * p["friction"])
    np.testing.assert_allclose(m.actuator_gainprm[:7, 0], nom.vals["actuator_gainprm"][:7, 0] * p["actuator_gain"])
    np.testing.assert_allclose(m.actuator_biasprm[:7, 1], nom.vals["actuator_biasprm"][:7, 1] * p["actuator_gain"])
    assert m.opt.timestep == pytest.approx(nom.timestep * p["timestep"])
    nom.restore(m)
    np.testing.assert_array_equal(m.body_mass, nom.vals["body_mass"])


def test_nominal_dr_changes_only_layout():
    p = DR.sample(np.random.default_rng(3), "drawer", DR.DRConfig.nominal())
    assert all(p[k] == 1.0 for k in DR.PHYS_KEYS)


def test_success_detectors_on_synthetic_states():
    env = ContactEnv("stack3")
    env.reset(seed=0)
    d = env.data
    for i, a in enumerate(env.block_qadr):
        d.qpos[a:a + 7] = [0.55, 0.0, S.BLOCK_HALF * (2 * i + 1), 1, 0, 0, 0]
    mujoco.mj_forward(env.model, d)
    assert env.success()
    d.qpos[env.block_qadr[2]] += 0.03  # top block 3 cm off the tower
    mujoco.mj_forward(env.model, d)
    assert not env.success()

    env = ContactEnv("drawer")
    env.reset(seed=0)
    env.data.qpos[env.drawer_qadr] = -0.15
    assert env.success()
    env.data.qpos[env.drawer_qadr] = -0.05
    assert not env.success()


@pytest.mark.parametrize("task", S.TASKS)
def test_scripted_baseline_succeeds_and_idle_fails(task):
    env = ContactEnv(task)
    assert env.rollout(seed=10000)["success"]
    env.reset(seed=10000)
    done = False
    hold = np.concatenate([env.home_tcp, [0.0]])
    while not done:
        _, _, done, _ = env.step(hold)
    assert not env.success()


def test_mjx_matches_cpu_small_batch():
    pytest.importorskip("mujoco.mjx")
    import jax  # noqa: F401
    from vlam.contact.mjx_rollout import MjxRollout, cpu_trajectory

    seeds = [10000, 10001]
    r = MjxRollout("drawer")
    res = r.run(seeds)
    assert res["qpos_traj"].shape == (2, r.ticks, r.env.model.nq)
    succ = r.success(seeds, res["qpos_final"])
    a = r.env.drawer_qadr
    for i, s in enumerate(seeds):
        tr, met = cpu_trajectory("drawer", s)
        assert succ[i] == met["success"]
        # float32 MJX vs float64 C: drawer opening within 2 mm over the whole episode
        assert np.max(np.abs(res["qpos_traj"][i][:, a] - tr[:, a])) < 2e-3
        # arm joints within 0.02 rad
        assert np.max(np.abs(res["qpos_traj"][i][:, :7] - tr[:, :7])) < 2e-2


def _mass_env(task, mode, mass=1.4):
    env = ContactEnv(task, dr=DR.DRConfig(mass=(mass, mass), mass_mode=mode))
    env.reset(3)
    return env


@pytest.mark.parametrize("task", ["stack3", "drawer"])
def test_mass_modes_change_what_they_say(task):
    nominal = S.build(task)
    b = DR.object_bodies(nominal, task)
    derived = ("body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0")
    for mode in DR.MASS_MODES:
        env = _mass_env(task, mode)
        m = env.model
        np.testing.assert_allclose(m.body_mass[b], 1.4 * nominal.body_mass[b])
        k = 1.4 if mode in ("inertia", "consistent") else 1.0
        np.testing.assert_allclose(m.body_inertia[b], k * nominal.body_inertia[b])
        # reference: MuJoCo's own mj_setConst on a model with the same mass and inertia
        ref = S.build(task)
        if mode in ("constants", "consistent"):
            ref.body_mass[b] *= 1.4
            ref.body_inertia[b] *= k
            mujoco.mj_setConst(ref, mujoco.MjData(ref))
        for f in derived:
            np.testing.assert_allclose(getattr(m, f), getattr(ref, f), rtol=1e-9, err_msg=f"{mode} {f}")
        env.reset(3, draw={**env.draw, "mass": 1.0, "mass_mode": "mass_only"})   # everything back to nominal
        for f in ("body_mass", "body_inertia") + derived:
            assert np.array_equal(getattr(m, f), getattr(nominal, f))


def test_default_mass_mode_leaves_draws_and_published_results_as_they_were():
    d = DR.sample(np.random.default_rng(10032), "stack3", DR.DRConfig.full())
    assert "mass_mode" not in d and d["mass"] == 1.3692379248754805     # as logged in results/contact_suite
    with pytest.raises(ValueError):
        DR.DRConfig(mass_mode="heavier")
    m = S.build("stack3")
    with pytest.raises(ValueError, match="mass_only"):
        DR.batch_model_fields(DR.Nominal(m), m, "stack3", [{**d, "mass_mode": "consistent"}])


def test_stacking_instability_of_seed_10032_comes_from_the_mass_mode():
    """The published failure (NaN, 49/50) reproduces; consistent mass properties remove it."""
    out = {}
    for mode in ("mass_only", "consistent"):
        cfg = DR.DRConfig.full()
        cfg.mass_mode = mode
        out[mode] = ContactEnv("stack3", dr=cfg, track_contacts=False).rollout(10032)
    assert out["mass_only"]["unstable"] and not out["mass_only"]["success"]
    assert out["consistent"]["success"] and not out["consistent"]["unstable"]
