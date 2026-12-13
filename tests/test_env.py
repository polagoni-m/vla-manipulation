import numpy as np

from vlam.envs.tabletop import ACTION_DIM, STATE_DIM, WS_HI, WS_LO


def test_reset_is_deterministic(env):
    env.reset(seed=3)
    a = env.snapshot()
    env.reset(seed=4)
    env.reset(seed=3)
    b = env.snapshot()
    assert a["colors"] == b["colors"]
    np.testing.assert_allclose(a["qpos"], b["qpos"], atol=1e-9)
    np.testing.assert_allclose(a["bin"], b["bin"])
    np.testing.assert_allclose(a["pad"], b["pad"])


def test_different_seeds_differ(env):
    env.reset(seed=1)
    a = env.snapshot()
    env.reset(seed=2)
    b = env.snapshot()
    assert not np.allclose(a["qpos"], b["qpos"])


def test_scene_layout_valid(env):
    for s in range(20):
        env.reset(seed=s)
        cols = env.colors_present()
        assert len(set(cols)) == 3
        pts = [env.cube_pos(c)[:2] for c in cols]
        for i in range(3):
            assert abs(env.cube_pos(cols[i])[2] - 0.02) < 2e-3  # resting on the table
            assert np.linalg.norm(pts[i] - env.pad_pos()[:2]) > 0.08
            for j in range(i + 1, 3):
                assert np.linalg.norm(pts[i] - pts[j]) > 0.08


def test_state_and_action_dims(env):
    obs = env.reset(seed=0)
    assert obs["state"].shape == (STATE_DIM,)
    tcp = env.tcp_pos()
    obs = env.step(np.r_[tcp, 0.0])
    assert obs["state"].shape == (STATE_DIM,)
    assert ACTION_DIM == 4


def test_tcp_tracks_target_and_respects_workspace(env):
    env.reset(seed=0, start_jitter=False)
    target = env.tcp_pos() + np.array([0.04, -0.03, -0.05])
    for _ in range(15):
        env.step(np.r_[target, 0.0])
    assert np.linalg.norm(env.tcp_pos() - target) < 0.01
    for _ in range(30):  # command far outside the workspace: must be clipped
        env.step(np.array([2.0, 2.0, -1.0, 0.0]))
    p = env.tcp_pos()
    assert np.all(p >= WS_LO - 0.02) and np.all(p <= WS_HI + 0.02)


def test_gripper_closes(env):
    env.reset(seed=0)
    tcp = env.tcp_pos()
    for _ in range(8):
        env.step(np.r_[tcp, 1.0])
    assert env.finger_width() < 0.01
    for _ in range(8):
        env.step(np.r_[tcp, 0.0])
    assert env.finger_width() > 0.07


def test_render_shapes():
    from vlam.envs.tabletop import TabletopEnv

    e = TabletopEnv(image_size=48, render=True)
    obs = e.reset(seed=0)
    for c in ("front", "wrist"):
        img = obs["images"][c]
        assert img.shape == (48, 48, 3) and img.dtype == np.uint8
        assert img.std() > 5  # not a blank frame
    e.close()
