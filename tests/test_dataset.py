import numpy as np
import pytest

pytest.importorskip("lerobot")


def test_lerobot_roundtrip(tmp_path):
    from vlam.data.lerobot_io import DemoWriter, load_dataset_arrays
    from vlam.data.rollout import collect_episode
    from vlam.envs.tabletop import TabletopEnv

    env = TabletopEnv(image_size=32)
    root = tmp_path / "ds"
    w = DemoWriter(root, image_size=32)
    eps = []
    for seed, skill in ((0, "open_drawer"), (1, "pick_place")):
        ep = collect_episode(env, seed=seed, skill=skill, noise_std=0.005)
        assert ep.success and ep.length > 10
        w.add_episode(ep)
        eps.append(ep)
    w.finalize()
    d = load_dataset_arrays(root)
    n = sum(e.length for e in eps)
    assert d["state"].shape == (n, 11) and d["action"].shape == (n, 4)
    assert d["images"]["front"].shape == (n, 32, 32, 3)
    np.testing.assert_allclose(d["state"][: eps[0].length], np.stack(eps[0].states), atol=1e-6)
    np.testing.assert_allclose(d["action"][eps[0].length:], np.stack(eps[1].actions), atol=1e-6)
    assert d["task"][0] == eps[0].instruction and d["task"][-1] == eps[1].instruction
    # lossy video codec: frames must still be close to the rendered originals
    err = np.abs(d["images"]["wrist"][: eps[0].length].astype(int) - np.stack(eps[0].images["wrist"]).astype(int)).mean()
    assert err < 12
    assert [e["skill"] for e in d["episodes"]] == ["open_drawer", "pick_place"]
