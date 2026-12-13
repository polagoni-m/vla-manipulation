import pytest

from vlam.envs.tasks import check_success, sample_task
from vlam.eval.rollout import run_skill


@pytest.mark.parametrize("skill", ["pick_place", "stack", "push", "open_drawer"])
def test_scripted_expert_succeeds(env, skill):
    import numpy as np

    wins = 0
    for seed in (100000, 100001, 100002):
        env.reset(seed=seed)
        task = sample_task(np.random.default_rng(seed), env.colors_present(), skill)
        r = run_skill(env, task, "expert")
        wins += r["success"]
        assert r["success"] == check_success(env, task)
    assert wins >= 2  # push is the least reliable expert skill


def test_expert_second_pick_place_into_occupied_bin(env):
    """Regression: dropping a second cube onto the first one at the bin centre left it
    above the rim. The expert now drops into a free corner when the bin is occupied."""
    from vlam.envs.tasks import Task

    wins = 0
    for seed in (200000, 200001):
        env.reset(seed=seed)
        a, b = env.colors_present()[:2]
        first = run_skill(env, Task("pick_place", {"object": a}), "expert")
        second = run_skill(env, Task("pick_place", {"object": b}), "expert")
        wins += first["success"] and second["success"] and check_success(env, Task("pick_place", {"object": a}))
    assert wins >= 1
