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
