import mujoco
import numpy as np

from vlam.envs.tasks import Task, check_success, task_feasible


def _place(env, color, xyz):
    qa = env.cube_qadr[env.color_of.index(color)]
    env.data.qpos[qa:qa + 3] = xyz
    env.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


def test_pick_place_detector(env):
    env.reset(seed=5)
    c = env.colors_present()[0]
    t = Task("pick_place", {"object": c})
    assert not check_success(env, t)
    b = env.bin_pos()
    _place(env, c, [b[0], b[1], 0.026])
    assert check_success(env, t)
    assert not task_feasible(env, t)


def test_stack_detector(env):
    env.reset(seed=6)
    a, b = env.colors_present()[:2]
    t = Task("stack", {"object": a, "base": b})
    assert not check_success(env, t)
    pb = env.cube_pos(b)
    _place(env, a, [pb[0] + 0.005, pb[1], pb[2] + 0.04])
    assert check_success(env, t)
    _place(env, a, [pb[0] + 0.05, pb[1], pb[2] + 0.04])  # too far sideways
    assert not check_success(env, t)


def test_push_detector(env):
    env.reset(seed=7)
    c = env.colors_present()[1]
    t = Task("push", {"object": c})
    assert not check_success(env, t)
    p = env.pad_pos()
    _place(env, c, [p[0] + 0.02, p[1], 0.02])
    assert check_success(env, t)


def test_drawer_detector(env):
    env.reset(seed=8)
    t = Task("open_drawer")
    assert not check_success(env, t)
    env.data.qpos[env.drawer_qadr] = -0.12
    mujoco.mj_forward(env.model, env.data)
    assert check_success(env, t)
    assert not task_feasible(env, t)


def test_task_instruction_templates():
    t = Task("stack", {"object": "red", "base": "blue"})
    assert t.instruction(0) == "stack the red cube on the blue cube"
    assert Task.from_dict(t.to_dict()) == t
