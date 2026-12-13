"""Expert demonstration rollouts (with optional DART-style noise and scene pre-conditioning)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vlam.envs.tabletop import TabletopEnv
from vlam.envs.tasks import SKILL_BUDGET, SKILLS, Task, check_success, sample_task, task_feasible
from vlam.expert.scripted import ScriptedExpert


@dataclass
class Episode:
    seed: int
    task: Task
    instruction: str
    template_idx: int
    noise_std: float
    prior_task: Task | None
    success: bool
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    images: dict = field(default_factory=dict)  # camera -> list of HxWx3 uint8

    @property
    def length(self) -> int:
        return len(self.actions)


def run_expert_silently(env: TabletopEnv, task: Task, max_steps: int | None = None) -> bool:
    """Execute a task with the expert without recording or rendering."""
    render = env.render_enabled
    env.render_enabled = False
    ex = ScriptedExpert(env, task)
    for _ in range(max_steps or SKILL_BUDGET[task.skill] + 40):
        a = ex.act()
        if ex.done:
            break
        env.step(a)
    env.render_enabled = render
    return check_success(env, task)


def precondition_scene(env: TabletopEnv, rng: np.random.Generator, n_prior: int) -> Task | None:
    """Run up to ``n_prior`` random feasible expert skills so demos also start from
    'mid-sequence' scenes (drawer already open, a cube in the bin, a stack...).
    Returns the last prior task (or None)."""
    last = None
    for _ in range(n_prior):
        for _ in range(10):
            t = sample_task(rng, env.colors_present())
            if task_feasible(env, t):
                break
        else:
            return last
        run_expert_silently(env, t)
        last = t
    # Bring the arm back near the usual start region for the recorded skill.
    return last


def collect_episode(env: TabletopEnv, seed: int, skill: str, noise_std: float = 0.0,
                    prior_prob: float = 0.0, record: bool = True, template_idx: int | None = None) -> Episode:
    rng = np.random.default_rng(seed + 7919)
    env.render_enabled = False
    env.reset(seed=seed)
    prior = None
    if prior_prob > 0 and rng.random() < prior_prob:
        prior = precondition_scene(env, rng, 1)
    task = None
    for _ in range(20):
        t = sample_task(rng, env.colors_present(), skill)
        if task_feasible(env, t):
            task = t
            break
    if task is None:  # fall back to a fresh scene
        env.reset(seed=seed)
        prior = None
        task = sample_task(rng, env.colors_present(), skill)
    tidx = int(rng.integers(3)) if template_idx is None else template_idx
    ep = Episode(seed=seed, task=task, instruction=task.instruction(tidx), template_idx=tidx,
                 noise_std=noise_std, prior_task=prior, success=False)
    env.render_enabled = record
    obs = env.get_obs()
    ex = ScriptedExpert(env, task)
    budget = SKILL_BUDGET[task.skill]
    for _ in range(budget):
        a = ex.act()
        if ex.done:
            break
        if record:
            ep.states.append(obs["state"])
            ep.actions.append(a.astype(np.float32))
            for c, img in obs["images"].items():
                ep.images.setdefault(c, []).append(img)
        executed = a.copy()
        if noise_std > 0:
            executed[:3] += rng.normal(0.0, noise_std, size=3)
            ex.notify_executed(executed)
        obs = env.step(executed)
    ep.success = check_success(env, task) and ex.done
    return ep


__all__ = ["Episode", "collect_episode", "run_expert_silently", "precondition_scene", "SKILLS"]
