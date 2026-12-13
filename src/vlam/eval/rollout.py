"""Skill execution with any controller (scripted expert or learned policy) and failure tagging."""

from __future__ import annotations

import numpy as np

from vlam.envs.tasks import SKILL_BUDGET, Task, check_success
from vlam.expert.scripted import ScriptedExpert

FAILURE_CATEGORIES = (
    "wrong_object",      # a non-target cube was displaced while the target was not handled
    "grasp_missed",      # pick/stack: target cube never lifted
    "dropped_or_misplaced",  # pick/stack: target lifted but did not end in the goal
    "no_contact",        # push: target cube barely moved
    "push_off_target",   # push: target moved but did not end on the pad
    "handle_missed",     # drawer: drawer barely moved
    "partial_open",      # drawer: opened but less than the 10 cm threshold
    "other",
)


class Trace:
    def __init__(self, env, task: Task):
        self.task = task
        self.colors = env.colors_present()
        self.start = {c: env.cube_pos(c) for c in self.colors}
        self.max_z = {c: env.cube_pos(c)[2] for c in self.colors}
        self.max_open = env.drawer_opening()

    def update(self, env):
        for c in self.colors:
            self.max_z[c] = max(self.max_z[c], env.cube_pos(c)[2])
        self.max_open = max(self.max_open, env.drawer_opening())

    def categorize(self, env) -> str:
        t = self.task
        moved = {c: np.linalg.norm(env.cube_pos(c)[:2] - self.start[c][:2]) for c in self.colors}
        if t.skill == "open_drawer":
            return "handle_missed" if self.max_open < 0.02 else "partial_open"
        obj = t.args["object"]
        others = [c for c in self.colors if c not in (obj, t.args.get("base"))]
        lifted = self.max_z[obj] > self.start[obj][2] + 0.03
        target_handled = lifted or moved[obj] > 0.01
        if not target_handled and any(moved[c] > 0.03 or self.max_z[c] > self.start[c][2] + 0.03 for c in others):
            return "wrong_object"
        if t.skill in ("pick_place", "stack"):
            return "grasp_missed" if not lifted else "dropped_or_misplaced"
        if t.skill == "push":
            return "no_contact" if moved[obj] < 0.01 else "push_off_target"
        return "other"


def run_skill(env, task: Task, controller: str, runner=None, budget: int | None = None,
              instruction: str | None = None, frame_cb=None) -> dict:
    """Execute one skill from the current env state for a fixed step budget.

    controller: "expert" (privileged scripted expert) or "policy" (learned, via ``runner``).
    The learned policy always runs for the full budget (no privileged termination);
    the expert stops when its phase machine finishes.
    """
    budget = budget or SKILL_BUDGET[task.skill]
    trace = Trace(env, task)
    obs = env.get_obs()
    if controller == "expert":
        ex = ScriptedExpert(env, task)
    else:
        runner.reset(instruction or task.instruction(0))
    steps = 0
    for _ in range(budget):
        if controller == "expert":
            a = ex.act()
            if ex.done:
                break
        else:
            a = runner.act(obs)
        obs = env.step(a)
        trace.update(env)
        steps += 1
        if frame_cb is not None:
            frame_cb(env, obs)
    success = check_success(env, task)
    return {"success": bool(success), "steps": steps,
            "failure": None if success else trace.categorize(env)}
