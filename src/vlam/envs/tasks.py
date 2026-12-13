"""Skill/task definitions, language templates and privileged success detectors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SKILLS = ("pick_place", "stack", "push", "open_drawer")

COLORS = {
    "red": (0.85, 0.10, 0.10),
    "green": (0.10, 0.65, 0.15),
    "blue": (0.10, 0.25, 0.90),
    "yellow": (0.95, 0.82, 0.10),
}

# Paraphrase templates used when recording demos. Index 0 is the canonical form
# that the planner->policy bridge uses at test time.
TEMPLATES = {
    "pick_place": [
        "put the {object} cube in the bin",
        "place the {object} cube into the bin",
        "pick up the {object} cube and drop it in the bin",
    ],
    "stack": [
        "stack the {object} cube on the {base} cube",
        "put the {object} cube on top of the {base} cube",
        "place the {object} cube onto the {base} cube",
    ],
    "push": [
        "push the {object} cube onto the white pad",
        "slide the {object} cube to the white pad",
        "push the {object} cube to the target pad",
    ],
    "open_drawer": [
        "open the drawer",
        "pull the drawer open",
        "slide the drawer out",
    ],
}

# Per-skill episode budgets in control steps (10 Hz), used both to truncate
# expert demos and as the fixed time budget when a learned policy executes a skill.
SKILL_BUDGET = {"pick_place": 110, "stack": 110, "push": 120, "open_drawer": 100}


@dataclass(frozen=True)
class Task:
    skill: str
    args: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.skill not in SKILLS:
            raise ValueError(f"unknown skill {self.skill!r}")

    def instruction(self, template_idx: int = 0) -> str:
        tpls = TEMPLATES[self.skill]
        return tpls[template_idx % len(tpls)].format(**self.args)

    def to_dict(self) -> dict:
        return {"skill": self.skill, **self.args}

    @staticmethod
    def from_dict(d: dict) -> "Task":
        d = dict(d)
        skill = d.pop("skill")
        return Task(skill, d)


def sample_task(rng: np.random.Generator, colors_present: list[str], skill: str | None = None) -> Task:
    skill = skill or SKILLS[rng.integers(len(SKILLS))]
    if skill == "open_drawer":
        return Task(skill, {})
    if skill == "stack":
        a, b = rng.choice(colors_present, size=2, replace=False)
        return Task(skill, {"object": str(a), "base": str(b)})
    return Task(skill, {"object": str(rng.choice(colors_present))})


# ---------------------------------------------------------------- success checks

def _in_bin(env, color: str) -> bool:
    p = env.cube_pos(color)
    b = env.bin_pos()
    from vlam.envs.scene import BIN_INNER_HALF, BIN_WALL_H

    return bool(np.all(np.abs(p[:2] - b[:2]) < BIN_INNER_HALF) and p[2] < BIN_WALL_H)


def _stacked(env, obj: str, base: str) -> bool:
    from vlam.envs.scene import CUBE_HALF

    pa, pb = env.cube_pos(obj), env.cube_pos(base)
    dz = pa[2] - pb[2]
    dxy = np.linalg.norm(pa[:2] - pb[:2])
    released = not env.gripper_touching(obj)
    return bool(abs(dz - 2 * CUBE_HALF) < 0.01 and dxy < 0.025 and released and not _in_bin(env, base))


def _on_pad(env, color: str) -> bool:
    from vlam.envs.scene import PAD_RADIUS

    p = env.cube_pos(color)
    return bool(np.linalg.norm(p[:2] - env.pad_pos()[:2]) < PAD_RADIUS and p[2] < 0.03)


def _drawer_open(env) -> bool:
    return bool(env.drawer_opening() > 0.10)


def check_success(env, task: Task) -> bool:
    if task.skill == "pick_place":
        return _in_bin(env, task.args["object"])
    if task.skill == "stack":
        return _stacked(env, task.args["object"], task.args["base"])
    if task.skill == "push":
        return _on_pad(env, task.args["object"])
    if task.skill == "open_drawer":
        return _drawer_open(env)
    raise ValueError(task.skill)


def task_feasible(env, task: Task) -> bool:
    """Whether a task makes sense in the current scene state (used to pick demo tasks)."""
    present = env.colors_present()
    for k in ("object", "base"):
        if k in task.args and task.args[k] not in present:
            return False
    if task.skill == "open_drawer":
        return not _drawer_open(env)
    obj = task.args["object"]
    if _in_bin(env, obj):
        return False
    if env.cube_pos(obj)[2] > 0.03:  # sitting on another cube
        return False
    if task.skill == "stack":
        base = task.args["base"]
        if _in_bin(env, base) or env.cube_pos(base)[2] > 0.03:
            return False
        if any(env.cube_pos(c)[2] > 0.03 and np.linalg.norm(env.cube_pos(c)[:2] - env.cube_pos(base)[:2]) < 0.03
               for c in present if c not in (obj, base)):
            return False
    if task.skill == "push" and _on_pad(env, obj):
        return False
    return True
