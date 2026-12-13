"""Plan schema: JSON parsing and validation against the scene's object list.

A plan is ``{"plan": [step, ...]}`` where each step is one of
  {"skill": "pick_place", "object": <colour>}
  {"skill": "stack", "object": <colour>, "base": <colour>}   (object != base)
  {"skill": "push", "object": <colour>}
  {"skill": "open_drawer"}
An empty plan means the instruction cannot be carried out in this scene.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

SKILL_ARGS = {
    "pick_place": ("object",),
    "stack": ("object", "base"),
    "push": ("object",),
    "open_drawer": (),
}


class PlanError(ValueError):
    pass


@dataclass
class ParseResult:
    plan: list[dict] | None
    parse_ok: bool  # valid JSON with the expected structure / skill names / keys
    scene_ok: bool  # every referenced object exists in the scene and constraints hold
    error: str = ""


def extract_json(text: str) -> str:
    """Return the first balanced {...} block in ``text`` (LLMs often add prose/code fences)."""
    start = text.find("{")
    if start < 0:
        raise PlanError("no JSON object found")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise PlanError("unbalanced JSON")


def check_structure(obj) -> list[dict]:
    if not isinstance(obj, dict) or set(obj) != {"plan"} or not isinstance(obj["plan"], list):
        raise PlanError('top level must be {"plan": [...]}')
    steps = []
    for s in obj["plan"]:
        if not isinstance(s, dict) or "skill" not in s:
            raise PlanError(f"bad step {s!r}")
        skill = s["skill"]
        if skill not in SKILL_ARGS:
            raise PlanError(f"unknown skill {skill!r}")
        want = set(SKILL_ARGS[skill]) | {"skill"}
        if set(s) != want:
            raise PlanError(f"step {s!r} must have keys {sorted(want)}")
        if not all(isinstance(s[k], str) for k in SKILL_ARGS[skill]):
            raise PlanError(f"arguments must be strings: {s!r}")
        steps.append({"skill": skill, **{k: s[k] for k in SKILL_ARGS[skill]}})
    return steps


def check_scene(steps: list[dict], scene_objects: list[str]) -> None:
    for s in steps:
        for k in SKILL_ARGS[s["skill"]]:
            if s[k] not in scene_objects:
                raise PlanError(f"object {s[k]!r} not in scene {scene_objects}")
        if s["skill"] == "stack" and s["object"] == s["base"]:
            raise PlanError("cannot stack a cube on itself")


def parse_plan(text: str, scene_objects: list[str]) -> ParseResult:
    try:
        obj = json.loads(extract_json(text))
        steps = check_structure(obj)
    except (PlanError, json.JSONDecodeError) as e:
        return ParseResult(None, False, False, str(e))
    try:
        check_scene(steps, scene_objects)
    except PlanError as e:
        return ParseResult(steps, True, False, str(e))
    return ParseResult(steps, True, True)


def executed_plan(res: ParseResult) -> list[dict]:
    """What the robot would actually run: the plan if it is fully valid, else nothing (refusal)."""
    return res.plan if (res.parse_ok and res.scene_ok) else []


def to_json(steps: list[dict]) -> str:
    return json.dumps({"plan": steps})
