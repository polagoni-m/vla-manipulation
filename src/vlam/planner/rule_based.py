"""Keyword/template baseline planner (no learning, no LLM).

Splits the instruction into clauses on sequencing words, detects a skill per
clause from keywords and binds colour words as arguments in order of mention.
It deliberately has no notion of reordering words ("before", "but first"),
negation ("except") or spatial descriptions ("at the bottom"), which is where
it is expected to fail.
"""

from __future__ import annotations

import re

from vlam.envs.tasks import COLORS

KNOWN_COLORS = list(COLORS) + ["purple", "orange", "pink", "black", "white_cube"]
_SPLIT = re.compile(r"\s*(?:,|;|\.|\bthen\b|\band then\b|\bafter that\b|\band\b)\s*", re.I)


def _skill_of(clause: str) -> str | None:
    c = clause.lower()
    if "drawer" in c:
        return "open_drawer"
    if any(w in c for w in ("push", "slide", "nudge", "pad")):
        return "push"
    if any(w in c for w in ("stack", "on top", "onto", " on the ", " on ")) and "bin" not in c:
        return "stack"
    if "bin" in c:
        return "pick_place"
    return None


def _colors(clause: str) -> list[str]:
    toks = re.findall(r"[a-z]+", clause.lower())
    return [t for t in toks if t in KNOWN_COLORS]


def rule_plan(instruction: str, scene_objects: list[str]) -> list[dict]:
    clauses = [c for c in _SPLIT.split(instruction) if c and c.strip()]
    steps: list[dict] = []
    pending: list[str] = []
    for cl in clauses:
        skill = _skill_of(cl)
        cols = _colors(cl)
        if skill is None:
            pending += cols
            continue
        if skill == "open_drawer":
            steps.append({"skill": "open_drawer"})
            pending = []
            continue
        if skill == "stack":
            cols = pending + cols
            if len(cols) >= 2:
                steps.append({"skill": "stack", "object": cols[0], "base": cols[1]})
            pending = []
            continue
        for c in pending + cols:
            steps.append({"skill": skill, "object": c})
        pending = []
    for s in steps:
        for k in ("object", "base"):
            if k in s and s[k] not in scene_objects:
                return []  # references something not in the scene -> infeasible
    return steps
