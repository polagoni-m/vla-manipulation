"""Scene-specific grammar (regular language) of valid plans, used for constrained decoding.

The grammar is built from the scene's object list, so a constrained decoder can
only ever emit skills that exist and objects that are present in the scene
(and never stack a cube on itself). Prefix validity is checked with the
``regex`` package's partial matching.
"""

from __future__ import annotations

import itertools

import regex

WS = r"[ ]?"  # at most one space between JSON tokens
MAX_STEPS = 8
# Colour words the schema-level grammar accepts; the scene check happens afterwards.
COLOR_VOCAB = ["red", "green", "blue", "yellow", "purple", "orange", "pink", "black", "white", "brown", "gray"]


def _q(s: str) -> str:
    return '"' + regex.escape(s) + '"'


def _kv(k: str, v_alt: str) -> str:
    return _q(k) + WS + ":" + WS + v_alt


def step_pattern(objects: list[str]) -> str:
    objs = "(?:" + "|".join(_q(o) for o in objects) + ")"
    sep = WS + "," + WS
    alts = [
        r"\{" + WS + _kv("skill", _q("pick_place")) + sep + _kv("object", objs) + WS + r"\}",
        r"\{" + WS + _kv("skill", _q("push")) + sep + _kv("object", objs) + WS + r"\}",
        r"\{" + WS + _kv("skill", _q("open_drawer")) + WS + r"\}",
    ]
    pairs = [
        _kv("object", _q(a)) + sep + _kv("base", _q(b))
        for a, b in itertools.permutations(objects, 2)
    ]
    if pairs:
        alts.append(r"\{" + WS + _kv("skill", _q("stack")) + sep + "(?:" + "|".join(pairs) + ")" + WS + r"\}")
    return "(?:" + "|".join(alts) + ")"


def plan_pattern(objects: list[str], max_steps: int = MAX_STEPS) -> regex.Pattern:
    step = step_pattern(objects)
    sep = WS + "," + WS
    body = "(?:" + step + "(?:" + sep + step + "){0," + str(max_steps - 1) + "})?"
    return regex.compile(r"\{" + WS + _kv("plan", r"\[" + WS + body + WS + r"\]") + WS + r"\}")


def is_valid_prefix(pat: regex.Pattern, text: str) -> bool:
    return pat.fullmatch(text, partial=True) is not None


def is_complete(pat: regex.Pattern, text: str) -> bool:
    return pat.fullmatch(text) is not None
