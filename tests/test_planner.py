import json

import numpy as np
import pytest

from vlam.planner import grammar
from vlam.planner.llm import LLMPlanner, build_messages
from vlam.planner.rule_based import rule_plan
from vlam.planner.schema import parse_plan

SCENE = ["red", "green", "blue"]


def test_parse_valid_plan_with_prose():
    text = 'Sure! ```json\n{"plan": [{"skill": "pick_place", "object": "red"}, {"skill": "open_drawer"}]}\n```'
    r = parse_plan(text, SCENE)
    assert r.parse_ok and r.scene_ok
    assert r.plan == [{"skill": "pick_place", "object": "red"}, {"skill": "open_drawer"}]


@pytest.mark.parametrize("text,parse_ok,scene_ok", [
    ('{"plan": []}', True, True),
    ('{"plan": [{"skill": "pick_place", "object": "yellow"}]}', True, False),  # not in scene
    ('{"plan": [{"skill": "stack", "object": "red", "base": "red"}]}', True, False),  # self-stack
    ('{"plan": [{"skill": "fly", "object": "red"}]}', False, False),  # unknown skill
    ('{"plan": [{"skill": "push"}]}', False, False),  # missing argument
    ('{"plan": [{"skill": "open_drawer", "object": "red"}]}', False, False),  # extra argument
    ('{"steps": []}', False, False),
    ("no json here", False, False),
    ('{"plan": [', False, False),
])
def test_parse_and_validate(text, parse_ok, scene_ok):
    r = parse_plan(text, SCENE)
    assert (r.parse_ok, r.scene_ok) == (parse_ok, scene_ok)


def test_grammar_accepts_and_rejects():
    pat = grammar.plan_pattern(SCENE)
    good = json.dumps({"plan": [{"skill": "stack", "object": "blue", "base": "green"}, {"skill": "push", "object": "red"}]})
    assert grammar.is_complete(pat, good)
    assert grammar.is_valid_prefix(pat, good[:25])
    assert grammar.is_complete(pat, '{"plan": []}')
    assert not grammar.is_valid_prefix(pat, '{"plan": [{"skill": "pick_place", "object": "yel')
    assert not grammar.is_complete(pat, json.dumps({"plan": [{"skill": "stack", "object": "red", "base": "red"}]}))


class StubBackend:
    """Character-level fake LLM: random logits, or a scripted preferred output."""

    def __init__(self, preferred: str | None = None, seed: int = 0):
        chars = sorted(set('{}[]:," _abcdefghijklmnopqrstuvwxyz') | {"<eos>"})
        self.vocab = chars
        self.eos_ids = {chars.index("<eos>")}
        self.vocab[chars.index("<eos>")] = ""
        self.preferred = preferred
        self.rng = np.random.default_rng(seed)
        self.pos = 0

    def _logits(self):
        lg = self.rng.normal(size=len(self.vocab))
        if self.preferred is not None:
            if self.pos < len(self.preferred):
                lg[self.vocab.index(self.preferred[self.pos])] += 100
            else:
                lg[next(iter(self.eos_ids))] += 100
        return lg

    def start(self, messages):
        self.pos = 0
        return self._logits()

    def step(self, token_id):
        self.pos += 1
        return self._logits()


def test_constrained_decoding_always_valid():
    for seed in range(5):
        planner = LLMPlanner(StubBackend(seed=seed), max_new_tokens=400, top_k_check=0)
        text, res, _ = planner.plan("anything", SCENE, mode="constrained_scene")
        assert res.parse_ok and res.scene_ok, text


def test_constrained_decoding_follows_model_preference():
    want = '{"plan": [{"skill": "push", "object": "green"}]}'
    planner = LLMPlanner(StubBackend(preferred=want), max_new_tokens=200, top_k_check=0)
    text, res, _ = planner.plan("push green", SCENE, mode="constrained_scene")
    assert text == want and res.plan == [{"skill": "push", "object": "green"}]


def test_constrained_decoding_blocks_absent_object():
    bad = '{"plan": [{"skill": "push", "object": "yellow"}]}'
    planner = LLMPlanner(StubBackend(preferred=bad), max_new_tokens=200, top_k_check=0)
    _, res, _ = planner.plan("push yellow", SCENE, mode="constrained_scene")
    assert res.scene_ok
    assert all(s.get("object") != "yellow" for s in res.plan)


def test_free_decoding_parses_stub_output():
    want = '{"plan": [{"skill": "open_drawer"}]}'
    planner = LLMPlanner(StubBackend(preferred=want), max_new_tokens=200)
    text, res, _ = planner.plan("open it", SCENE, mode="free")
    assert text == want and res.scene_ok


def test_prompt_contains_scene_and_fewshot():
    msgs = build_messages("open the drawer", ["red", "green", "yellow"])
    assert msgs[0]["role"] == "system"
    assert "red cube, green cube, yellow cube" in msgs[-1]["content"]
    assert len(msgs) == 1 + 2 * 6 + 1
    assert len(build_messages("x", ["red"], prompt="v1")) == 1 + 2 * 4 + 1


def test_vocab_constrained_decoding_refuses_absent_object():
    from vlam.planner.schema import executed_plan

    bad = '{"plan": [{"skill": "push", "object": "yellow"}]}'
    planner = LLMPlanner(StubBackend(preferred=bad), max_new_tokens=200, top_k_check=0)
    text, res, _ = planner.plan("push yellow", SCENE, mode="constrained_vocab")
    assert text == bad and res.parse_ok and not res.scene_ok
    assert executed_plan(res) == []


@pytest.mark.parametrize("ins,plan", [
    ("put the red cube in the bin, then stack the blue one on the green one",
     [{"skill": "pick_place", "object": "red"}, {"skill": "stack", "object": "blue", "base": "green"}]),
    ("open the drawer", [{"skill": "open_drawer"}]),
    ("push the green cube onto the white pad", [{"skill": "push", "object": "green"}]),
    ("put the yellow cube in the bin", []),
])
def test_rule_baseline(ins, plan):
    assert rule_plan(ins, SCENE) == plan


def test_benchmark_file_is_consistent():
    from pathlib import Path

    items = [json.loads(l) for l in open(Path(__file__).parents[1] / "benchmarks" / "planner_instructions.jsonl")]
    assert len(items) >= 50
    for it in items:
        r = parse_plan(json.dumps({"plan": it["plan"]}), it["colors"])
        assert r.parse_ok and r.scene_ok, it
        if it["plan"]:
            assert grammar.is_complete(grammar.plan_pattern(it["colors"]), json.dumps({"plan": it["plan"]}))
