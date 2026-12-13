"""LLM task planner: a local, pretrained small instruction model used few-shot.

Default model: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0), run locally with
Hugging Face ``transformers``; it is NOT fine-tuned here.

Two decoding modes:
* ``free``: ordinary greedy decoding, then JSON extraction + validation;
* ``constrained_scene`` / ``constrained_vocab``: greedy decoding where, at every
  step, the highest-scoring token whose text keeps the output a valid prefix of
  the plan grammar (``grammar.py``) is chosen, so the output always parses.
  ``constrained_scene`` only allows cubes present in the scene; ``constrained_vocab``
  allows any colour word and leaves the scene check to the validator (a plan that
  references an absent cube is refused, i.e. executed as an empty plan).

The model interface is small (``next_token_logits``) so tests can plug in a
stub instead of a real LLM.
"""

from __future__ import annotations

import json
import time

import numpy as np

from vlam.planner import grammar
from vlam.planner.schema import ParseResult, parse_plan

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = """You are the task planner for a robot arm on a tabletop.
The scene contains some coloured cubes, a bin, a white target pad and a drawer.
The robot has exactly these skills:
  pick_place(object): pick up the <object> cube and put it in the bin
  stack(object, base): put the <object> cube on top of the <base> cube
  push(object): push the <object> cube onto the white pad
  open_drawer(): open the drawer
Translate the user's instruction into the ordered list of skill calls that carries it out.
Objects are named by colour only (for example "red"). Use only cubes that are listed in the scene.
If the instruction mentions a cube that is not in the scene, or asks for something no skill can do, answer with an empty plan.
Answer with JSON only, in exactly this format:
{"plan": [{"skill": "pick_place", "object": "red"}, {"skill": "stack", "object": "blue", "base": "green"}, {"skill": "push", "object": "red"}, {"skill": "open_drawer"}]}"""

# Prompt v2 (written after error analysis of v1 on the benchmark; see README):
# explicit rules against repeated / unrequested steps, push vs stack wording,
# refusal for absent cubes, and two more few-shot examples.
SYSTEM_PROMPT_V2 = SYSTEM_PROMPT + """
Rules:
- Include each requested action exactly once, in the order the user wants it done ("before X, do Y" means Y first). Never add actions the user did not ask for.
- Moving a cube onto the white pad is always push, never stack. stack is only for putting a cube on another cube.
- For a tower, stack from the bottom up: the bottom cube is never moved, every other cube is stacked on the one below it.
- If the instruction mentions a cube colour that is not in the scene, answer {"plan": []}."""

FEW_SHOT = [
    (["red", "blue", "yellow"], "drop the yellow cube in the bin",
     {"plan": [{"skill": "pick_place", "object": "yellow"}]}),
    (["green", "blue", "yellow"], "first put the blue cube on the yellow cube, then slide the green cube onto the pad",
     {"plan": [{"skill": "stack", "object": "blue", "base": "yellow"}, {"skill": "push", "object": "green"}]}),
    (["red", "green", "yellow"], "open the drawer and put the red and the green cube in the bin",
     {"plan": [{"skill": "open_drawer"}, {"skill": "pick_place", "object": "red"}, {"skill": "pick_place", "object": "green"}]}),
    (["red", "green", "blue"], "put the yellow cube on the red cube", {"plan": []}),
]

FEW_SHOT_V2 = FEW_SHOT + [
    (["red", "blue", "yellow"], "before stacking the red cube on the yellow cube, move the blue cube onto the pad",
     {"plan": [{"skill": "push", "object": "blue"}, {"skill": "stack", "object": "red", "base": "yellow"}]}),
    (["red", "green", "blue"], "make a tower: blue at the bottom, then green, then red",
     {"plan": [{"skill": "stack", "object": "green", "base": "blue"}, {"skill": "stack", "object": "red", "base": "green"}]}),
]

PROMPTS = {"v1": (SYSTEM_PROMPT, FEW_SHOT), "v2": (SYSTEM_PROMPT_V2, FEW_SHOT_V2)}


def user_message(instruction: str, scene_objects: list[str]) -> str:
    cubes = ", ".join(f"{c} cube" for c in scene_objects)
    return f"Scene: {cubes}, a bin, a white pad, a drawer.\nInstruction: {instruction}"


def build_messages(instruction: str, scene_objects: list[str], prompt: str = "v2") -> list[dict]:
    system, shots = PROMPTS[prompt]
    msgs = [{"role": "system", "content": system}]
    for objs, ins, plan in shots:
        msgs.append({"role": "user", "content": user_message(ins, objs)})
        msgs.append({"role": "assistant", "content": json.dumps(plan)})
    msgs.append({"role": "user", "content": user_message(instruction, scene_objects)})
    return msgs


class HFBackend:
    """transformers causal LM with an incremental KV-cache step function."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cuda", dtype: str = "bfloat16",
                 cache_dir: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), cache_dir=cache_dir).to(device).eval()
        self.device = device
        self.vocab = [self.tok.decode([i]) for i in range(len(self.tok))]
        self.eos_ids = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        self._past = None

    def prompt_ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").input_ids.to(self.device)

    def start(self, messages) -> np.ndarray:
        with self.torch.no_grad():
            out = self.model(self.prompt_ids(messages), use_cache=True)
        self._past = out.past_key_values
        return out.logits[0, -1].float().cpu().numpy()

    def step(self, token_id: int) -> np.ndarray:
        with self.torch.no_grad():
            ids = self.torch.tensor([[token_id]], device=self.device)
            out = self.model(ids, past_key_values=self._past, use_cache=True)
        self._past = out.past_key_values
        return out.logits[0, -1].float().cpu().numpy()


class LLMPlanner:
    def __init__(self, backend, max_new_tokens: int = 200, top_k_check: int = 64, prompt: str = "v2"):
        self.backend = backend
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k_check

    def _decode(self, messages, pattern=None) -> str:
        b = self.backend
        logits = b.start(messages)
        text = ""
        for _ in range(self.max_new_tokens):
            order = np.argsort(-logits)
            chosen = None
            if pattern is None:
                chosen = int(order[0])
                if chosen in b.eos_ids:
                    break
                text += b.vocab[chosen]
            else:
                for tid in order[: self.top_k] if self.top_k else order:
                    s = b.vocab[int(tid)]
                    if s and grammar.is_valid_prefix(pattern, text + s):
                        chosen = int(tid)
                        break
                if chosen is None:  # rare: search the whole vocabulary
                    for tid in order[self.top_k:]:
                        s = b.vocab[int(tid)]
                        if s and grammar.is_valid_prefix(pattern, text + s):
                            chosen = int(tid)
                            break
                if chosen is None:
                    break
                text += b.vocab[chosen]
                if grammar.is_complete(pattern, text):
                    break
            logits = b.step(chosen)
        return text

    def plan(self, instruction: str, scene_objects: list[str], mode: str = "constrained_vocab") -> tuple[str, ParseResult, float]:
        """mode: "free" | "constrained_scene" (grammar over the scene's cubes only) |
        "constrained_vocab" (grammar over all colour words; scene check afterwards, so a
        reference to an absent cube is detected and refused instead of silently replaced)."""
        t0 = time.time()
        msgs = build_messages(instruction, scene_objects, self.prompt)
        if mode == "constrained_scene":
            pattern = grammar.plan_pattern(scene_objects)
        elif mode == "constrained_vocab":
            pattern = grammar.plan_pattern(grammar.COLOR_VOCAB)
        elif mode == "free":
            pattern = None
        else:
            raise ValueError(mode)
        text = self._decode(msgs, pattern)
        return text, parse_plan(text, scene_objects), time.time() - t0
