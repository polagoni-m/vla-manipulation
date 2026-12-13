"""Evaluate planners on the hand-labelled instruction benchmark.

Usage: python scripts/eval_planner.py [--modes rule,free,constrained] [--model Qwen/Qwen2.5-1.5B-Instruct]
Writes results/planner/{planner_metrics.json, planner_predictions.jsonl, planner_table.md}.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from vlam.planner.llm import DEFAULT_MODEL, HFBackend, LLMPlanner
from vlam.planner.rule_based import rule_plan
from vlam.planner.schema import executed_plan, parse_plan, to_json


LABELS = {"rule": "keyword baseline", "free": "LLM free decoding", "constrained_scene": "LLM constrained (scene objects)",
          "constrained_vocab": "LLM constrained (colour vocab) + scene check"}


def score(items, preds):
    cats = defaultdict(lambda: defaultdict(int))
    for it, p in zip(items, preds):
        for c in ("all", it["category"]):
            cats[c]["n"] += 1
            cats[c]["parse_ok"] += int(p["parse_ok"])
            cats[c]["scene_ok"] += int(p["scene_ok"])
            cats[c]["exact"] += int(p["exact"])
    return {c: {"n": v["n"], "parse_valid": v["parse_ok"] / v["n"], "scene_valid": v["scene_ok"] / v["n"],
                "exact_match": v["exact"] / v["n"]} for c, v in cats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="benchmarks/planner_instructions.jsonl")
    ap.add_argument("--modes", default="rule,free,constrained_scene,constrained_vocab")
    ap.add_argument("--prompt", default="v2")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/models/hf"))
    ap.add_argument("--out", default="results/planner")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.bench)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    modes = a.modes.split(",")
    planner = None
    if any(m != "rule" for m in modes):
        planner = LLMPlanner(HFBackend(a.model, device=a.device, cache_dir=a.cache_dir), prompt=a.prompt)
    metrics, rows = {}, []
    for mode in modes:
        preds = []
        for it in items:
            if mode == "rule":
                steps = rule_plan(it["instruction"], it["colors"])
                text, lat = to_json(steps), 0.0
                res = parse_plan(text, it["colors"])
            else:
                text, res, lat = planner.plan(it["instruction"], it["colors"], mode=mode)
            p = {"id": it["id"], "mode": mode, "category": it["category"], "instruction": it["instruction"],
                 "colors": it["colors"], "output": text, "pred": res.plan, "gt": it["plan"],
                 "parse_ok": res.parse_ok, "scene_ok": res.scene_ok,
                 "executed": executed_plan(res), "exact": executed_plan(res) == it["plan"], "error": res.error, "latency_s": round(lat, 3)}
            preds.append(p)
            rows.append(p)
            print(mode, it["id"], "OK " if p["exact"] else "BAD", it["instruction"], "->", text, flush=True)
        metrics[mode] = score(items, preds)
        lats = [p["latency_s"] for p in preds]
        metrics[mode]["all"]["mean_latency_s"] = sum(lats) / len(lats)
    meta = {"model": a.model if planner else None, "prompt": a.prompt,
            "exact_match_definition": "executed plan (the plan if parse- and scene-valid, else the empty plan) equals the ground truth", "n_items": len(items), "decoding": "greedy",
            "few_shot_examples": 4, "fine_tuned": False}
    json.dump({"meta": meta, "metrics": metrics}, open(out / "planner_metrics.json", "w"), indent=2)
    with open(out / "planner_predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    cats = ["all", "single", "two_step", "three_step", "ordering", "implicit", "infeasible"]
    lines = ["| planner | " + " | ".join(f"{c} (n={metrics[modes[0]][c]['n']})" for c in cats) + " | parse-valid (all) |",
             "|---" * (len(cats) + 2) + "|"]
    for m in modes:
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{metrics[m][c]['exact_match']:.2f}" for c in cats)
                     + f" | {metrics[m]['all']['parse_valid']:.2f} |")
    (out / "planner_table.md").write_text("Exact-match rate of the full skill sequence\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("DONE")


if __name__ == "__main__":
    main()
