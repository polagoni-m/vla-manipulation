"""Long-horizon instructions end to end: LLM planner -> sequence of skills -> executor.

Configurations (each over the same seeded trials):
  llm+policy    : constrained LLM plan, skills executed by the learned policy  (the full system)
  oracle+policy : ground-truth plan, learned policy                            (isolates policy errors)
  llm+expert    : constrained LLM plan, privileged scripted expert             (isolates planner errors)
A trial succeeds only if every goal condition of the ground-truth plan holds at the end.

Usage: python scripts/run_long_horizon.py --ckpt ~/data/vla/ckpt/act_v1/last.pt --out results/long_horizon
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

TEMPLATES = [
    ("put the {a} cube in the bin, then stack the {b} cube on the {c} cube",
     lambda a, b, c: [{"skill": "pick_place", "object": a}, {"skill": "stack", "object": b, "base": c}]),
    ("open the drawer, then push the {a} cube onto the white pad",
     lambda a, b, c: [{"skill": "open_drawer"}, {"skill": "push", "object": a}]),
    ("stack the {a} cube on the {b} cube and then open the drawer",
     lambda a, b, c: [{"skill": "stack", "object": a, "base": b}, {"skill": "open_drawer"}]),
    ("put the {a} cube and the {b} cube in the bin",
     lambda a, b, c: [{"skill": "pick_place", "object": a}, {"skill": "pick_place", "object": b}]),
    ("push the {a} cube onto the pad, then put the {b} cube in the bin",
     lambda a, b, c: [{"skill": "push", "object": a}, {"skill": "pick_place", "object": b}]),
    ("open the drawer, put the {a} cube in the bin, then stack the {b} cube on the {c} cube",
     lambda a, b, c: [{"skill": "open_drawer"}, {"skill": "pick_place", "object": a}, {"skill": "stack", "object": b, "base": c}]),
    ("push the {a} cube to the pad, then stack the {b} cube on the {c} cube",
     lambda a, b, c: [{"skill": "push", "object": a}, {"skill": "stack", "object": b, "base": c}]),
    ("put the {a} cube in the bin, then open the drawer, then push the {b} cube onto the pad",
     lambda a, b, c: [{"skill": "pick_place", "object": a}, {"skill": "open_drawer"}, {"skill": "push", "object": b}]),
]
_W = {}


def make_trials(n, seed_base):
    from vlam.envs.tabletop import TabletopEnv

    env = TabletopEnv(render=False)
    trials = []
    for k in range(n):
        seed = seed_base + k
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        a, b, c = [str(x) for x in rng.permutation(env.colors_present())]
        tpl, fn = TEMPLATES[k % len(TEMPLATES)]
        trials.append({"trial": k, "seed": seed, "template": k % len(TEMPLATES), "colors": env.colors_present(),
                       "instruction": tpl.format(a=a, b=b, c=c), "gt_plan": fn(a, b, c)})
    return trials


def _init(ckpt, device):
    from vlam.envs.tabletop import TabletopEnv
    from vlam.policy.runner import PolicyRunner

    _W["env"] = TabletopEnv(image_size=96, render=True)
    _W["runner"] = PolicyRunner(os.path.expanduser(ckpt), device=device, cache_dir=os.path.expanduser("~/models/hf"))


def execute(args):
    from vlam.envs.tasks import Task, check_success
    from vlam.eval.rollout import run_skill

    trial, config, plan, gif_path = args
    env, runner = _W["env"], _W["runner"]
    controller = "expert" if config.endswith("expert") else "policy"
    env.render_enabled = controller == "policy" or gif_path is not None
    env.reset(seed=trial["seed"])
    frames = []
    cb = None
    if gif_path:
        def cb(e, obs):
            big = e.render("overview", width=320, height=240)
            if "images" in obs:
                inset = np.concatenate([obs["images"]["front"], obs["images"]["wrist"]], axis=0)
                big[:inset.shape[0], -inset.shape[1]:] = inset
            frames.append(big)
    steps = []
    for st in plan or []:
        task = Task.from_dict(st)
        r = run_skill(env, task, controller, runner=runner, frame_cb=cb)
        steps.append({"task": st, **r})
    gt_tasks = [Task.from_dict(s) for s in trial["gt_plan"]]
    goals = [bool(check_success(env, t)) for t in gt_tasks]
    if gif_path and frames:
        import imageio

        imageio.mimsave(gif_path, frames[::2], duration=0.2, loop=0)
    return {**trial, "config": config, "plan": plan, "steps": steps, "goals_met": goals, "success": all(goals),
            "n_goals_met": int(sum(goals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed-base", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--configs", default="llm+policy,oracle+policy,llm+expert")
    ap.add_argument("--gif-trials", default="0,5")
    ap.add_argument("--out", default="results/long_horizon")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "gifs").mkdir(parents=True, exist_ok=True)
    trials = make_trials(a.trials, a.seed_base)

    # 1) plan every instruction with the local LLM (constrained decoding), then free the GPU.
    import torch

    from vlam.planner.llm import HFBackend, LLMPlanner
    from vlam.planner.schema import executed_plan

    planner = LLMPlanner(HFBackend(device=a.device, cache_dir=os.path.expanduser("~/models/hf")))
    for t in trials:
        text, res, lat = planner.plan(t["instruction"], t["colors"], mode="constrained_vocab")
        t["llm_plan"] = executed_plan(res)
        t["llm_plan_exact"] = t["llm_plan"] == t["gt_plan"]
        t["llm_latency_s"] = round(lat, 3)
        print("plan", t["trial"], "OK " if t["llm_plan_exact"] else "BAD", t["instruction"], "->", text, flush=True)
    del planner
    torch.cuda.empty_cache()

    gif_trials = {int(x) for x in a.gif_trials.split(",") if x}
    jobs = []
    for cfg in a.configs.split(","):
        for t in trials:
            plan = t["gt_plan"] if cfg.startswith("oracle") else t["llm_plan"]
            gif = str(out / "gifs" / f"{cfg.replace('+', '_')}_trial{t['trial']}.gif") if (t["trial"] in gif_trials and cfg == "llm+policy") else None
            jobs.append((t, cfg, plan, gif))
    rows = []
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.ckpt, a.device)) as pool:
        for r in pool.imap_unordered(execute, jobs):
            rows.append(r)
            print(r["config"], r["trial"], "OK " if r["success"] else "FAIL", r["instruction"], r["goals_met"], flush=True)
    rows.sort(key=lambda r: (r["config"], r["trial"]))
    with open(out / "trials.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"n_trials": a.trials, "planner_exact_match": float(np.mean([t["llm_plan_exact"] for t in trials])),
               "wall_time_s": round(time.time() - t0, 1)}
    for cfg in a.configs.split(","):
        rs = [r for r in rows if r["config"] == cfg]
        n_goals = sum(len(r["gt_plan"]) for r in rs)
        summary[cfg] = {"successes": int(sum(r["success"] for r in rs)), "trials": len(rs),
                        "success_rate": float(np.mean([r["success"] for r in rs])),
                        "goal_completion_rate": sum(r["n_goals_met"] for r in rs) / n_goals,
                        "by_n_steps": {str(n): float(np.mean([r["success"] for r in rs if len(r["gt_plan"]) == n]))
                                       for n in sorted({len(r["gt_plan"]) for r in rs})}}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
