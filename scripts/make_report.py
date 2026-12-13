"""Build plots and markdown tables in results/ from the JSON/CSV outputs of the other scripts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
P = R / "plots"
P.mkdir(parents=True, exist_ok=True)
SKILLS = ["pick_place", "stack", "push", "open_drawer"]
C_EXPERT, C_POLICY, C_ALT = "#4C72B0", "#DD8452", "#55A868"


def load(p):
    p = R / p
    return json.load(open(p)) if p.exists() else None


def training_curves(run="act_v1"):
    p = R / "train" / run / "train_log.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p)))
    s = [int(r["step"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(s, [float(r["l1"]) for r in rows], label="train L1 (normalised actions)", color=C_EXPERT)
    ax[0].plot(s, [float(r["val_l1"]) for r in rows], label="val L1 (z = 0)", color=C_POLICY)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("L1"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(s, [float(r["kl"]) for r in rows], color=C_ALT)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("KL (CVAE)"); ax[1].grid(alpha=.3)
    fig.suptitle(f"ACT training ({run})"); fig.tight_layout(); fig.savefig(P / f"training_{run}.png", dpi=120); plt.close(fig)


def success_bars(expert, policy, name="success_per_skill.png"):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    for i, (lab, res, col) in enumerate([("scripted expert (privileged)", expert, C_EXPERT), ("learned ACT policy (pixels)", policy, C_POLICY)]):
        if res is None:
            continue
        S = res["summary"]
        xs = [j + (i - 0.5) * w for j in range(len(SKILLS))]
        ys = [S[s]["success_rate"] for s in SKILLS]
        err = [[y - S[s]["wilson95"][0] for s, y in zip(SKILLS, ys)], [S[s]["wilson95"][1] - y for s, y in zip(SKILLS, ys)]]
        ax.bar(xs, ys, w, yerr=err, capsize=3, label=lab, color=col)
        for x, s, y in zip(xs, SKILLS, ys):
            ax.text(x, y + 0.02, f"{S[s]['successes']}/{S[s]['trials']}", ha="center", fontsize=8)
    ax.set_xticks(range(len(SKILLS))); ax.set_xticklabels(SKILLS); ax.set_ylim(0, 1.12); ax.set_ylabel("success rate")
    ax.legend(loc="lower left", fontsize=8); ax.set_title("Per-skill success, 50 seeded trials each (95% Wilson CI)")
    fig.tight_layout(); fig.savefig(P / name, dpi=120); plt.close(fig)


def failure_bars(policy):
    if policy is None:
        return
    S = policy["summary"]
    cats = sorted({c for s in SKILLS for c in S[s]["failures"]})
    if not cats:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bottom = [0] * len(SKILLS)
    for c in cats:
        v = [S[s]["failures"].get(c, 0) for s in SKILLS]
        ax.bar(SKILLS, v, bottom=bottom, label=c)
        bottom = [b + x for b, x in zip(bottom, v)]
    ax.set_ylabel("failed trials (of 50)"); ax.legend(fontsize=8); ax.set_title("Learned policy: failure categories")
    fig.tight_layout(); fig.savefig(P / "policy_failures.png", dpi=120); plt.close(fig)


def planner_bars(pm, name="planner_exact_match.png"):
    if pm is None:
        return
    M = pm["metrics"]
    cats = ["single", "two_step", "three_step", "ordering", "implicit", "infeasible", "all"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    modes = list(M)
    w = 0.8 / len(modes)
    cols = {"rule": "#8C8C8C", "free": C_EXPERT, "constrained_scene": C_ALT, "constrained_vocab": C_POLICY}
    for i, m in enumerate(modes):
        ax.bar([j + (i - (len(modes) - 1) / 2) * w for j in range(len(cats))], [M[m][c]["exact_match"] for c in cats], w,
               label={"rule": "keyword baseline", "free": "LLM, free decoding", "constrained_scene": "LLM, constrained to scene cubes",
                      "constrained_vocab": "LLM, constrained to colour vocab + scene check"}.get(m, m),
               color=cols.get(m))
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([f"{c}\n(n={M[modes[0]][c]['n']})" for c in cats], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("exact-match rate"); ax.legend(fontsize=8)
    ax.set_title(f"Planner (prompt {pm['meta'].get('prompt', 'v1')}): exact match of the executed skill sequence")
    fig.tight_layout(); fig.savefig(P / name, dpi=120); plt.close(fig)


def scaling_plot():
    pts = []
    for d in sorted((R / "eval").glob("act_n*")):
        s = json.load(open(d / "summary.json"))["summary"]
        n = int(d.name.split("_n")[1])
        pts.append((n, s))
    full = load("eval/act_v1/summary.json")
    tr = load("train/act_v1/train_summary.json")
    if full and tr:
        pts.append((None, full["summary"]))
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = []
    for n, s in pts:
        xs.append(n if n is not None else -1)
    order = sorted(range(len(pts)), key=lambda i: (pts[i][0] is None, pts[i][0] or 0))
    labels = [str(pts[i][0]) if pts[i][0] is not None else "all" for i in order]
    for sk in SKILLS + ["all"]:
        ax.plot(range(len(order)), [pts[i][1][sk]["success_rate"] for i in order], marker="o", label=sk,
                lw=2.5 if sk == "all" else 1.2)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels)
    ax.set_xlabel("demos per skill used for training"); ax.set_ylabel("success rate (50 trials/skill)")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("Ablation: number of demonstrations")
    fig.tight_layout(); fig.savefig(P / "ablation_num_demos.png", dpi=120); plt.close(fig)


def long_horizon_bars(lh):
    if lh is None:
        return
    cfgs = [c for c in ("llm+expert", "oracle+policy", "llm+policy") if c in lh]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ys = [lh[c]["success_rate"] for c in cfgs]
    ax.bar(cfgs, ys, color=[C_EXPERT, C_ALT, C_POLICY][: len(cfgs)])
    for i, c in enumerate(cfgs):
        ax.text(i, ys[i] + 0.02, f"{lh[c]['successes']}/{lh[c]['trials']}", ha="center")
    ax.set_ylim(0, 1.1); ax.set_ylabel("full-instruction success")
    ax.set_title(f"Long-horizon instructions (2-3 skills), {lh['n_trials']} trials")
    fig.tight_layout(); fig.savefig(P / "long_horizon.png", dpi=120); plt.close(fig)


def fmt(S, k):
    x = S[k]
    return f"{x['success_rate']:.2f} ({x['successes']}/{x['trials']}, CI {x['wilson95'][0]:.2f}-{x['wilson95'][1]:.2f})"


def results_md():
    L = ["# Results summary (generated by scripts/make_report.py from the JSON files in results/)", ""]
    expert, policy = load("eval/expert/summary.json"), load("eval/act_v1/summary.json")
    if expert:
        L += ["## Per-skill success, 50 seeded trials per skill (seeds 100000+)", "",
              "| skill | scripted expert (privileged state) | learned ACT policy (pixels + proprio) |", "|---|---|---|"]
        for k in SKILLS + ["all"]:
            L.append(f"| {k} | {fmt(expert['summary'], k)} | {fmt(policy['summary'], k) if policy else 'n/a'} |")
        L.append("")
    if policy:
        L += ["## Learned-policy failure categories (counts of failed trials)", "", "| skill | failures |", "|---|---|"]
        for k in SKILLS:
            L.append(f"| {k} | {policy['summary'][k]['failures'] or '-'} |")
        L.append("")
    abl = sorted((R / "eval").glob("act_n*"))
    if abl and policy:
        L += ["## Ablation: demonstrations per skill", "", "| demos per skill | " + " | ".join(SKILLS) + " | all |",
              "|---" * (len(SKILLS) + 2) + "|"]
        for d in abl:
            S = json.load(open(d / "summary.json"))["summary"]
            L.append(f"| {d.name.split('_n')[1]} | " + " | ".join(f"{S[k]['success_rate']:.2f}" for k in SKILLS + ["all"]) + " |")
        S = policy["summary"]
        L.append("| all (200; push 167) | " + " | ".join(f"{S[k]['success_rate']:.2f}" for k in SKILLS + ["all"]) + " |")
        L.append("")
    for v in ("v1", "v2"):
        p = R / "planner" / f"prompt_{v}" / "planner_table.md"
        if p.exists():
            L += [f"## Planner, prompt {v} (70 hand-labelled instructions)", "", p.read_text().split("\n", 2)[2], ""]
    lh = load("long_horizon/summary.json")
    if lh:
        L += [f"## Long-horizon instructions ({lh['n_trials']} trials, 2-3 skills each, seeds 200000+)", "",
              f"Planner (constrained colour vocab + scene check, prompt v2) exact plan match: {lh['planner_exact_match']:.2f}", "",
              "| configuration | full-instruction success | goal completion | by #skills |", "|---|---|---|---|"]
        for c in ("llm+expert", "oracle+policy", "llm+policy"):
            if c in lh:
                x = lh[c]
                L.append(f"| {c} | {x['success_rate']:.2f} ({x['successes']}/{x['trials']}) | {x['goal_completion_rate']:.2f} | {x['by_n_steps']} |")
        L.append("")
    (R / "RESULTS.md").write_text("\n".join(L))


def main():
    training_curves()
    expert, policy = load("eval/expert/summary.json"), load("eval/act_v1/summary.json")
    success_bars(expert, policy)
    failure_bars(policy)
    planner_bars(load("planner/planner_metrics.json"))
    for v in ("v1", "v2"):
        pm = load(f"planner/prompt_{v}/planner_metrics.json")
        if pm:
            planner_bars(pm, name=f"planner_exact_match_prompt_{v}.png")
    scaling_plot()
    long_horizon_bars(load("long_horizon/summary.json"))
    results_md()
    print("plots:", sorted(p.name for p in P.glob("*.png")))


if __name__ == "__main__":
    main()
