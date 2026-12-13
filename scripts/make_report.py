"""Build plots and markdown tables in results/ from the JSON/CSV outputs of the other scripts."""
from __future__ import annotations

import csv
import json
import math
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


RUNS = [  # (results/eval dir, label, colour)
    ("expert", "scripted expert (privileged state)", C_EXPERT),
    ("act_v1", "ACT v1 (stride 16, shift aug)", "#C4AD66"),
    ("act_v2", "ACT v2 (stride 16, no aug)", "#8C8C8C"),
    ("act_v3", "ACT v3 (stride 8, shift aug)", C_POLICY),
]
FINAL = "act_v3"


def success_bars(name="success_per_skill.png"):
    runs = [(d, lab, col, load(f"eval/{d}/summary.json")) for d, lab, col in RUNS]
    runs = [r for r in runs if r[3] is not None]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / max(1, len(runs))
    for i, (d, lab, col, res) in enumerate(runs):
        S = res["summary"]
        xs = [j + (i - (len(runs) - 1) / 2) * w for j in range(len(SKILLS))]
        ys = [S[s]["success_rate"] for s in SKILLS]
        ci = [wilson(S[s]["successes"], S[s]["trials"]) for s in SKILLS]
        err = [[y - lo for (lo, _), y in zip(ci, ys)], [hi - y for (_, hi), y in zip(ci, ys)]]
        ax.bar(xs, ys, w, yerr=err, capsize=2, label=lab, color=col)
        for x, s, y in zip(xs, SKILLS, ys):
            ax.text(x, y + 0.02, f"{S[s]['successes']}", ha="center", fontsize=7)
    ax.set_xticks(range(len(SKILLS))); ax.set_xticklabels(SKILLS); ax.set_ylim(0, 1.38); ax.set_ylabel("success rate")
    ax.legend(loc="upper center", fontsize=7, ncol=2); ax.set_title("Per-skill success, 50 seeded trials each (95% Wilson CI; bar labels = successes)")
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
    ax.set_ylabel("failed trials (of 50)"); ax.legend(fontsize=8); ax.set_title(f"Learned policy ({FINAL}): failure categories")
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


def long_horizon_bars(lh):
    if lh is None:
        return
    cfgs = [c for c in ("oracle+expert", "llm+expert", "oracle+policy", "llm+policy") if c in lh]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ys = [lh[c]["success_rate"] for c in cfgs]
    ax.bar(cfgs, ys, color=[C_EXPERT if c.endswith("expert") else C_POLICY for c in cfgs])
    for i, c in enumerate(cfgs):
        ax.text(i, ys[i] + 0.02, f"{lh[c]['successes']}/{lh[c]['trials']}", ha="center")
    ax.set_ylim(0, 1.1); ax.set_ylabel("full-instruction success")
    ax.set_title(f"Long-horizon instructions (2-3 skills), {lh['n_trials']} trials")
    fig.tight_layout(); fig.savefig(P / "long_horizon.png", dpi=120); plt.close(fig)


def wilson(k, n, z=1.96):
    """95% Wilson interval, recomputed from the integer counts (summary.json stores it pre-rounded)."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(S, k):
    x = S[k]
    lo, hi = wilson(x["successes"], x["trials"])
    return f"{x['success_rate']:.2f} ({x['successes']}/{x['trials']}, CI {lo:.2f}-{hi:.2f})"


def results_md():
    L = ["# Results summary (generated by scripts/make_report.py from the JSON files in results/)", ""]
    runs = [(d, lab, load(f"eval/{d}/summary.json")) for d, lab, _ in RUNS]
    runs = [r for r in runs if r[2] is not None]
    policy = load(f"eval/{FINAL}/summary.json")
    if runs:
        L += ["## Per-skill success, 50 seeded trials per skill (seeds 100000+)", "",
              "| skill | " + " | ".join(lab for _, lab, _ in runs) + " |", "|---" * (len(runs) + 1) + "|"]
        for k in SKILLS + ["all"]:
            L.append(f"| {k} | " + " | ".join(fmt(res["summary"], k) for _, _, res in runs) + " |")
        L.append("")
    for d, lab, res in runs:
        if d == "expert":
            continue
        L += [f"## Failure categories: {lab} (counts of failed trials)", "", "| skill | failures |", "|---|---|"]
        for k in SKILLS:
            L.append(f"| {k} | {res['summary'][k]['failures'] or '-'} |")
        L.append("")
    full = "all (200 per skill, push 167)"
    abl = [("act_v1_n50", "stride 16", "4 px shift", "50 per skill", "30k"), ("act_v1", "stride 16", "4 px shift", full, "30k"),
           ("act_v2", "stride 16", "none", full, "20k"), ("act_v3", "stride 8", "4 px shift", full, "30k")]
    abl = [(*x, load(f"eval/{x[0]}/summary.json")) for x in abl]
    abl = [x for x in abl if x[-1] is not None]
    if len(abl) > 1:
        L += ["## Policy variants and ablations (same 50 seeds per skill)", "",
              "| run | image features | augmentation | demos | train steps | " + " | ".join(SKILLS) + " | all |",
              "|---" * (len(SKILLS) + 6) + "|"]
        for d, a, aug, n, st, res in abl:
            S = res["summary"]
            L.append(f"| {d} | {a} | {aug} | {n} | {st} | " + " | ".join(f"{S[k]['successes']}/{S[k]['trials']}" for k in SKILLS + ["all"]) + " |")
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
        for c in ("oracle+expert", "llm+expert", "oracle+policy", "llm+policy"):
            if c in lh:
                x = lh[c]
                L.append(f"| {c} | {x['success_rate']:.2f} ({x['successes']}/{x['trials']}) | {x['goal_completion_rate']:.2f} | " + ", ".join(f"{k} skills: {v:.2f}" for k, v in x["by_n_steps"].items()) + " |")
        L.append("")
        old = load("long_horizon_before_bin_fix/summary.json")
        if old:
            L += ["Before the expert's bin-slot fix (a second cube dropped onto the first one at the bin centre ended up above the rim), "
                  f"llm+expert scored {old['llm+expert']['successes']}/{old['llm+expert']['trials']} on the same 50 trials "
                  "(`results/long_horizon_before_bin_fix/`). The policy rows were unchanged by the fix.", ""]
    (R / "RESULTS.md").write_text("\n".join(L))


def main():
    for run in ("act_v1", "act_v2", "act_v3"):
        training_curves(run)
    success_bars()
    failure_bars(load(f"eval/{FINAL}/summary.json"))
    planner_bars(load("planner/planner_metrics.json"))
    for v in ("v1", "v2"):
        pm = load(f"planner/prompt_{v}/planner_metrics.json")
        if pm:
            planner_bars(pm, name=f"planner_exact_match_prompt_{v}.png")
    long_horizon_bars(load("long_horizon/summary.json"))
    results_md()
    print("plots:", sorted(p.name for p in P.glob("*.png")))


if __name__ == "__main__":
    main()
