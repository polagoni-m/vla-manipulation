"""Plots and markdown tables for the contact suite, from results/contact_suite/*.

Writes results/contact_suite/plots/*.png and results/contact_suite/tables.md. Every
number in the tables is read from the JSON/CSV files written by the other scripts.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results/contact_suite")
P = R / "plots"
SOLVER_COLOR = {"newton": "#257de0", "cg": "#f47230", "pgs": "#00b894"}  # categorical slots 1-3
SEQ = "Blues"
INK = "#3a3a3a"
GRID = "#e7e7e7"
TASK_LABEL = {"peg_in_hole": "peg-in-hole", "stack3": "3-block stack", "drawer": "drawer", "tower": "resting tower"}
tables: list[str] = []


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK, labelsize=8)


def save(fig, name):
    P.mkdir(parents=True, exist_ok=True)
    fig.savefig(P / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_jsonl(p):
    return [json.loads(line) for line in open(p)]


# --------------------------------------------------------------------------- sweep
def sweep():
    f = R / "sweep" / "episodes.jsonl"
    if not f.exists():
        return
    eps = load_jsonl(f)
    tower = load_jsonl(R / "sweep" / "tower.jsonl")
    cfg = json.load(open(R / "sweep" / "config.json"))
    dts, solvers, iters = cfg["dts"], cfg["solvers"], cfg["iterations"]
    cell = defaultdict(list)
    for e in eps:
        cell[(e["task"], e["timestep"], e["solver"], e["iterations"])].append(e)

    # success heatmaps (rows: solver x iterations, cols: dt), plus the tower verdict
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    ylabels = [f"{s} / {it}" for s in solvers for it in iters]
    for ax, task in zip(axes, ["peg_in_hole", "stack3", "drawer", "tower"]):
        M = np.zeros((len(ylabels), len(dts)))
        for i, (s, it) in enumerate([(s, it) for s in solvers for it in iters]):
            for j, dt in enumerate(dts):
                if task == "tower":
                    t = [r for r in tower if r["timestep"] == dt and r["solver"] == s and r["iterations"] == it][0]
                    M[i, j] = float(t["tower_ok"] and t["energy_gain_max_mJ"] < 1.0)
                else:
                    rs = cell[(task, dt, s, it)]
                    M[i, j] = np.mean([r["success"] for r in rs])
        ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                txt = ("ok" if v else "x") if task == "tower" else f"{v:.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(dts)), [f"{1e3 * d:g}" for d in dts])
        ax.set_xlabel("timestep (ms)", color=INK, fontsize=9)
        ax.set_title(TASK_LABEL[task] + (" (stable, no energy gain)" if task == "tower" else " success rate"),
                     fontsize=9, color=INK)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(range(len(ylabels)), ylabels)
    axes[0].set_ylabel("solver / max iterations", color=INK, fontsize=9)
    save(fig, "sweep_success.png")

    # penetration and cost vs dt at 20 iterations
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, task in zip(axes, ["peg_in_hole", "stack3", "drawer", "tower"]):
        for s in solvers:
            ys = []
            for dt in dts:
                if task == "tower":
                    t = [r for r in tower if r["timestep"] == dt and r["solver"] == s and r["iterations"] == 20][0]
                    ys.append(t["pen_max_mm"] if t["energy_gain_max_mJ"] < 1.0 else np.nan)
                else:
                    rs = [r for r in cell[(task, dt, s, 20)] if not r["unstable"]]
                    ys.append(max(r["pen_max_mm"] for r in rs) if rs else np.nan)
            ax.plot([1e3 * d for d in dts], ys, marker="o", ms=4, lw=2, color=SOLVER_COLOR[s], label=s)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{TASK_LABEL[task]}: max penetration", fontsize=9, color=INK)
        ax.set_xlabel("timestep (ms)", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("mm (20 iterations, stable runs)", fontsize=9, color=INK)
    axes[0].legend(fontsize=8, frameon=False)
    save(fig, "sweep_penetration.png")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for s in solvers:
        ys = []
        for dt in dts:
            rs = cell[("stack3", dt, s, 100)]
            ys.append(1e6 * sum(r["wall_s"] for r in rs) / sum(r["n_steps"] for r in rs))
        ax.plot([1e3 * d for d in dts], ys, marker="o", ms=4, lw=2, color=SOLVER_COLOR[s], label=s)
    ax.set_xscale("log")
    ax.set_xlabel("timestep (ms)", fontsize=9, color=INK)
    ax.set_ylabel("wall time per physics step (us)", fontsize=9, color=INK)
    ax.set_title("3-block stack, max 100 iterations (6 workers in parallel)", fontsize=9, color=INK)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    save(fig, "sweep_cost.png")

    rows = []
    for task in ["peg_in_hole", "stack3", "drawer"]:
        for dt in dts:
            for s in solvers:
                for it in iters:
                    rs = cell[(task, dt, s, it)]
                    st = [r for r in rs if not r["unstable"]]
                    rows.append([TASK_LABEL[task], f"{1e3 * dt:g}", s, it, f"{sum(r['success'] for r in rs)}/{len(rs)}",
                                 sum(r["unstable"] for r in rs),
                                 f"{max(r['pen_max_mm'] for r in st):.2f}" if st else "-",
                                 f"{np.mean([r['pen_mean_mm'] for r in st]):.3f}" if st else "-",
                                 f"{np.mean([r['solver_iter_mean'] for r in rs]):.2f}",
                                 f"{1e6 * sum(r['wall_s'] for r in rs) / sum(r['n_steps'] for r in rs):.1f}"])
    tables.append("## Sweep: scripted tasks (10 seeds per cell)\n\n" + md_table(
        ["task", "dt ms", "solver", "max iter", "success", "NaN episodes", "pen max mm (stable)",
         "pen mean mm (stable)", "mean solver iter", "us/step"], rows))
    trows = [[f"{1e3 * t['timestep']:g}", t["solver"], t["iterations"], "yes" if t["tower_ok"] else "no",
              f"{t['pen_max_mm']:.3g}", f"{t['pen_final_mean_mm']:.3f}", f"{t['energy_drift_mJ']:.3g}",
              f"{t['energy_gain_max_mJ']:.3g}", f"{t['jitter_rms_mm_s']:.3g}", f"{t['creep_top_mm']:.3g}"]
             for t in sorted(tower, key=lambda t: (t["timestep"], t["solver"], t["iterations"]))]
    tables.append("## Sweep: resting 3-block tower, 5 s, no robot motion\n\nEnergy = blocks' potential + kinetic; "
                  "drift = E(end) - E(0); gain = max E(t) - E(0) (positive = energy created).\n\n" + md_table(
                      ["dt ms", "solver", "max iter", "tower stands", "pen max mm", "pen at rest mm",
                       "energy drift mJ", "energy gain max mJ", "jitter rms mm/s", "top creep mm"], trows))


# ----------------------------------------------------------------------- baselines
def baselines():
    f = R / "baselines" / "summary.json"
    if not f.exists():
        return
    s = json.load(open(f))
    names = list(s["dr_configs"])
    rows = []
    for name in names:
        row = [name]
        for task in ["peg_in_hole", "stack3", "drawer"]:
            r = s["results"][f"{task}/{name}"]
            row.append(f"{r['success']}/{r['n']} ({r['wilson95'][0]:.2f}-{r['wilson95'][1]:.2f})"
                       + (f", {r['unstable']} NaN" if r["unstable"] else ""))
        rows.append(row)
    tables.append("## Scripted baselines (CPU, dt 2 ms, Newton)\n\n" + md_table(
        ["DR config", "peg-in-hole", "3-block stack", "drawer"], rows))


# ----------------------------------------------------------------------- instability
def instability():
    d = R / "instability"
    tfiles = [d / "tunnelling.json", d / "tunnelling_tc0.004.json"]
    tfiles = [f for f in tfiles if f.exists()]
    if tfiles:
        code = {"bounced": 0, "embedded": 1, "tunnelled": 2}
        fig, axes = plt.subplots(1, len(tfiles), figsize=(6.5 * len(tfiles), 3.4), squeeze=False)
        for ax, f in zip(axes[0], tfiles):
            t = json.load(open(f))
            dts = sorted({r["dt"] for r in t["rows"]})
            vs = sorted({r["speed"] for r in t["rows"]})
            M = np.zeros((len(vs), len(dts)))
            for r in t["rows"]:
                M[vs.index(r["speed"]), dts.index(r["dt"])] = code[r["outcome"]]
            ax.imshow(M, cmap=SEQ, vmin=0, vmax=2.6, aspect="auto", origin="lower")
            for r in t["rows"]:
                i, j = vs.index(r["speed"]), dts.index(r["dt"])
                ax.text(j, i, f"{r['outcome']}\n{r['pen_max_mm']:.3g} mm", ha="center", va="center",
                        fontsize=6.5, color="white" if M[i, j] >= 2 else INK)
            ax.set_xticks(range(len(dts)), [f"{1e3 * x:g}" for x in dts])
            ax.set_yticks(range(len(vs)), [f"{v:g}" for v in vs])
            ax.set_xlabel("timestep (ms)", fontsize=9, color=INK)
            ax.set_ylabel("cube speed (m/s)", fontsize=9, color=INK)
            ax.set_title(f"40 mm cube vs 4 mm wall, solref timeconst {t['timeconst']} s (cell: max penetration)",
                         fontsize=9, color=INK)
            tables.append(f"## Tunnelling: 40 mm cube shot at a 4 mm static wall, Newton, solref timeconst "
                          f"{t['timeconst']} s\n\n" + md_table(
                              ["dt ms", "speed m/s", "travel per step mm", "outcome", "max penetration mm"],
                              [[f"{1e3 * r['dt']:g}", r["speed"], f"{r['travel_per_step_mm']:.3g}", r["outcome"],
                                f"{r['pen_max_mm']:.3g}"] for r in sorted(t["rows"], key=lambda r: (r["dt"], r["speed"]))]))
        save(fig, "tunnelling.png")
    if (d / "peg.json").exists():
        rows = json.load(open(d / "peg.json"))["rows"]
        jam = [r for r in rows if r["case"] == "jam_map"]
        offs = sorted({r["offset_mm"][0] for r in jam})
        mus = sorted({r["friction"] for r in jam})
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        M = np.array([[np.mean([r["success"] for r in jam if r["offset_mm"][0] == o and r["friction"] == mu])
                       for o in offs] for mu in mus])
        axes[0].imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
        for i in range(len(mus)):
            for j in range(len(offs)):
                axes[0].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                             color="white" if M[i, j] > 0.6 else INK)
        axes[0].set_xticks(range(len(offs)), [f"{o:g}" for o in offs])
        axes[0].set_yticks(range(len(mus)), [f"{m:g}" for m in mus])
        axes[0].set_xlabel("lateral offset injected into the plan (mm)", fontsize=9, color=INK)
        axes[0].set_ylabel("peg/socket friction", fontsize=9, color=INK)
        axes[0].set_title("peg insertion success (5 seeds per cell)", fontsize=9, color=INK)
        cl = [r for r in rows if r["case"] == "clearance_dt"]
        cls = sorted({r["clearance"] for r in cl})
        cdt = sorted({r["timestep"] for r in cl})
        M2 = np.array([[np.mean([r["success"] for r in cl if r["clearance"] == c and r["timestep"] == t])
                        for t in cdt] for c in cls])
        axes[1].imshow(M2, cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
        for i in range(len(cls)):
            for j in range(len(cdt)):
                axes[1].text(j, i, f"{M2[i, j]:.1f}", ha="center", va="center", fontsize=8,
                             color="white" if M2[i, j] > 0.6 else INK)
        axes[1].set_xticks(range(len(cdt)), [f"{1e3 * t:g}" for t in cdt])
        axes[1].set_yticks(range(len(cls)), [f"{1e3 * c:g}" for c in cls])
        axes[1].set_xlabel("timestep (ms)", fontsize=9, color=INK)
        axes[1].set_ylabel("radial clearance (mm)", fontsize=9, color=INK)
        axes[1].set_title("peg insertion success vs clearance and timestep", fontsize=9, color=INK)
        save(fig, "peg_jamming.png")
        tables.append("## Peg jamming map (success / mean final depth mm), 5 seeds per cell\n\n" + md_table(
            ["friction \\ offset mm"] + [f"{o:g}" for o in offs],
            [[f"{mu:g}"] + [f"{sum(r['success'] for r in jam if r['offset_mm'][0] == o and r['friction'] == mu)}/5, "
                            f"{np.mean([r['peg_depth_mm'] for r in jam if r['offset_mm'][0] == o and r['friction'] == mu]):.1f}"
                            for o in offs] for mu in mus]))
        tables.append("## Peg success vs clearance and timestep, 5 seeds per cell\n\n" + md_table(
            ["clearance mm \\ dt ms"] + [f"{1e3 * t:g}" for t in cdt],
            [[f"{1e3 * c:g}"] + [f"{sum(r['success'] for r in cl if r['clearance'] == c and r['timestep'] == t)}/5"
                                 for t in cdt] for c in cls]))
        pr = [r for r in rows if r["case"] == "press"]
        tables.append("## Peg pressed 20 mm below the socket floor (error saturation 50 mm), 3 seeds\n\n" + md_table(
            ["dt ms", "max penetration mm", "lowest tip z mm (floor top = 20)", "through the 20 mm base?"],
            [[f"{1e3 * t:g}", f"{max(r['pen_max_mm'] for r in pr if r['timestep'] == t):.3g}",
              f"{min(r['min_tip_z_mm'] for r in pr if r['timestep'] == t):.2f}",
              any(r["through_floor"] for r in pr if r["timestep"] == t)]
             for t in sorted({r["timestep"] for r in pr})]))
    if (d / "drawer_stick_slip.json").exists():
        rows = json.load(open(d / "drawer_stick_slip.json"))["rows"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        prof = sorted([r for r in rows if "t" in r], key=lambda r: r["frictionloss"])
        cmap = plt.get_cmap(SEQ)
        for k, r in enumerate(prof):
            c = cmap(0.3 + 0.7 * k / max(len(prof) - 1, 1))
            axes[0].plot(r["t"], 1e3 * np.asarray(r["rate"]), lw=1.5, color=c, label=f"{r['frictionloss']:g} N")
        axes[0].set_xlim(2.0, 6.0)
        axes[0].set_xlabel("time (s)", fontsize=9, color=INK)
        axes[0].set_ylabel("drawer opening rate (mm/s)", fontsize=9, color=INK)
        axes[0].set_title("pull phase, dt 2 ms Newton (legend: slide frictionloss)", fontsize=9, color=INK)
        axes[0].legend(fontsize=7, frameon=False, ncol=2)
        style(axes[0])
        fls = sorted({r["frictionloss"] for r in rows})
        for s_, ls in (("newton", "-"), ("pgs", "--")):
            for dt in sorted({r["timestep"] for r in rows}):
                ys = [np.mean([r["slip_mm"] for r in rows if r["frictionloss"] == f and r["timestep"] == dt
                               and r["solver"] == s_]) for f in fls]
                axes[1].plot(fls, ys, ls, marker="o", ms=4, lw=2, color=SOLVER_COLOR[s_],
                             alpha=0.35 + 0.65 * (dt == 0.002), label=f"{s_} {1e3 * dt:g} ms")
        axes[1].set_xlabel("slide frictionloss (N)", fontsize=9, color=INK)
        axes[1].set_ylabel("handle slip in the grasp (mm, mean of 5)", fontsize=9, color=INK)
        axes[1].set_title("grasp slip during the pull (all runs still open > 12 cm)", fontsize=9, color=INK)
        axes[1].legend(fontsize=7, frameon=False)
        style(axes[1])
        save(fig, "drawer_stick_slip.png")
        keys = sorted({(r["frictionloss"], r["timestep"], r["solver"]) for r in rows})
        tables.append("## Drawer: dry friction sweep, 5 seeds per cell\n\nstick fraction = share of pull-phase "
                      "control ticks with |opening rate| < 2 mm/s; slip = max change of the fingertip-handle x "
                      "offset during the pull.\n\n" + md_table(
                          ["frictionloss N", "dt ms", "solver", "success", "opening m (mean)", "stick fraction",
                           "rate std mm/s", "slip mm (max)"],
                          [[f"{k[0]:g}", f"{1e3 * k[1]:g}", k[2],
                            f"{sum(r['success'] for r in rs)}/{len(rs)}",
                            f"{np.mean([r['drawer_opening_m'] for r in rs]):.3f}",
                            f"{np.mean([r['stick_frac'] for r in rs]):.2f}",
                            f"{np.mean([r['rate_std_mm_s'] for r in rs]):.1f}",
                            f"{max(r['slip_mm'] for r in rs):.1f}"]
                           for k in keys for rs in [[r for r in rows if (r['frictionloss'], r['timestep'], r['solver']) == k]]]))
    if (d / "slope_creep.json").exists():
        s = json.load(open(d / "slope_creep.json"))
        tables.append(f"## Creep: block on a {s['angle_deg']} deg ramp, mu {s['mu']} (inside the friction cone), 5 s\n\n"
                      + md_table(["dt ms", "solver", "iter", "cone", "impratio", "slide mm", "creep mm/s"],
                                 [[f"{1e3 * r['dt']:g}", r["solver"], r["iterations"], r["cone"], r["impratio"],
                                   f"{r['slide_mm']:.3g}", f"{r['creep_mm_per_s']:.3g}"] for r in s["rows"]]))


# --------------------------------------------------------------------------- solref
def solref():
    f = R / "solref" / "tower.json"
    if not f.exists():
        return
    rows = json.load(open(f))["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    tcs = sorted({r["timeconst"] for r in rows})
    for k, (rs_flag, ax) in enumerate(((True, axes[0]), (False, axes[1]))):
        cmap = plt.get_cmap(SEQ)
        for i, dt in enumerate(sorted({r["timestep"] for r in rows})):
            ys = []
            for tc in tcs:
                r = [x for x in rows if x["timeconst"] == tc and x["timestep"] == dt and x["refsafe"] == rs_flag][0]
                ys.append(r["pen_final_mean_mm"] if r["energy_gain_max_mJ"] < 1.0 and not r["unstable"] else np.nan)
            ax.plot(tcs, ys, marker="o", ms=4, lw=2, color=cmap(0.35 + 0.65 * i / 4), label=f"dt {1e3 * dt:g} ms")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("block solref timeconst (s)", fontsize=9, color=INK)
        ax.set_ylabel("penetration at rest (mm)", fontsize=9, color=INK)
        ax.set_title(f"resting tower, refsafe {'on' if rs_flag else 'off'} (gaps = blew up)", fontsize=9, color=INK)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, "solref_sensitivity.png")
    tables.append("## Soft-contact sensitivity: resting tower, block solref timeconst vs dt\n\n" + md_table(
        ["timeconst s", "dt ms", "refsafe", "timeconst/dt", "pen at rest mm", "pen max mm", "energy gain mJ",
         "jitter mm/s", "tower stands"],
        [[r["timeconst"], f"{1e3 * r['timestep']:g}", "on" if r["refsafe"] else "off",
          f"{r['timeconst'] / r['timestep']:.3g}", f"{r['pen_final_mean_mm']:.3g}", f"{r['pen_max_mm']:.3g}",
          f"{r['energy_gain_max_mJ']:.3g}", f"{r['jitter_rms_mm_s']:.3g}", r["tower_ok"]]
         for r in sorted(rows, key=lambda r: (r["refsafe"], r["timeconst"], r["timestep"]))]))
    f2 = R / "solref" / "stack.json"
    if f2.exists():
        st = json.load(open(f2))["rows"]
        keys = sorted({(r["timeconst"], r["timestep"]) for r in st})
        tables.append("## Stacking success vs block solref timeconst (5 seeds)\n\n" + md_table(
            ["timeconst s", "dt ms", "success", "pen max mm"],
            [[k[0], f"{1e3 * k[1]:g}", f"{sum(r['success'] for r in rs)}/{len(rs)}",
              f"{max(r['pen_max_mm'] for r in rs):.3g}"]
             for k in keys for rs in [[r for r in st if (r["timeconst"], r["timestep"]) == k]]]))


# ------------------------------------------------------------------------------ mjx
def mjx():
    d = R / "mjx_agreement"
    files = sorted(f for f in d.glob("*.json") if f.name != "root_cause.json") if d.exists() else []
    if files:
        reps = [json.load(open(f)) for f in files]
        order = ["gpu_f32_implicitfast", "gpu_f32_euler", "cpu_f32_implicitfast", "cpu_f64_implicitfast",
                 "cpu_f64_euler"]
        reps.sort(key=lambda r: order.index(r["config"]) if r["config"] in order else 99)
        colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
        for ax, task in zip(axes, ["peg_in_hole", "stack3", "drawer"]):
            for rep, c in zip(reps, colors):
                t = rep["tasks"][task]
                y = 1e3 * np.maximum(np.asarray(t["task_div_m_max"]), 1e-12)
                ax.plot(t["t"], y, lw=1.6, color=c, label=rep["config"].replace("_", " "))
            ax.set_yscale("log")
            ax.set_xlabel("time (s)", fontsize=9, color=INK)
            ax.set_title(f"{TASK_LABEL[task]}: max |MJX - CPU| task state (8 envs)", fontsize=9, color=INK)
            style(ax)
        axes[0].set_ylabel("mm", fontsize=9, color=INK)
        axes[0].legend(fontsize=7, frameon=False)
        save(fig, "mjx_divergence.png")
        rows = []
        for rep in reps:
            for task in ["peg_in_hole", "stack3", "drawer"]:
                t = rep["tasks"][task]
                arm = np.asarray(t["arm_div_rad_max"])
                k1 = min(len(arm) - 1, int(round(1.0 / t["tick_dt"])) - 1)
                rows.append([rep["config"], TASK_LABEL[task], f"{arm[0]:.2e}", f"{arm[k1]:.2e}", f"{arm.max():.2e}",
                             f"{1e3 * np.median(t['task_div_final_m']):.4f}", f"{1e3 * max(t['task_div_final_m']):.4f}",
                             f"{sum(t['cpu_success'])}/{len(t['cpu_success'])}",
                             f"{sum(t['mjx_success'])}/{len(t['mjx_success'])}",
                             sum(a == b for a, b in zip(t["cpu_success"], t["mjx_success"]))])
        tables.append("## MJX vs CPU MuJoCo, same seeds and initial state (8 envs per task)\n\n" + md_table(
            ["MJX config", "task", "arm max abs dq rad, tick 1", "at 1 s", "max over episode",
             "final task-state diff mm (median)", "(max)", "CPU success", "MJX success", "episodes agreeing"], rows))
    rc = d / "root_cause.json"
    if rc.exists():
        r = json.load(open(rc))
        ticks = list(next(iter(r["configs"].values()))["arm_div_rad_at_tick"])
        rows = [[k, c["integrator"], c["actuator_forcelimited"]] + [f"{c['arm_div_rad_at_tick'][t]:.2e}" for t in ticks]
                for k, c in r["configs"].items()]
        tables.append(f"## Root cause of the MJX vs CPU divergence ({r['task']}, seed {r['seed']}, {r['precision']}, "
                      f"{r['device']})\n\n" + md_table(
                          ["config", "integrator", "actuator force limits"] + [f"arm max abs dq rad, tick {t}" for t in ticks],
                          rows))
    f = R / "mjx_throughput" / "throughput_jax.json"
    if f.exists():
        rep = json.load(open(f))
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        rows = []
        for (task, rs), c in zip(rep["mjx"].items(), ["#257de0", "#f47230", "#00b894"]):
            ok = [r for r in rs if "steps_per_s" in r]
            ax.plot([r["n"] for r in ok], [r["steps_per_s"] for r in ok], marker="o", ms=4, lw=2, color=c,
                    label=f"{TASK_LABEL[task]} MJX")
            cpu = rep["cpu"][task]
            ax.axhline(cpu["pool_steps_per_s"], color=c, lw=1, ls="--")
            for r in rs:
                rows.append([TASK_LABEL[task], r["n"], f"{r['steps_per_s']:.3g}" if "steps_per_s" in r else r["error"],
                             f"{r['wall_s']:.2f}" if "wall_s" in r else "-", f"{r['first_run_s']:.1f}" if "first_run_s" in r else "-",
                             f"{r['peak_bytes_in_use'] / 2**20:.0f}" if r.get("peak_bytes_in_use") else "-",
                             f"{r['success']}/{r['n']}" if "success" in r else "-"])
            rows.append([TASK_LABEL[task], "CPU 1 proc", f"{cpu['single_steps_per_s']:.3g}", "-", "-", "-", "-"])
            rows.append([TASK_LABEL[task], f"CPU {cpu['pool_workers']} procs", f"{cpu['pool_steps_per_s']:.3g}",
                         "-", "-", "-", "-"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("batch size N (environments)", fontsize=9, color=INK)
        ax.set_ylabel("physics steps / s (controller included)", fontsize=9, color=INK)
        ax.set_title("MJX on a shared RTX 4050 Laptop GPU; dashed = CPU MuJoCo, 6 processes", fontsize=9,
                     color=INK)
        ax.legend(fontsize=7, frameon=False)
        style(ax)
        save(fig, "mjx_throughput.png")
        tables.append(f"## Throughput ({rep['device']}, impl {rep['impl']})\n\n" + md_table(
            ["task", "N", "steps/s", "episode wall s", "compile + first run s", "peak GPU MiB", "success"], rows))


# ---------------------------------------------------------------------- determinism
def determinism():
    d = R / "determinism"
    if not d.exists():
        return
    out = []
    if (d / "cpu.json").exists():
        c = json.load(open(d / "cpu.json"))
        rows = [[x["task"], x["dr"], x["seed"], x["hash_run1"], x["hash_run2"], x["hash_subprocess"], x["identical"]]
                for x in c["cases"] if "identical" in x]
        out.append("### CPU MuJoCo: same seed, twice in-process and once in a new process\n\n" + md_table(
            ["task", "DR", "seed", "hash run 1", "hash run 2", "hash new process", "bit-identical"], rows))
    for f in sorted(d.glob("mjx_*.json")):
        m = json.load(open(f))
        rows = []
        for task, t in m["tasks"].items():
            rows.append([TASK_LABEL[task], t["repeat_same_batch_identical"], f"{t['repeat_max_abs_diff']:.3g}",
                         t["n1_identical_to_n8_first"], f"{t['n1_max_abs_diff']:.3g}",
                         t["n8_last_identical_to_n8_first"], f"{t['n8_last_max_abs_diff']:.3g}",
                         t["n64_first_identical_to_n8_first"], f"{t['n64_first_max_abs_diff']:.3g}"])
        out.append(f"### MJX {m['name']} ({m['device']}, XLA_FLAGS='{m['xla_flags']}')\n\n" + md_table(
            ["task", "same batch twice: identical", "max diff", "N=1 vs N=8: identical", "max diff",
             "N=8 other position", "max diff", "N=64", "max diff"], rows))
    tables.append("## Determinism (qpos trajectories compared bit for bit)\n\n" + "\n\n".join(out))


def replay():
    f = R / "replay" / "replay.json"
    if not f.exists():
        return
    rep = json.load(open(f))
    rows = []
    for r in rep["rows"]:
        fixes = [k for k, v in {**r["reset_one_factor"], **r["option_fixes"]}.items() if v["success"]]
        rows.append([TASK_LABEL[r["task"]], r["seed"], "NaN" if r["replay"]["unstable"] else "task failed",
                     r["replay_identical"], ", ".join(fixes) or "none"])
    tables.append("## Failed full-DR episodes, replayed from the logged draw\n\n" + md_table(
        ["task", "seed", "failure", "replay bit-identical", "succeeds when this is changed"], rows))


def ablation():
    f = R / "controller_ablation" / "peg_integral_clamp.json"
    if not f.exists():
        return
    rows = json.load(open(f))["rows"]
    tables.append("## Peg-in-hole: integral clamp vs servo-gain mismatch\n\n" + md_table(
        ["integral clamp mm", "DR config", "success"],
        [[f"{1e3 * r['int_max_m']:g}", r["config"], f"{r['success']}/{r['n']}"] for r in rows]))


def main():
    for fn in (baselines, ablation, sweep, instability, solref, mjx, determinism, replay):
        fn()
    (R / "tables.md").write_text("# Contact suite: generated tables\n\nGenerated by "
                                 "`scripts/contact_suite/make_report.py` from the files in this directory.\n\n"
                                 + "\n\n".join(tables) + "\n")
    print("wrote", R / "tables.md", "and", sorted(p.name for p in P.glob("*.png")))


if __name__ == "__main__":
    main()
