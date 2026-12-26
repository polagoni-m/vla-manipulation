"""Fill the numbers of docs/gpu_scale.md and of the README section from results/gpu_scale.

The text lives in ``docs/templates/*.md.in``; ``{{ expression }}`` is evaluated on the result
files with the helpers below. tests/test_scale_docs.py renders again and compares, so the
documents cannot drift from the results.

    python scripts/gpu_scale/render_docs.py          # write
    python scripts/gpu_scale/render_docs.py --check  # compare only
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spot_rules as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "gpu_scale"
BEGIN, END = "<!-- gpu-scale:begin -->", "<!-- gpu-scale:end -->"
TASKS = ("peg_in_hole", "stack3", "drawer")
NAME = {"peg_in_hole": "peg-in-hole", "stack3": "3-block stack", "drawer": "drawer"}
BACKEND = {"cpu": "C MuJoCo pool", "warp": "MuJoCo Warp", "mjx": "MJX (JAX)"}


class Results(dict):
    """R["scaling"] loads results/gpu_scale/scaling.json on first use."""

    def __missing__(self, k):
        self[k] = json.loads((RESULTS / f"{k}.json").read_text())
        return self[k]


R = Results()


# ------------------------------------------------------------------ formats
def big(v):
    return f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v / 1e3:.1f}k" if v >= 1e3 else f"{v:.0f}"


def num(v, d=0):
    return f"{v:,.{d}f}"


def pct(r, d=1):
    return f"{100 * r['k'] / r['n']:.{d}f} %"


def ci(r, d=1):
    return f"{100 * r['lo']:.{d}f}–{100 * r['hi']:.{d}f} %"


def frac(r):
    return f"{r['k']:,}/{r['n']:,}"


def sig(v, d=2):
    return f"{v:.{d}g}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ------------------------------------------------------------------ scaling
def points(task, backend, ok=True):
    """Points by number of environments (the file holds them in the shuffled order of the runs)."""
    return sorted((p for p in R["scaling"]["points"] if p["task"] == task and p["backend"] == backend and ("error" not in p) == ok),
                  key=lambda p: p["n"])


def at(task, backend, n):
    return next(p for p in points(task, backend) if p["n"] == n)


def rate(p, kind="env"):
    return p[kind]["steps_per_s"]["median"]


def best(task, backend, kind="env"):
    return max((p for p in points(task, backend) if kind in p), key=lambda p: rate(p, kind))


def spot():
    """Results of spot_check.py, or None before it has been run."""
    return R["spot_check"] if "spot_check" in R or (RESULTS / "spot_check.json").exists() else None


def published_cpu(task, kind="env"):
    """Fastest CPU point of the tuning run and of the scaling run."""
    q = [p for p in R["cpu_tuning"]["points"] if p["task"] == task and "error" not in p] + points(task, "cpu")
    return max((p for p in q if kind in p), key=lambda p: rate(p, kind))


def cpu_best(task, kind="env"):
    """The CPU reference: ``published_cpu``, or the larger batch of spot_check.py if that won there
    and is the higher of the two (rules in spot_rules.py)."""
    old = published_cpu(task, kind)
    if kind == "env" and spot() and task in S.PAIRS:
        state, _, large = S.verdict(spot(), task)
        if state == S.WINS and large > rate(old):
            return {"task": task, "backend": "cpu", "workers": S.WORKERS, "per_worker": S.LARGE, "n": S.WORKERS * S.LARGE,
                    "env": {"steps_per_s": {"median": large}}}
    return old


def speedup(task, backend="warp", kind="env"):
    return rate(best(task, backend, kind), kind) / rate(cpu_best(task, kind), kind)


def crossover(task, backend="warp", kind="env"):
    """Smallest measured N at which the backend beats the CPU pool's best rate (at any N)."""
    ref = rate(cpu_best(task, kind), kind)
    return next((p["n"] for p in points(task, backend) if rate(p, kind) > ref), None)


def last_loss(task, backend="warp"):
    """Largest measured N, before the crossover, at which the backend is below the CPU pool's best rate."""
    return max(p["n"] for p in points(task, backend) if p["n"] < crossover(task, backend))


def largest(task, backend="warp"):
    return points(task, backend)[-1]


def flat_from(task, backend="warp", frac=0.9):
    top = rate(best(task, backend))
    return next(p["n"] for p in points(task, backend) if rate(p) >= frac * top)


def scaling_table(backend, sizes):
    rows = []
    for t in TASKS:
        for n in sizes:
            q = [p for p in points(t, backend) if p["n"] == n]
            if q:
                p = q[0]
                s = p["env"]["steps_per_s"]
                rows.append([NAME[t], num(n), big(s["median"]), f"{big(s['min'])}–{big(s['max'])}", big(rate(p, "physics")) if "physics" in p else "–",
                             big(p["env"]["control_steps_per_s"]), num(p["env"]["real_time_factor"]) + "x",
                             num(p["memory_mb"]) if "memory_mb" in p else "–", num(p["compile_s"], 1)])
    return table(["task", "envs", "physics steps/s", "range of repeats", "physics alone", "control steps/s", "real time", "MiB", "start + compile, s"], rows)


def tasks_range(f, fmt):
    v = [f(t) for t in TASKS]
    return f"{fmt(min(v))}–{fmt(max(v))}"


def step(task, name, group="steps"):
    return next(r for r in R["improvements"]["tasks"][task][group] if r["name"] == name)


def improvement_table():
    rows = []
    for t in TASKS:
        for r in R["improvements"]["tasks"][t]["steps"]:
            rows.append([NAME[t], r["name"], big(r["steps_per_s"]["median"]), pct(r["success"]), r["vs_shipped"]["flips"], r["overflow"]])
    return table(["task", "configuration (cumulative)", "physics steps/s", "success", "episodes that differ from shipped", "overflowed"], rows)


def option_table():
    rows = []
    for t in TASKS:
        s = R["improvements"]["tasks"][t]["shipped"]
        rows.append([NAME[t], "**shipped**", num(s["sim_seconds_per_s"]["median"]), "", pct(s["success"]), "", s["overflow"], ""])
        for r in R["improvements"]["tasks"][t]["options"]:
            d = r["sim_seconds_per_s"]["median"] / s["sim_seconds_per_s"]["median"]
            c = r.get("cpu_same_setting")
            rows.append([NAME[t], r["name"], num(r["sim_seconds_per_s"]["median"]), f"{d:.2f}x", pct(r["success"]), r["vs_shipped"]["flips"], r["overflow"],
                         pct(c["success"]) if c else "–"])
    return table(["task", "change", "simulated s per s", "speed", "success", "differs from shipped", "overflowed", "C MuJoCo, same setting"], rows)


def correctness_table():
    rows = []
    for t in TASKS:
        for g in ("nominal", "full", "wide"):
            e = R["correctness"]["episodes"][t][g]
            rows.append([NAME[t], g, frac(e["cpu"]["success"])] + [f"{frac(e[b]['success'])} ({e[b]['vs_cpu']['disagree']})" for b in ("warp", "warp_gjk", "mjx")]
                        + [f"{frac(e['cpu_perturbed']['success'])} ({e['cpu_perturbed']['vs_cpu']['disagree']})"])
    return table(["task", "ranges", "C MuJoCo", "MuJoCo Warp", "Warp, GJK boxes", "MJX", "C, moved 1e-7 m"], rows)


def horizon_table():
    rows = []
    for t in TASKS:
        for b, name in (("cpu", "C MuJoCo restarted"), ("warp", "MuJoCo Warp"), ("warp_gjk", "Warp, GJK boxes"), ("mjx", "MJX")):
            h = R["correctness"]["short_horizon"][t]["backends"][b]
            c = h["same_state_contacts"]
            d = c["deepest_penetration_difference_mm"]
            rows.append([NAME[t], name] + [f"{sig(h['arm_error_rad'][k]['median'])} / {sig(h['arm_error_rad'][k]['max'])}" for k in ("1", "25")]
                        + [f"{sig(h['object_error_mm']['25']['median'])} / {sig(h['object_error_mm']['25']['max'])}" if t != "peg_in_hole" else "–",
                           f"{100 * h['object_acceleration_error']['share_above_1']:.2f} %" if h["object_acceleration_error"] else "–",
                           f"{c['states_with_equal_count']}/{c['states_in_contact']}", sig(d["max"]) if d else "–"])
    return table(["task", "backend", "arm error after 1 tick, rad (median / max)", "after 25 ticks", "object error after 25 ticks, mm",
                  "object acceleration error above 1, share of states", "states with equal contact count", "largest penetration difference, mm"], rows)


def start_up(task, backend):
    """Start and compilation in a fresh process with a filled kernel cache, from the scaling run."""
    n = R["robustness_runs"]["tasks"][task][backend]["envs"]
    return at(task, backend, n)["compile_s"]


def robust_seconds(task, backend, start=False):
    return R["robustness_runs"]["tasks"][task][backend]["episodes_s"] + (start_up(task, backend) if start else 0.0)


def robust_speedup(task, start=False):
    return robust_seconds(task, "cpu", start) / robust_seconds(task, "warp", start)


def points_ci(g):
    return f"{100 * g['difference']:+.2f} ({100 * g['paired_ci'][0]:+.2f} to {100 * g['paired_ci'][1]:+.2f})"


def robust_table():
    rows = []
    for t in TASKS:
        r = R["robustness"]["tasks"][t]
        g = r["agreement"]
        rows.append([NAME[t], num(r["episodes"]), f"{pct(r['gpu'], 2)} ({ci(r['gpu'], 2)})", pct(r["cpu"], 2),
                     f"{g['flips']} ({g['only_gpu_succeeds']} / {g['only_cpu_succeeds']})", points_ci(g),
                     num(robust_seconds(t, "warp"), 1), num(robust_seconds(t, "cpu"), 1), f"{robust_speedup(t):.1f}x", f"{robust_speedup(t, True):.1f}x"])
    return table(["task", "episodes", "success, MuJoCo Warp (95 % interval)", "success, C MuJoCo", "episodes that differ (Warp / C succeeds)",
                  "Warp minus C, points (95 % interval)", "GPU, s", "CPU pool, s", "speed-up", "with start-up"], rows)


def curve(task, k, i):
    return f"{100 * R['robustness']['tasks'][task]['curves'][k]['gpu'][i]['rate']:.0f} %"


def step_us(task, n):
    """Wall time of one physics step of the whole batch, in microseconds."""
    return 1e6 * n / rate(at(task, "warp", n))


def gpu(task, n, k):
    return at(task, "warp", n)["during"][k]["mean"]


def gain(task, name, before):
    """Speed after a cumulative step, relative to the step before it."""
    return 100 * (step(task, name)["steps_per_s"]["median"] / step(task, before)["steps_per_s"]["median"] - 1)


def total_gain(task):
    q = R["improvements"]["tasks"][task]["steps"]
    return q[-1]["steps_per_s"]["median"] / q[0]["steps_per_s"]["median"]


def option_speed(task, name):
    s = R["improvements"]["tasks"][task]["shipped"]
    return step(task, name, "options")["sim_seconds_per_s"]["median"] / s["sim_seconds_per_s"]["median"]


def correctness_count(what):
    rows = [e[b] for t in R["correctness"]["episodes"].values() for e in t.values() for b in ("warp", "warp_gjk", "mjx")]
    return sum(r["success"]["n"] if what == "episodes" else r[what] for r in rows)


def energy_table():
    rows = []
    for b, name in (("cpu", "C MuJoCo"), ("warp", "MuJoCo Warp"), ("warp_gjk", "Warp, GJK boxes"), ("mjx", "MJX")):
        e = R["correctness"]["energy"][b]
        t, d = e["tower"], e["drop"]
        rows.append([name, f"{t['start_mJ']:.3f} → {t['end_mJ']:.3f}", sig(t["largest_rise_mJ"]), f"{t['top_shift_mm']:.4f}", sig(t["final_speed"]),
                     f"{d['start_mJ']:.2f} → {d['end_mJ']:.2f}", sig(d["largest_rise_mJ"])])
    return table(["backend", "tower energy, mJ", "largest rise, mJ", "top block shift, mm", "final speed (m/s, rad/s)", "drop energy, mJ", "largest rise, mJ"], rows)


def mode(task, m):
    return R["legacy_check"]["full_randomization"][task]["mass_modes"][m]


def legacy_table():
    rows = []
    label = {"mass_only": "`mass_only` (published)", "inertia": "inertia scaled, constants nominal", "constants": "constants updated, inertia nominal",
             "consistent": "`consistent`"}
    for t in TASKS:
        for m in label:
            r = mode(t, m)
            q = r["paired_with_mass_only"]
            rows.append([NAME[t], label[m], frac(r["first_50_seeds"]), f"{frac(r)} = {pct(r)} ({ci(r)})", r["unstable"],
                         "–" if m == "mass_only" else f"{q['fixed']} / {q['broken']}"])
    return table(["task", "mass mode", "first 50 seeds", "all seeds (95 % interval)", "unstable", "episodes gained / lost against published"], rows)


def cause_table():
    g = R["legacy_check"]["stack_instability_grid"]
    rows = [["yes" if c in r["updated"] else "" for c in g["constants"]] + [frac(r), r["unstable"]] for r in g["rows"]]
    return table([f"`{c}`" for c in g["constants"]] + ["success", "unstable"], rows)


def acc(task, backend):
    return R["correctness"]["short_horizon"][task]["backends"][backend]["object_acceleration_error"]


def contacts(task, backend):
    c = R["correctness"]["short_horizon"][task]["backends"][backend]["same_state_contacts"]
    return f"{c['states_with_equal_count']} of {c['states_in_contact']}"


def grid_range(constant, updated):
    v = R["legacy_check"]["stack_instability_grid"]["unstable_with_it_updated" if updated else "unstable_with_it_stale"][constant]
    return f"{min(v)}" if min(v) == max(v) else f"{min(v)} to {max(v)}"


def published_table():
    q = R["legacy_check"]["published_mass_rows"]
    name = {"full": "full", "mass_lo": "object mass x0.7 only", "mass_hi": "object mass x1.5 only"}
    cell = lambda v, n: f"{v['success']}/{n} ({v['unstable']} NaN)"  # noqa: E731
    rows = [[NAME[r["task"]], name[r["config"]], cell(r["published"], r["n"])]
            + [cell(r[m], r["n"]) for m in ("mass_only", "constants", "consistent")] for r in q["rows"]]
    return table(["task", "ranges", "published", "run again as published", "constants recomputed", "constants and inertia"], rows)


def headline_table():
    rows = []
    for t in TASKS:
        c, w, m = cpu_best(t), best(t, "warp"), best(t, "mjx")
        rows.append([NAME[t], f"{big(rate(c))} ({c['workers']} workers, {num(c['n'])} envs)", f"{big(rate(w))} ({num(w['n'])} envs)",
                     f"{big(rate(m))} ({num(m['n'])} envs)", f"**{speedup(t):.1f}x**", f"{speedup(t, 'mjx'):.2f}x", num(crossover(t))])
    return table(["task", "CPU pool, best", "MuJoCo Warp, best", "MJX, best", "Warp / CPU", "MJX / CPU", "Warp passes the CPU pool's best at"], rows)


def larger_batch_used():
    return [t for t in S.PAIRS if cpu_best(t).get("per_worker") == S.LARGE]


def cpu_source():
    """Where the CPU column of the headline table comes from."""
    w, e = ([p[k] for p in R["cpu_tuning"]["points"]] for k in ("workers", "per_worker"))
    text = (f'"CPU pool" is the fastest configuration found. The tuning run covers {", ".join(map(str, sorted(set(w))))} workers and '
            f"{min(e)} to {max(e)} environments per worker (`cpu_tuning.json`), and the scaling run is considered as well.")
    if used := larger_batch_used():
        text += (f" For the {' and the '.join(NAME[t] for t in used)} the reference is the pool with {S.LARGE} environments per worker from the second look "
                 "below, which is faster than any pool of those two runs and is not in the figure.")
    return text


def spot_rows():
    """[(point, first median or None, [median per attempt])] in table order."""
    out = []
    for task, backend, n in sorted((tuple(p) for p in spot()["planned"]), key=lambda p: (TASKS.index(p[0]), p[1], p[2])):
        q = R["scaling"]["points"] + (R["cpu_tuning"]["points"] if backend == "cpu" else [])
        q = [rate(p) for p in q if (p["task"], p["backend"], p["n"]) == (task, backend, n) and "error" not in p and (backend != "cpu" or p["workers"] == S.WORKERS)]
        out.append(((task, backend, n), max(q) if q else None, S.attempts(spot(), task, backend, n)))
    return out


def change(new, old):
    return f"{100 * (new / old - 1):+.1f} %"


def spot_note():
    """For the headline, when a repeated best point differs by more than 5 %; else nothing."""
    rows = [(p, first, m) for p, first, meds in (spot_rows() if spot() else []) if first for m in meds if m]
    far = [r for r in rows if abs(r[2] / r[1] - 1) > 0.05]
    slow = [r for r in far if r[0][1] == "cpu" and r[2] < r[1]]
    text = []
    if slow:
        text.append("A later repeat gave lower rates for the CPU pool: " + ", ".join(f"{NAME[t]} {big(m)} instead of {big(first)} ({change(m, first)})" for (t, b, n), first, m in slow)
                    + ". The higher first values are kept as the reference, which favours the CPU. The cause of the difference was not established.")
        warp = [abs(m / first - 1) for (t, b, n), first, m in rows if b == "warp"]
        if warp and max(warp) <= 0.05:
            text.append(f"The MuJoCo Warp rates repeated within {100 * max(warp):.1f} %.")
    if other := [r for r in far if r not in slow]:
        text.append("A later repeat differs by more than 5 % for: "
                    + "; ".join(f"{NAME[t]}, {BACKEND[b]}, {num(n)} environments, {big(m)} instead of {big(first)} ({change(m, first)})" for (t, b, n), first, m in other)
                    + ". The first values are kept.")
    return " ".join(text)


def note_line(before="", after=""):
    return f"{before}{spot_note()}{after}" if spot_note() else ""


def spot_section():
    """Empty until spot_check.py has been run; spot_rules.py decides what the numbers may change."""
    if not spot():
        return ""
    rows, lost = [], []
    for (t, b, n), first, meds in spot_rows():
        cells = [(big(m) + (f" ({change(m, first)})" if first else "")) if m else S.MISSING for m in meds]
        if meds[-1] is None:
            lost.append(f"{NAME[t]}, {BACKEND[b]}, {num(n)} environments")
        rows.append([NAME[t], BACKEND[b], num(n), big(first) if first else "–", cells[0], cells[1] if len(cells) > 1 else "–"])
    text = ["### Second look at the headline points",
            "Measured later by `spot_check.py`, by rules written before the run (`spot_rules.py`): repeated values never replace the first "
            "ones, and a larger CPU batch counts if it beats the smaller one in the same session.",
            table(["task", "backend", "envs", "first", "repeated", "repeated again after a disturbance"], rows)]
    if (RESULTS / "spot_check_conditions.json").exists():
        text.insert(2, "Conditions: " + R["spot_check_conditions"]["text"])
    for t in S.PAIRS:
        state, small, large = S.verdict(spot(), t)
        name = NAME[t][0].upper() + NAME[t][1:]
        scatter = ""
        if state != S.MISSING:
            last = len(S.attempts(spot(), t, "cpu", S.WORKERS * S.SMALL)) - 1
            x, y = (S.values(spot(), t, "cpu", S.WORKERS * k, last) for k in (S.SMALL, S.LARGE))
            if max(min(x), min(y)) <= min(max(x), max(y)):
                scatter = f" The repeats overlap ({big(min(y))} to {big(max(y))} against {big(min(x))} to {big(max(x))}), so the two batches are not clearly different."
        if state == S.MISSING:
            text.append(f"**{name}, {S.LARGE} environments per worker: not measured.** The published CPU reference is kept, and it is open whether the larger batch is faster.")
        elif state == S.HOLDS:
            text.append(f"**{name}:** {S.LARGE} environments per worker reach {big(large)}, {S.SMALL} in the same session {big(small)}. The larger batch does not win, and the reference stays.{scatter}")
        elif t in larger_batch_used():
            text.append(f"**{name}:** {S.LARGE} environments per worker reach {big(large)}, {S.SMALL} in the same session {big(small)}. The larger batch wins and is the CPU reference "
                        f"in the tables above, in place of {big(rate(published_cpu(t)))}.{scatter}")
        else:
            text.append(f"**{name}:** {S.LARGE} environments per worker reach {big(large)}, {S.SMALL} in the same session {big(small)}. The larger batch wins there, but stays below the "
                        f"published {big(rate(published_cpu(t)))}, so the higher published value remains the reference.{scatter}")
    if lost:
        text.append("Not measured: " + "; ".join(lost) + ".")
    if spot_note() or not lost:
        text.append(spot_note() or "All repeated medians are within 5 % of the first ones.")
    return "\n\n".join(text) + "\n"


def tuning_table():
    q = [p for p in R["cpu_tuning"]["points"] if p["per_worker"] == 64]
    w = sorted({p["workers"] for p in q})
    rows = [[NAME[t]] + [big(rate(next(p for p in q if p["task"] == t and p["workers"] == k))) for k in w] for t in TASKS]
    return table(["physics steps/s, 64 envs per worker"] + [f"{k} worker{'s' * (k > 1)}" for k in w], rows)


def memory_table():
    rows = []
    for t in TASKS:
        for b in ("warp", "mjx"):
            m = R["max_envs"]["tasks"][t][b]
            buf = f"{m['buffers']['nconmax']} / {m['buffers']['njmax']}" if m.get("buffers") else "one slot per possible contact"
            rows.append([NAME[t], BACKEND[b], num(m["largest"]), num(m["memory_mb"]), num(m["used_before_mb"]), f"{1024 * m['memory_mb'] / m['largest']:.0f}", buf])
    return table(["task", "backend", "largest number of environments", "MiB used", "MiB held by other programs", "KiB per environment", "contacts / constraint rows per environment"], rows)


def buffer_table():
    rows = []
    for t in TASKS:
        b = R["buffer_sizing"]["tasks"][t]
        for g in ("full", "wide"):
            rows.append([NAME[t], g, b[g]["contacts_per_world_max"], b[g]["contacts_per_world_pool_mean"], b["chosen_nconmax"], b[g]["rows_per_world_max"], b["chosen_njmax"]])
    return table(["task", "ranges", "most contacts in one env", "most contacts, mean over the batch", "pool size per env", "most rows in one env", "row limit"], rows)


def overflow_default():
    v = [f"{num(step(t, 'library default buffers', 'options')['overflow'])} of {num(R['improvements']['args']['episodes'])} {NAME[t]} episodes" for t in TASKS]
    return f"{v[0]}, {v[1]} and {v[2]} overflowed."


def profile_table():
    rows, groups = [], []
    for t in TASKS:
        for r in R["profile_warp"]["tasks"][t]:
            groups += [g for g in r["share_pct"] if g not in groups]
    for t in TASKS:
        for r in R["profile_warp"]["tasks"][t]:
            rows.append([NAME[t], num(r["n"]), num(r["whole_step_us"]), f"{r['mean_solver_iterations']:.1f}"]
                        + [f"{r['share_pct'].get(g, 0):.0f} %" for g in groups])
    return table(["task", "envs", "one physics step, µs", "mean Newton iterations"] + groups, rows)


def prof(task, n):
    return next(r for r in R["profile_warp"]["tasks"][task] if r["n"] == n)


def truncated(task, name):
    return next(r for r in R["solver_differences"]["truncated"] if (r["task"], r["name"]) == (task, name))


def truncated_table():
    rows = [[NAME[r["task"]], r["name"], pct(r["mj_step"]), pct(r["force"]),
             pct(R["improvements"]["tasks"][r["task"]]["shipped"]["success"] if r["name"] == "shipped" else step(r["task"], r["name"], "options")["success"])]
            for r in R["solver_differences"]["truncated"]]
    return table(["task", "solver setting", "C MuJoCo", "C MuJoCo, integrating M·qacc", "MuJoCo Warp"], rows)


def peg_cause(name):
    return next(r for r in R["solver_differences"]["peg"]["rows"] if r["name"] == name)


def peg_cause_table():
    rows = [["unchanged", "–", points_ci(R["solver_differences"]["peg"]["shipped_minus_warp"] | {"paired_ci": R["solver_differences"]["peg"]["shipped_minus_warp"]["ci"]}),
             R["solver_differences"]["peg"]["shipped_minus_warp"]["differ"]]]
    for r in R["solver_differences"]["peg"]["rows"]:
        if r["properties"]:
            c, w = r["minus_shipped_c"], r["minus_warp"]
            rows.append([r["name"], points_ci(c | {"paired_ci": c["ci"]}), points_ci(w | {"paired_ci": w["ci"]}), w["differ"]])
    return table(["C MuJoCo with", "minus unchanged C, points (95 %)", "minus Warp, points (95 %)", "episodes that differ from Warp"], rows)


def ladder_table():
    L = R["legacy_check"]["cpu_ladder"]
    rows = [[r["rung"]] + [big(L[t]["rungs"][i]["steps_per_s"]["median"]) for t in TASKS] for i, r in enumerate(L["peg_in_hole"]["rungs"])]
    return table(["steps/s in one process"] + [NAME[t] for t in TASKS], rows)


def render(text):
    env = {k: v for k, v in globals().items() if not k.startswith("__")}
    return re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1).strip(), env)), text, flags=re.S)  # noqa: S307 (own templates)


def outputs():
    """{path: expected full text}"""
    t = ROOT / "docs" / "templates"
    doc = render((t / "gpu_scale.md.in").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    a, b = readme.index(BEGIN) + len(BEGIN), readme.index(END)
    section = render((t / "readme_section.md.in").read_text(encoding="utf-8"))
    return {ROOT / "docs" / "gpu_scale.md": doc, ROOT / "README.md": readme[:a] + "\n" + section + readme[b:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    stale = 0
    for path, text in outputs().items():
        if a.check:
            same = path.exists() and path.read_text(encoding="utf-8") == text
            stale += not same
            print("up to date" if same else "STALE", path.relative_to(ROOT))
        else:
            path.write_text(text, encoding="utf-8")
            print("wrote", path.relative_to(ROOT))
    sys.exit(bool(stale))


if __name__ == "__main__":
    main()
