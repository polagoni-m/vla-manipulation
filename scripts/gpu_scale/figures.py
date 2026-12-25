"""Figures for docs/gpu_scale.md, drawn from the committed files in results/gpu_scale.

    python scripts/gpu_scale/figures.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from vlam.scale.stats import RESULTS  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"cpu": "#257de0", "warp": "#f47230", "mjx": "#00b894"}
MARK = {"cpu": "s", "warp": "o", "mjx": "^"}
LABEL = {"cpu": "C MuJoCo pool", "warp": "MuJoCo Warp", "mjx": "MJX (JAX)"}
TITLE = {"peg_in_hole": "Peg-in-hole", "stack3": "Three-block stack", "drawer": "Drawer"}
BLUES = LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
OUT = RESULTS / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def read(name):
    return json.loads((RESULTS / name).read_text())


def scaling_points():
    """Successful points by number of environments (the file holds them in the order they ran)."""
    return sorted((p for p in read("scaling.json")["points"] if "error" not in p), key=lambda p: p["n"])


def human(v, _=None):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


def scaling():
    pts = scaling_points()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, layout="constrained")
    for ax, task in zip(axes, TITLE):
        for b in ("cpu", "warp", "mjx"):
            q = [p for p in pts if p["task"] == task and p["backend"] == b]
            if not q:
                continue
            n = [p["n"] for p in q]
            s = [p["env"]["steps_per_s"] for p in q]
            y = [v["median"] for v in s]
            ax.fill_between(n, [v["min"] for v in s], [v["max"] for v in s], color=COLOR[b], alpha=0.25, lw=0)
            ax.plot(n, y, color=COLOR[b], lw=2, marker=MARK[b], ms=5,
                    label=LABEL[b] + (f", up to {q[-1]['workers']} workers" if b == "cpu" else ""))
            k = int(np.argmax(y))
            ax.annotate(human(round(y[k], -4 if y[k] > 1e6 else -3)), (n[k], y[k]), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8.5)
        ax.set(xscale="log", yscale="log", title=TITLE[task], xlabel="environments")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 16, 256, 4096, 32768], ["1", "16", "256", "4,096", "32,768"])
        ax.yaxis.set_major_formatter(human)
        ax.minorticks_off()
    axes[0].set_ylabel("physics steps per second")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("Complete environment: controller, randomization, observation, reward and resets included."
                 " Line: median, band: range of the repeats, label: peak", fontsize=9, color=MUTED, x=0.01, ha="left")
    save(fig, "scaling.png")


def memory():
    pts = [p for p in scaling_points() if p["backend"] == "warp"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for task, c, m in zip(TITLE, ("#257de0", "#f47230", "#00b894"), "so^"):
        q = [p for p in pts if p["task"] == task]
        n = [p["n"] for p in q]
        axes[0].plot(n, [p["memory_mb"] / 1024 for p in q], color=c, lw=2, marker=m, ms=5, label=TITLE[task])
        q = [p for p in q if p["n"] >= 1024]
        axes[1].plot([p["n"] for p in q], [p["memory_mb"] / p["n"] * 1024 for p in q], color=c, lw=2, marker=m, ms=5)
    axes[0].set(title="Device memory, MuJoCo Warp", xlabel="environments", ylabel="GiB")
    axes[1].set(title="Memory per environment", xlabel="environments", ylabel="KiB")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xscale("log", base=2)
    axes[0].set_xticks([1, 16, 256, 4096, 32768], ["1", "16", "256", "4,096", "32,768"])
    axes[1].set_xticks([1024, 4096, 16384], ["1,024", "4,096", "16,384"])
    axes[0].legend(frameon=False, fontsize=8.5)
    save(fig, "memory.png")


def improvements():
    res = read("improvements.json")["tasks"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharey=True, layout="constrained")
    for j, task in enumerate(TITLE):
        rows = res[task]["steps"]
        y = np.arange(len(rows))[::-1]
        s = [r["steps_per_s"]["median"] / 1e6 for r in rows]
        ax = axes[0, j]
        ax.barh(y, s, height=0.62, color=[MUTED] + ["#257de0"] * (len(rows) - 1))
        for yy, v in zip(y, s):
            ax.text(v, yy, f" {v:.2f}", va="center", fontsize=8.5)
        ax.set(title=TITLE[task], yticks=y, yticklabels=[r["name"] for r in rows], xlim=(0, max(s) * 1.15))
        ax.set_xlabel("million physics steps per second")
        ax = axes[1, j]
        p = [100 * r["success"]["rate"] for r in rows]
        e = [[100 * (r["success"]["rate"] - r["success"]["lo"]) for r in rows], [100 * (r["success"]["hi"] - r["success"]["rate"]) for r in rows]]
        ax.errorbar(p, y, xerr=e, fmt="o", color="#257de0", ms=6, capsize=3, lw=1.5)
        ax.set_xlabel("success, % (95 % interval), wide ranges")
        ax.set_xlim(min(p) - max(e[0]) - 2, min(max(p) + max(e[1]) + 2, 101))
        for a in (axes[0, j], axes[1, j]):
            a.grid(axis="y", visible=False)
    save(fig, "improvements.png")


NAMES = {"err": "pose error, mm", "clearance": "clearance, mm per side", "gain": "servo gain, x nominal",
         "friction": "friction, x nominal", "mass": "object mass, x nominal", "frictionloss": "drawer friction, N",
         "damping": "joint damping, x nominal", "err_x": "pose error x, mm", "err_y": "pose error y, mm",
         "yaw": "largest block yaw, deg"}


def robustness():
    res = read("robustness.json")["tasks"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.6), layout="constrained", width_ratios=(1, 1, 1, 1.25))
    for i, task in enumerate(TITLE):
        row = res[task]
        cur = row["curves"]
        top = [k for k in sorted(cur, key=lambda k: -cur[k]["span"]) if k not in ("err_x", "err_y")][:3]
        lows = [min(p["lo"] for p in cur[k]["gpu"]) for k in top]
        for ax, k in zip(axes[i], top):
            e = np.asarray(cur[k]["edges"])
            x = (e[1:] + e[:-1]) / 2
            g = cur[k]["gpu"]
            ax.fill_between(x, [100 * p["lo"] for p in g], [100 * p["hi"] for p in g], color="#f47230", alpha=0.25, lw=0)
            ax.plot(x, [100 * p["rate"] for p in g], color="#f47230", lw=2, label="MuJoCo Warp, 95 % band")
            ax.plot(x, 100 * np.asarray(cur[k]["cpu_rate"]), "s", color="#257de0", ms=4, label="C MuJoCo, same episodes")
            ax.set(xlabel=NAMES[k], ylim=(lo := 100 * min(lows) - (2 if min(lows) > 0.5 else 5), 100 + 0.04 * (100 - lo)))
        axes[i, 0].set_ylabel("success, %")
        axes[i, 0].set_title(f"{TITLE[task]}: {row['episodes']:,} episodes")
        m = list(row["maps"].values())[0]
        ax = axes[i, 3]
        z = 100 * np.asarray(m["k"]) / np.maximum(np.asarray(m["n"]), 1)
        im = ax.pcolormesh(m["x_edges"], m["y_edges"], np.ma.masked_where(np.asarray(m["n"]) == 0, z), cmap=BLUES,
                           vmin=min(np.floor(z[np.asarray(m["n"]) > 0].min() / 5) * 5, 95), vmax=100, edgecolors="white", linewidth=0.8)
        ax.grid(False)
        ax.set(xlabel=NAMES[m["x"]], ylabel=NAMES[m["y"]])
        fig.colorbar(im, ax=ax, label="success, %")
    axes[0, 2].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "robustness_map.png")


def main():
    for f in (scaling, memory, improvements, robustness):
        try:
            f()
        except FileNotFoundError as e:
            print("skipped", f.__name__, e.filename)


if __name__ == "__main__":
    main()
