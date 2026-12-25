"""Second look at the points behind the headline, for a quiet machine. About 15 minutes.

1. C MuJoCo pool, 12 workers, 128 and 256 environments per worker, for the stack and the drawer.
   In the tuning run the best value of these two tasks was at the largest batch tried (128).
2. The best MuJoCo Warp point and the best C MuJoCo point of every task, measured again.

Five repeats of the complete environment per point, each point in a fresh process, one shuffled
order, GPU warmed up first, durations from CLOCK_MONOTONIC_RAW.

Decided before the run (written into the result file as ``rules``):

* The CPU reference of a task is the highest median of all pool configurations measured at 12
  workers or fewer, this run's 256 environments per worker included. If 256 wins, the headline
  ratio and the crossover of that task are computed again with it, also when the ratio gets
  smaller. If it does not win, nothing changes.
* The repeated best points never replace a value. They are reported next to the first
  measurement. If a median differs by more than 5 %, the text says so beside the headline.
* No point is measured again because of its value. A point disturbed under the rule of the timing
  session is repeated once, and both values are reported.

    python scripts/gpu_scale/spot_check.py --note "idle machine"     # continues an existing file
"""

import argparse
import json
import random

from benchmark import Store, heat, spawn

from vlam.scale.stats import RESULTS

WORKERS = 12
RULES = [" ".join(line.split()) for line in __doc__.split("Decided before the run")[1].split("    python")[0].split("* ")[1:]]


def best_points():
    """The best stored MuJoCo Warp and C MuJoCo point of every task."""
    scaling = json.loads((RESULTS / "scaling.json").read_text())["points"]
    tuning = json.loads((RESULTS / "cpu_tuning.json").read_text())["points"]
    out = []
    for task in ("peg_in_hole", "stack3", "drawer"):
        for backend, pts in (("warp", scaling), ("cpu", scaling + tuning)):
            q = [p for p in pts if p["task"] == task and p["backend"] == backend and "error" not in p]
            p = max(q, key=lambda p: p["env"]["steps_per_s"]["median"])
            out.append((task, backend, p["n"], p["workers"] if backend == "cpu" else 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--heat", type=float, default=600)
    ap.add_argument("--note", default="")
    ap.add_argument("--list", action="store_true", help="print the points and stop")
    ap.add_argument("--out", default=str(RESULTS / "spot_check.json"))
    a = ap.parse_args()
    todo = best_points()
    todo += [p for task in ("stack3", "drawer") for per in (128, 256) if (p := (task, "cpu", per * WORKERS, WORKERS)) not in todo]
    random.Random(4).shuffle(todo)
    if a.list:
        return print("\n".join(map(str, todo)))
    st = Store(a.out, {"note": a.note, "rules": RULES})
    todo = [p for p in todo if st.get(task=p[0], backend=p[1], n=p[2]) is None]
    if todo:
        heat(a.heat)
    for task, backend, n, workers in todo:
        r = spawn(task, backend, n, a.repeats, workers=workers, physics=False)
        st.add({**r, "repeats": a.repeats, "per_worker": n // workers if workers else None, "order": len(st.res["points"])})


if __name__ == "__main__":
    main()
