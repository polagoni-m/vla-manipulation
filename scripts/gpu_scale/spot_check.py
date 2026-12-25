"""Second look at the points behind the headline, for a quiet machine. About 20 minutes.

1. C MuJoCo pool, 12 workers, 128 and 256 environments per worker, for the stack and the drawer.
   In the tuning run the best value of these two tasks was at the largest batch tried (128).
2. The best MuJoCo Warp point and the best C MuJoCo point of every task, measured again.

Five repeats of the complete environment per point, durations from CLOCK_MONOTONIC_RAW. What the
results may change is decided in spot_rules.py (RULES), which is copied into the result file.

    python scripts/gpu_scale/spot_check.py --note "idle machine"
    python scripts/gpu_scale/spot_check.py --repeat-disturbed stack3:cpu      # once per point

An interrupted or failed run is continued by the same command: failed points are measured again,
and an incomplete CPU pair is started over, because its two halves belong to one session. The exit
code is 1 while a point is missing.
"""

import argparse
import json
import sys
from pathlib import Path

from benchmark import heat, spawn
from spot_rules import LARGE, PAIRS, REPEATS, RULES, SMALL, WORKERS, attempts

from vlam.scale.stats import RESULTS, save_json, system_info


def best_points():
    """[(task, backend, n)]: the best stored MuJoCo Warp and C MuJoCo point of every task, CPU first."""
    scaling = json.loads((RESULTS / "scaling.json").read_text())["points"]
    tuning = json.loads((RESULTS / "cpu_tuning.json").read_text())["points"]
    out = []
    for backend, pts in (("cpu", scaling + tuning), ("warp", scaling)):
        for task in ("peg_in_hole", *PAIRS):
            q = [p for p in pts if p["task"] == task and p["backend"] == backend and "error" not in p]
            p = max(q, key=lambda p: p["env"]["steps_per_s"]["median"])
            if backend == "cpu" and p["workers"] != WORKERS:
                raise SystemExit(f"the best {task} pool has {p['workers']} workers, this script assumes {WORKERS}")
            out.append((task, backend, p["n"]))
    return out


def plan():
    """CPU points alone, CPU pairs, MuJoCo Warp points."""
    pairs = [[(task, "cpu", WORKERS * SMALL), (task, "cpu", WORKERS * LARGE)] for task in PAIRS]
    best = best_points()
    inside = [p for pair in pairs for p in pair]
    return [p for p in best if p[1] == "cpu" and p not in inside], pairs, [p for p in best if p[1] == "warp"]


class Session:
    def __init__(self, path, note, planned):
        self.path = Path(path)
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {
            "system": system_info(), "sessions": [], "rules": RULES, "planned": [list(p) for p in planned], "runs": [], "errors": []}
        self.res["sessions"].append({"note": note, **system_info()})

    def complete(self, point, attempt):
        v = attempts(self.res, *point)
        return len(v) > attempt and v[attempt] is not None

    def measure(self, point, attempt, repeats):
        task, backend, n = point
        r = spawn(task, backend, n, repeats, workers=WORKERS if backend == "cpu" else 0, physics=False)
        key = {"task": task, "backend": backend, "n": n, "attempt": attempt, "session": len(self.res["sessions"]) - 1}
        if "error" in r:
            self.res["errors"].append({**key, "error": r["error"]})
            print(f"{point} FAILED: {r['error']}", flush=True)
        else:
            steps = n * r["ticks"] * r["n_sub"]
            self.res["runs"].append({**key, "workers": r["workers"], "steps_per_s": [steps / w for w in r["env"]["wall_s"]],
                                     "compile_s": r["compile_s"], "episodes": r["episodes"], "during": r["during"], "load_before": r["load_before"]})
            print(f"{point} attempt {attempt}: " + ", ".join(f"{v:,.0f}" for v in self.res["runs"][-1]["steps_per_s"]), flush=True)
        save_json(self.path, self.res)

    def single(self, point, attempt):
        if not self.complete(point, attempt):
            self.measure(point, attempt, REPEATS)

    def pair(self, two, attempt):
        """Alternating repeats; which of the two goes first alternates as well."""
        if all(self.complete(p, attempt) for p in two):
            return
        for r in self.res["runs"]:      # an incomplete pair starts over; its runs stay on record
            if (r["task"], r["backend"], r["n"]) in two and r["attempt"] == attempt:
                r["discarded"] = "incomplete pair"
        for k in range(REPEATS):
            for p in two[::-1 if k % 2 else 1]:
                self.measure(p, attempt, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heat", type=float, default=600, help="seconds (at most) of GPU load before the MuJoCo Warp points")
    ap.add_argument("--repeat-disturbed", default="", metavar="TASK:BACKEND", help="measure a disturbed point (or CPU pair) once more and keep both values")
    ap.add_argument("--note", default="")
    ap.add_argument("--list", action="store_true", help="print the points in order and stop")
    ap.add_argument("--out", default=str(RESULTS / "spot_check.json"))
    a = ap.parse_args()
    alone, pairs, warp = plan()
    planned = [*alone, *(p for two in pairs for p in two), *warp]
    if a.list:
        return print("\n".join(map(str, planned)))
    s = Session(a.out, a.note, planned)
    attempt = 0
    if a.repeat_disturbed:
        task, backend = a.repeat_disturbed.split(":")
        chosen = [p for p in planned if p[:2] == (task, backend)]
        if not chosen or not all(s.complete(p, 0) for p in chosen):
            raise SystemExit(f"{a.repeat_disturbed}: no complete first measurement")
        if all(s.complete(p, 1) for p in chosen):
            raise SystemExit(f"{a.repeat_disturbed} was already repeated once")
        attempt, alone, warp = 1, [p for p in alone if p in chosen], [p for p in warp if p in chosen]
        pairs = [two for two in pairs if two[0] in chosen]
        planned = chosen
    for p in alone:
        s.single(p, attempt)
    for two in pairs:
        s.pair(two, attempt)
    if not all(s.complete(p, attempt) for p in warp):
        heat(a.heat)
    for p in warp:
        s.single(p, attempt)
    missing = [p for p in planned if not s.complete(p, attempt)]
    print("complete" if not missing else f"MISSING: {missing}", flush=True)
    sys.exit(bool(missing))


if __name__ == "__main__":
    main()
