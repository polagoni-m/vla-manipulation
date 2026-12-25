"""What the results of spot_check.py may change. Used by the script and by render_docs.py.

A result file holds ``runs`` (successful processes), ``errors`` (failed ones) and ``planned``. A run
belongs to an ``attempt``: 0 is the first measurement, 1 the single repeat of a disturbed one.
"""

from statistics import median

WORKERS, SMALL, LARGE = 12, 128, 256        # environments per worker of the CPU pairs
PAIRS = ("stack3", "drawer")
REPEATS = 5
WINS, HOLDS, MISSING = "larger batch wins", "larger batch does not win", "not measured"

RULES = [
    "CPU points run first, before any GPU load. For the stack and the drawer the repeats of 128 and 256 environments per worker "
    "alternate in the same session, each in its own process.",
    "256 is judged only against 128 of this same session: it wins if its median of 5 is higher.",
    "If 256 wins, its same-session median becomes a candidate for the CPU reference of that task. The reference is the higher of "
    "the published value and this candidate, never the lower one, and the ratio and the crossover are computed again with it.",
    "If 256 does not win, or was not measured, the published reference stays. A missing measurement is reported as not measured, never as a loss.",
    "The repeated best points never replace a value. They are reported next to the first measurement, and a median that differs by "
    "more than 5 % is named beside the headline.",
    "No point is measured again because of its value. A point disturbed under the rule of the timing session (another program using a "
    "full core for more than 25 % of it) is repeated once with --repeat-disturbed; both values are reported and the repeat decides.",
]


def values(res, task, backend, n, attempt):
    """Rates of the valid runs of one point, in the order measured."""
    q = [r for r in res["runs"] if (r["task"], r["backend"], r["n"], r["attempt"]) == (task, backend, n, attempt) and not r.get("discarded")]
    return [v for r in q for v in r["steps_per_s"]]


def attempts(res, task, backend, n):
    """Median of each attempt; None for one that is not complete."""
    last = max((r["attempt"] for r in res["runs"] + res["errors"] if (r["task"], r["backend"], r["n"]) == (task, backend, n)), default=0)
    v = [values(res, task, backend, n, k) for k in range(last + 1)]
    return [median(x) if len(x) >= REPEATS else None for x in v]


def verdict(res, task):
    """(state, median at 128, median at 256) of the last attempt of a CPU pair."""
    a, b = (attempts(res, task, "cpu", WORKERS * k) for k in (SMALL, LARGE))
    if len(a) != len(b) or a[-1] is None or b[-1] is None:
        return MISSING, None, None
    return (WINS if b[-1] > a[-1] else HOLDS), a[-1], b[-1]
