"""The measuring code itself: what the clock covers, and the intervals that are reported."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vlam.scale
from vlam.scale.stats import newcombe, paired_interval, wilson

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "gpu_scale"
WORK = 0.03         # seconds of work that one run leaves pending


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(f"measured_{name}", SCRIPTS / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(str(SCRIPTS))


class LazyEnv:
    """Like a GPU: ``run`` returns at once and the work is done when ``sync`` waits for it."""

    tm = SimpleNamespace(ticks=10, n_sub=10, dt=0.002)
    workers = None

    def __init__(self, *a, **k):
        self.pending = 0.0

    def run(self, ticks):
        self.pending += WORK * ticks / self.tm.ticks

    def sync(self):
        time.sleep(self.pending)
        self.pending = 0.0

    def run_physics(self, table):
        self.run(self.tm.ticks)

    def record_ctrl(self, ticks):
        return None

    def reset(self):
        pass

    def drain(self):
        return {"success": np.ones(4), "flags": np.zeros(4, dtype=int)}

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def test_the_clock_stops_after_the_device_has_finished(monkeypatch):
    """Without the wait, only the time to queue the work would be measured."""
    B = load("benchmark")
    monkeypatch.setattr(vlam.scale, "make_env", LazyEnv)
    monkeypatch.setattr(B, "gpu_query", lambda fields: ["100"] * len(fields.split(",")))
    a = argparse.Namespace(task="drawer", backend="cpu", n=4, repeats=3, ranges="full", env_args=json.dumps({}), workers=1,
                           ticks=0, physics=True)
    r = B.point(a)
    assert len(r["env"]["wall_s"]) == len(r["physics"]["wall_s"]) == 3
    for kind in ("env", "physics"):
        assert min(r[kind]["wall_s"]) >= 0.95 * WORK, kind
        assert r[kind]["steps_per_s"]["max"] <= 4 * 100 / (0.95 * WORK)


def test_improvement_timing_waits_for_the_device_too(monkeypatch):
    M = load("improvements")
    monkeypatch.setattr(M, "make_env", LazyEnv)
    values, dt = M.speed("drawer", {}, 4, 3)
    assert len(values) == 3 and max(values) <= 4 * 100 / (0.95 * WORK) and dt == 0.002


def test_paired_interval_reference_values():
    lo, hi = paired_interval(70, 22, 24576)
    # by hand: d = 48/24576, half = 1.96 sqrt(92 - 48^2/24576) / 24576
    assert (lo, hi) == (pytest.approx(0.0011886, abs=1e-6), pytest.approx(0.0027177, abs=1e-6))
    assert paired_interval(0, 0, 1000) == (-0.003, 0.003)       # rule of three
    assert paired_interval(3, 9, 500) == tuple(-v for v in reversed(paired_interval(9, 3, 500)))


@pytest.mark.parametrize("p_a,p_b", [(0.004, 0.002), (0.02, 0.02), (0.10, 0.05)])
def test_paired_interval_covers_the_true_difference(p_a, p_b):
    """95 % nominal; half the width would cover about 67 %."""
    n, trials = 5000, 2000
    rng = np.random.default_rng(3)
    counts = rng.multinomial(n, [p_a, p_b, 1 - p_a - p_b], size=trials)
    hit = [lo <= p_a - p_b <= hi for lo, hi in (paired_interval(int(a), int(b), n) for a, b, _ in counts)]
    assert 0.93 <= np.mean(hit) <= 0.97


def test_wilson_and_newcombe_reference_values():
    assert wilson(34, 50) == (pytest.approx(0.5419, abs=1e-4), pytest.approx(0.7924, abs=1e-4))
    assert wilson(0, 0) == (0.0, 1.0)
    # Newcombe (1998), method 10, example 56/70 against 48/80
    assert newcombe(56, 70, 48, 80) == (pytest.approx(0.0524, abs=1e-4), pytest.approx(0.3339, abs=1e-4))


def test_robustness_analysis_reports_the_paired_interval():
    """The stored analysis is what these functions give on the stored episodes."""
    R = load("robustness")
    r = json.loads((R.RESULTS / "robustness.json").read_text())["tasks"]
    for task, row in r.items():
        z, g = R.load(task), row["agreement"]
        x, y = z["gpu_success"], z["cpu_success"]
        a, b = int((x & ~y).sum()), int((~x & y).sum())
        assert (a, b) == (g["only_gpu_succeeds"], g["only_cpu_succeeds"])
        assert g["paired_ci"] == [round(v, 6) for v in paired_interval(a, b, z["n"])]


def _fragile(path, task, seed, ids, option, props):
    """Episode 5 kills its process, episode 9 never ends."""
    import os
    if 5 in ids:
        os._exit(3)
    if 9 in ids:
        time.sleep(60)
    np.save(path, np.stack([(ids % 2).astype(np.int8), np.zeros(len(ids), dtype=np.int8)]))


def test_a_dying_or_hanging_process_is_reported_and_blocks_nothing():
    D = load("solver_differences")
    t = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    code, unstable = D.outcomes("drawer", 0, 12, {}, None, 4, 6.0, target=_fragile)
    assert time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - t < 50
    assert code[5] == D.CRASHED and code[9] == D.TIMEOUT
    ok = [i for i in range(12) if i not in (5, 9)]
    assert code[ok].tolist() == [i % 2 for i in ok] and not unstable.any()
    assert D.summary(code, unstable)["crashed"] == 1 and D.summary(code, unstable)["timeout"] == 1
