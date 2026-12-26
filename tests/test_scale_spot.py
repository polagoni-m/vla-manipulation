"""spot_check.py and what its results change in the documents, on made-up results kept in memory
or in a temporary folder. The first measurements are the committed ones."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "gpu_scale"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(f"spot_{name}", SCRIPTS / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(str(SCRIPTS))


PEG, STACK, STACK_L, DRAWER, DRAWER_L = (("peg_in_hole", "cpu", 768), ("stack3", "cpu", 1536), ("stack3", "cpu", 3072), ("drawer", "cpu", 1536), ("drawer", "cpu", 3072))
WARP = [("peg_in_hole", "warp", 8192), ("stack3", "warp", 2048), ("drawer", "warp", 8192)]
PLANNED = [PEG, STACK, STACK_L, DRAWER, DRAWER_L, *WARP]


@pytest.fixture
def doc():
    """(renderer, first rate of a point, function that renders with made-up results)"""
    D = load("render_docs")
    first = {p: D.rate(D.published_cpu(p[0]) if p[1] == "cpu" else D.at(p[0], "warp", p[2])) for p in PLANNED}

    def render(scale, failed=(), second=None):
        """``scale``: rate of a point relative to the published one of its task and backend."""
        res = {"planned": [list(p) for p in PLANNED], "runs": [], "errors": []}
        for attempt, s in enumerate([scale] + ([second] if second else [])):
            for p in PLANNED:
                if attempt and p not in s:
                    continue
                key = dict(zip(("task", "backend", "n"), p), attempt=attempt)
                if p in failed:
                    res["errors"].append({**key, "error": "died"})
                else:
                    v = first[p] * s.get(p, 0.97 if p in (STACK_L, DRAWER_L) else 1.0)
                    res["runs"] += [{**key, "steps_per_s": [v * f]} for f in (0.99, 1.0, 1.01, 0.98, 1.02)]
        D.R["spot_check"] = res
        texts = {k.name: v for k, v in D.outputs().items()}
        return texts["gpu_scale.md"], texts["README.md"]
    return D, first, render


def headline(D, text, task):
    return next(ln for ln in text.splitlines() if ln.startswith(f"| {D.NAME[task]} |") and "**" in ln)


def test_the_plan_is_cpu_first_and_covers_the_headline_points():
    alone, pairs, warp = load("spot_check").plan()
    assert [*alone, *(p for two in pairs for p in two), *warp] == PLANNED


def test_without_a_result_nothing_is_said():
    D = load("render_docs")
    if D.spot() is None:
        assert D.spot_section() == D.note_line(" ") == ""
        assert not D.larger_batch_used()


def test_larger_batch_wins(doc):
    D, first, render = doc
    before = D.speedup("stack3")
    text, readme = render({STACK_L: 1.10})
    assert D.cpu_best("stack3")["n"] == 3072 and D.cpu_best("drawer")["n"] == 1536
    assert D.speedup("stack3") == pytest.approx(before / 1.10)
    for t in (text, readme):
        assert "3,072 envs" in headline(D, t, "stack3") and "3,072 envs" not in headline(D, t, "drawer")
    assert "The larger batch wins and is the CPU reference" in text and "does not win" in text      # stack, drawer
    assert "256 environments per worker from the second look" in text
    # 454k is above MuJoCo Warp at 128 environments (427k): the crossover moves
    assert D.crossover("stack3") == 256 and headline(D, text, "stack3").endswith("| 256 |")


def test_larger_batch_loses(doc):
    D, first, render = doc
    before = {t: D.speedup(t) for t in D.TASKS}
    text, _ = render({})
    assert {t: D.speedup(t) for t in D.TASKS} == before
    assert text.count("The larger batch does not win") == 2 and "second look below" not in text.replace("\n", " ")
    assert "All repeated medians are within 5 %" in text


def test_larger_batch_wins_in_a_slower_session_but_the_higher_reference_stays(doc):
    D, first, render = doc
    before = D.speedup("stack3")
    text, _ = render({STACK: 0.90, STACK_L: 0.96})
    assert D.speedup("stack3") == before and "the higher published value remains the reference" in text


@pytest.mark.parametrize("lost", [STACK_L, STACK])
def test_a_failed_point_is_not_measured_and_never_a_loss(doc, lost):
    D, first, render = doc
    before = D.speedup("stack3")
    text, _ = render({}, failed=[lost])
    assert D.speedup("stack3") == before
    assert "**3-block stack, 256 environments per worker: not measured.**" in text
    assert text.count("The larger batch does not win") == 1        # the drawer
    assert f"Not measured: 3-block stack, C MuJoCo pool, {lost[2]:,} environments." in text


def test_a_disturbed_pair_is_repeated_and_both_values_are_shown(doc):
    D, first, render = doc
    text, _ = render({STACK: 0.99, STACK_L: 0.70}, second={STACK: 1.0, STACK_L: 1.05})
    row = next(ln for ln in text.splitlines() if ln.startswith("| 3-block stack | C MuJoCo pool | 3,072 |"))
    assert D.big(0.70 * first[STACK_L]) in row and D.big(1.05 * first[STACK_L]) in row
    assert D.cpu_best("stack3")["n"] == 3072       # the repeat decides
    D.R["spot_check"]["runs"] = [r for r in D.R["spot_check"]["runs"] if not (r["attempt"] == 1 and r["n"] == 3072)]
    D.R["spot_check"]["errors"].append({"task": "stack3", "backend": "cpu", "n": 3072, "attempt": 1, "error": "died"})
    assert D.S.verdict(D.R["spot_check"], "stack3")[0] == D.S.MISSING


def test_a_large_change_is_named_beside_the_headline(doc):
    D, first, render = doc
    before = D.speedup("peg_in_hole")
    text, readme = render({WARP[0]: 0.80})
    note = "differs by more than 5 % for: peg-in-hole, MuJoCo Warp, 8,192 environments"
    assert "(-20.0 %)" in D.spot_note() and D.speedup("peg_in_hole") == before
    summary = text[text.index("**Results**"):text.index("## Scope")]
    assert note in summary and note in text[text.index("### Second look"):]
    top = readme[readme.index(D.BEGIN):readme.index("![64 of 4,096")]
    assert note in top


def test_a_slower_cpu_repeat_keeps_the_higher_reference_and_says_so(doc):
    """As measured: every pool slower than before, the larger stack batch ahead in the session."""
    D, first, render = doc
    before = {t: D.speedup(t) for t in D.TASKS}
    text, readme = render({PEG: 0.73, STACK: 0.79, STACK_L: 0.795, DRAWER: 0.845, DRAWER_L: 0.80})
    assert {t: D.speedup(t) for t in D.TASKS} == before and not D.larger_batch_used()
    summary = text[text.index("**Results**"):text.index("## Scope")]
    top = readme[readme.index(D.BEGIN):readme.index("![64 of 4,096")]
    for part in (summary, top):
        assert "lower rates for the CPU pool: peg-in-hole" in part and "kept as the reference, which favours the CPU" in part
        assert "cause of the difference was not established" in part and "MuJoCo Warp rates repeated within" in part
    assert "the higher published value remains the reference. The repeats overlap" in text


# --------------------------------------------------------------------- the script itself
@pytest.fixture
def script(monkeypatch, tmp_path):
    C = load("spot_check")
    log, broken = [], set()

    def spawn(task, backend, n, repeats, workers=0, physics=False):
        log.append((task, backend, n))
        if (task, backend, n) in broken:
            return {"task": task, "backend": backend, "n": n, "error": "died"}
        return {"ticks": 10, "n_sub": 10, "workers": workers, "env": {"wall_s": [0.1] * repeats}, "compile_s": 1.0, "episodes": {}, "during": {}, "load_before": 0.0}

    monkeypatch.setattr(C, "spawn", spawn)
    monkeypatch.setattr(C, "heat", lambda s: log.append("heat"))
    monkeypatch.setattr(C, "system_info", lambda: {})
    out = tmp_path / "spot.json"

    def run(*args):
        log.clear()
        monkeypatch.setattr(sys, "argv", ["spot_check.py", "--out", str(out), *args])
        with pytest.raises(SystemExit) as e:
            C.main()
        return e.value.code, list(log), json.loads(out.read_text())
    return C, run, broken


def test_order_alternation_and_heating(script):
    C, run, _ = script
    code, log, res = run()
    assert code == 0 and log.count("heat") == 1
    h = log.index("heat")
    assert all(p[1] == "cpu" for p in log[:h]) and log[h + 1:] == WARP
    assert log[1:11] == [STACK, STACK_L, STACK_L, STACK, STACK, STACK_L, STACK_L, STACK, STACK, STACK_L]
    assert C.attempts(res, *STACK_L) == [pytest.approx(3072 * 100 / 0.1)]
    assert run()[:2] == (0, [])     # everything is there: nothing runs again


def test_a_failed_point_is_tried_again_and_its_pair_starts_over(script):
    C, run, broken = script
    broken.add(STACK_L)
    code, log, res = run()
    assert code == 1 and len(res["errors"]) == 5 and len(log) == 1 + 10 + 10 + 1 + 3
    broken.clear()
    code, log, res = run()
    assert code == 0 and log.count(STACK) == log.count(STACK_L) == 5 and len(log) == 10
    assert sum("discarded" in r for r in res["runs"]) == 5 and len(res["errors"]) == 5
    assert C.attempts(res, *STACK) == [pytest.approx(1536 * 100 / 0.1)]


def test_a_disturbed_point_can_be_repeated_once(script):
    C, run, _ = script
    run()
    code, log, res = run("--repeat-disturbed", "stack3:cpu")
    assert code == 0 and log.count(STACK) == log.count(STACK_L) == 5 and len(log) == 10
    assert len(C.attempts(res, *STACK)) == 2 and len(C.attempts(res, *DRAWER)) == 1
    assert run("--repeat-disturbed", "stack3:cpu")[0] != 0      # a second time is refused
    code, log, res = run("--repeat-disturbed", "peg_in_hole:warp")
    assert code == 0 and log == ["heat", WARP[0]] and len(C.attempts(res, *WARP[0])) == 2
