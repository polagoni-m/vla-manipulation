"""Every duration in the repository is measured with vlam.clock.now (CLOCK_MONOTONIC_RAW)."""

import re
import time
from pathlib import Path

from vlam.clock import drift, now

ROOT = Path(__file__).resolve().parents[1]
OTHER = re.compile(r"\b(perf_counter|monotonic|process_time|thread_time)(_ns)?\b|\btime\.time(_ns)?\b|\btimeit\b|from time import"
                   r"|datetime\.(utc)?now|ScopedTimer")


def test_no_other_clock_is_used():
    files = [f for d in ("src", "scripts") for f in (ROOT / d).rglob("*") if f.suffix in (".py", ".sh") and f.name != "clock.py"]
    assert len(files) > 30
    bad = [f"{f.relative_to(ROOT)}:{i}: {line.strip()}" for f in files
           for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if OTHER.search(line)]
    assert not bad, "\n".join(bad)


def test_now_is_the_raw_clock():
    a, b, c = time.clock_gettime(time.CLOCK_MONOTONIC_RAW), now(), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    assert a <= b <= c
    d = drift(0.05)
    assert d["raw_s"] >= 0.045 and 0.5 < d["monotonic_over_raw"] < 1.5
