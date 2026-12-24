"""The clock for every duration measured in this repository.

``time.perf_counter`` and ``time.monotonic`` read CLOCK_MONOTONIC, which follows time
synchronization. Under WSL2 it ran several percent slow for hours, which makes every speed look
higher than it is, and the wall clock (``time.time``) moves in steps. CLOCK_MONOTONIC_RAW is the
hardware counter without either correction.
"""

import time

_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)     # Linux and macOS


def now() -> float:
    """Seconds on an arbitrary scale; only differences mean something."""
    return time.perf_counter() if _RAW is None else time.clock_gettime(_RAW)


def drift(seconds: float = 10.0) -> dict:
    """Rate of the monotonic and the wall clock against the raw clock over ``seconds``."""
    ids = (time.CLOCK_MONOTONIC_RAW, time.CLOCK_MONOTONIC, time.CLOCK_REALTIME)
    a = [time.clock_gettime(i) for i in ids]
    time.sleep(seconds)
    d = [time.clock_gettime(i) - x for i, x in zip(ids, a)]
    return {"raw_s": round(d[0], 4), "monotonic_over_raw": round(d[1] / d[0], 5), "wall_over_raw": round(d[2] / d[0], 5)}
