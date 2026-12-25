"""Statistics and run metadata shared by the GPU-scale scripts."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[3] / "results" / "gpu_scale"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": round(float(k) / n, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """95 % Newcombe interval for the difference of two proportions p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), float(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)))


def paired_interval(only_a: int, only_b: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval for the difference in success rate a - b on the same n episodes, from the
    episodes in which one of the two succeeds. With no or few of them the normal interval
    collapses, so the rule of three is its floor."""
    d = (only_a - only_b) / n
    half = max(z * np.sqrt(max(only_a + only_b - (only_a - only_b) ** 2 / n, 0.0)) / n, 3.0 / n)
    return float(d - half), float(d + half)


def spread(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max()),
            "std": float(x.std(ddof=1)) if x.size > 1 else 0.0, "n": int(x.size)}


def gpu_query(fields: str) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        return [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return []


def disk_guard() -> None:
    """Called before every measured point. Stops when a watched disk runs low
    (``DISK_GUARD="<path>:<GB>"``), or with exit code 75 when the file ``PAUSE_FILE`` exists."""
    pause = os.environ.get("PAUSE_FILE")
    if pause and os.path.exists(pause):
        print("paused before the next point", flush=True)
        raise SystemExit(75)
    path, _, limit = os.environ.get("DISK_GUARD", "").rpartition(":")
    if path and shutil.disk_usage(path).free < float(limit) * 1024 ** 3:
        raise SystemExit(f"less than {limit} GB free on {path}")


def _version(p):
    try:
        return metadata.version(p)
    except metadata.PackageNotFoundError:
        return None


def system_info() -> dict:
    """Versions, hardware and current load. No host or user names."""
    cpu = ""
    try:
        cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text()).group(1)
    except (OSError, AttributeError):
        pass
    g = gpu_query("name,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw")
    keys = ("name", "driver", "memory_total_mb", "memory_used_mb", "utilization_pct", "sm_clock_mhz", "temp_c", "power_w")
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": platform.python_version(),
            "packages": {p: _version(p) for p in ("mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang", "jax", "numpy")},
            "cpu": cpu, "logical_cpus": os.cpu_count(), "load_avg": [round(v, 2) for v in os.getloadavg()],
            "gpu": dict(zip(keys, g))}


def _plain(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_plain) + "\n")
    return path
