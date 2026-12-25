"""Throughput and memory against the number of environments.

Each point runs in its own process, so memory and compile time are clean. Two workloads:

* ``env``      the complete environment: scripted controller, randomized models ("full" ranges),
               observation, reward, termination and auto-reset. One repeat = one whole episode
               of every environment, including its reset.
* ``physics``  the physics steps of that same episode alone: the recorded actuator commands are
               replayed with nothing else in the loop.

Reported: physics steps/s, control steps/s, real-time factor (simulated / wall time), device
memory, start-up and compile time. The first run of each workload is never timed.

    python scripts/gpu_scale/benchmark.py tune                    # CPU: workers x envs per worker
    python scripts/gpu_scale/benchmark.py sweep --backends cpu,warp,mjx
    python scripts/gpu_scale/benchmark.py largest --backends warp # environments that fit in memory
    python scripts/gpu_scale/benchmark.py point --task drawer --backend warp --n 2048
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from vlam.clock import drift, now
from vlam.contact import scenes as S
from vlam.scale.stats import RESULTS, disk_guard, gpu_query, save_json, spread, system_info

MARK = "@@RESULT "
# Sizes measured. The points that decide the peak and the crossover get the full number of repeats
# (KEY_N), the others three.
GRID = {"warp": (1, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768),
        "mjx": (1, 1024, 4096), "cpu": (1, 48, 192, 768, 1536)}
KEY_N = {"warp": (64, 128, 256, 512, 1024, 2048, 4096, 8192), "mjx": (1024,), "cpu": (192, 768, 1536)}
MAX_N = {("stack3", "warp"): 16384}   # stops well past the plateau
PHYSICS_MAX_N = {"cpu": 768, "warp": 8192, "mjx": 1}   # largest N of the physics-only workload
# Beyond this share of the device memory in use, the WSL2 driver moves allocations to host memory
# instead of failing, and a run takes hours. Such a point counts as not fitting.
FULL_DEVICE = 0.92
WARM_TICKS = 25


class Sampler(threading.Thread):
    """Samples GPU clock, utilization and temperature and the CPU load while a point runs."""

    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu, self.rows, self.stop = gpu, [], threading.Event()

    def run(self):
        while not self.stop.wait(1.0):
            g = gpu_query("clocks.sm,utilization.gpu,temperature.gpu,power.draw") if self.gpu else []
            self.rows.append([*(float(x) if x.replace(".", "").isdigit() else None for x in g), os.getloadavg()[0]])

    def summary(self):
        self.stop.set()
        self.join(timeout=30)
        names = (["sm_clock_mhz", "gpu_util_pct", "gpu_temp_c", "gpu_power_w"] if self.gpu else []) + ["load_1min"]
        out = {}
        for i, k in enumerate(names):
            v = [r[i] for r in self.rows if len(r) == len(names) and r[i] is not None]
            if v:
                out[k] = {"min": min(v), "mean": round(sum(v) / len(v), 1), "max": max(v)}
        return out


def used_mb():
    q = gpu_query("memory.used")
    return float(q[0]) if q else None


def point(a) -> dict:
    """Measure one (task, backend, N) in this process."""
    gpu = a.backend != "cpu"
    load0, before = os.getloadavg()[0], used_mb() if gpu else None
    t0 = now()
    from vlam.scale import make_env

    kw = {"ranges": a.ranges, "track": "off", "seed": 0}
    kw.update(json.loads(a.env_args))
    if "disable" in kw:
        kw["disable"] = tuple(kw["disable"])
    if a.backend == "cpu":
        kw["workers"] = a.workers
    env = make_env(a.task, a.backend, a.n, **kw)
    env.reset()
    env.sync()
    t_build = now() - t0
    if gpu:
        used, total = (float(v) for v in gpu_query("memory.used,memory.total"))
        if used > FULL_DEVICE * total:
            sys.exit(f"out of memory: {used:.0f} of {total:.0f} MiB in use after the environments were built")
    ticks = a.ticks or env.tm.ticks
    t = now()
    env.run(min(ticks, WARM_TICKS))   # compiles and warms up
    env.sync()
    t_first = now() - t
    env.reset()
    env.sync()
    sampler = Sampler(gpu)
    sampler.start()
    runs = {"env": []}
    for _ in range(a.repeats):
        t = now()
        env.run(ticks)
        env.sync()
        runs["env"].append(now() - t)
    after = used_mb() if gpu else None
    rec = env.drain()
    out = {"task": a.task, "backend": a.backend, "n": a.n, "ticks": ticks, "n_sub": env.tm.n_sub,
           "env_args": json.loads(a.env_args), "workers": getattr(env, "workers", None)}
    if a.physics:
        runs["physics"] = []
        env.reset()
        table = env.record_ctrl(ticks)
        for k in range(min(a.repeats, 3) + 1):      # one warm-up run and three timed ones
            env.reset()
            env.sync()
            t = now()
            env.run_physics(table)
            env.sync()
            if k:
                runs["physics"].append(now() - t)
    steps = a.n * ticks * env.tm.n_sub
    for k, walls in runs.items():
        out[k] = {"wall_s": [round(w, 5) for w in walls], "steps_per_s": spread([steps / w for w in walls])}
        out[k]["control_steps_per_s"] = out[k]["steps_per_s"]["median"] / env.tm.n_sub
        out[k]["real_time_factor"] = out[k]["steps_per_s"]["median"] * env.tm.dt
    out["start_s"], out["first_run_s"] = round(t_build, 2), round(t_first, 2)
    out["compile_s"] = round(max(t_build + t_first - out["env"]["wall_s"][0] * min(ticks, WARM_TICKS) / ticks, 0.0), 2)
    out["episodes"] = {"n": int(len(rec["success"])), "success": int(rec["success"].sum()),
                       "overflow": int((rec["flags"] & 2 > 0).sum()), "unstable": int((rec["flags"] & 1 > 0).sum())}
    if gpu:
        out["memory_mb"] = after - before
        out["memory_mb_per_env"] = round((after - before) / a.n, 4)
        out["gpu_used_before_mb"] = before
    if hasattr(env, "buffer_use"):
        out["buffers"] = env.buffer_use()
    out["load_before"], out["during"] = round(load0, 2), sampler.summary()
    env.close()
    return out


def spawn(task, backend, n, repeats, workers=0, env_args=None, physics=True, ticks=0, timeout=3600, ranges="full",
          extra_env=None):
    """Run one point in a fresh process; a failure (for example out of memory) is a result too."""
    cmd = [sys.executable, os.path.abspath(__file__), "point", "--task", task, "--backend", backend, "--n", str(n),
           "--repeats", str(repeats), "--workers", str(workers), "--env-args", json.dumps(env_args or {}),
           "--ticks", str(ticks), "--ranges", ranges] + (["--physics"] if physics else [])
    disk_guard()
    # no persistent JAX cache here: the reported start-up time includes compilation
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"} | {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"} | (extra_env or {})
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"task": task, "backend": backend, "n": n, "error": f"timeout after {timeout} s"}
    for line in p.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    text = p.stderr + p.stdout
    oom = any(w in text for w in ("out of memory", "RESOURCE_EXHAUSTED", "Failed to allocate"))
    lines = [ln for ln in text.strip().splitlines() if ln.strip()] or ["no output"]
    last = [ln for ln in lines if "Error" in ln][-1:] or lines[-1:]
    return {"task": task, "backend": backend, "n": n, "env_args": env_args or {},
            "error": "out of memory" if oom else re.sub(r",? ?(in function|/).*", "", last[0])[:200], "exit_code": p.returncode}


def largest(a):
    """Largest number of environments (multiple of 4096) that fits and runs, per task and backend.

    Tries already in the output file are reused, so an interrupted search continues."""
    out = Path(a.out or RESULTS / "max_envs.json")
    old = json.loads(out.read_text()) if out.exists() else {"tasks": {}}
    res = {"system": system_info(), "note": a.note, "full_device": FULL_DEVICE, "step": 4096, "tasks": old["tasks"]}
    for task in a.tasks.split(","):
        for backend in a.backends.split(","):
            row = res["tasks"].setdefault(task, {}).setdefault(backend, {"tries": []})
            tries = row["tries"]
            lo = max((t["n"] // 4096 for t in tries if not t.get("error")), default=0)
            hi = min((t["n"] // 4096 for t in tries if t.get("error")), default=64)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                r = spawn(task, backend, 4096 * mid, 1, physics=False, ticks=20, timeout=900)
                tries.append({"n": 4096 * mid, "error": r.get("error"), "memory_mb": r.get("memory_mb"),
                              "used_before_mb": r.get("gpu_used_before_mb"), "buffers": r.get("buffers")})
                print(task, backend, tries[-1], flush=True)
                lo, hi = (lo, mid) if "error" in r else (mid, hi)
                save_json(out, res)
            fits = max((t for t in tries if not t.get("error")), key=lambda t: t["n"])
            row.update({k: fits.get(k) for k in ("memory_mb", "used_before_mb", "buffers")}, largest=fits["n"])
            save_json(out, res)


def cold(a):
    """First start with an empty kernel cache: MuJoCo Warp compiles its CUDA kernels, MJX its program."""
    out = Path(a.out or RESULTS / "cold_start.json")
    res = {"system": system_info(), "note": a.note, "n": a.n, "tasks": {}}
    for task in a.tasks.split(","):
        row = res["tasks"][task] = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, backend, env in (("warp_empty_cache", "warp", {"WARP_CACHE_PATH": tmp}), ("warp_filled_cache", "warp", {"WARP_CACHE_PATH": tmp}),
                                       ("mjx", "mjx", {})):
                r = spawn(task, backend, a.n, 1, physics=False, extra_env=env)
                row[name] = {"start_and_compile_s": r["compile_s"]}
                print(task, name, row[name], flush=True)
        save_json(out, res)


def clock(a):
    """Append how far the usual timers run off the raw clock (see vlam/clock.py)."""
    out = Path(a.out or RESULTS / "clock.json")
    res = json.loads(out.read_text()) if out.exists() else {"timing_clock": "CLOCK_MONOTONIC_RAW", "measurements": []}
    res["measurements"].append({"when": a.note, "time": system_info()["time"], **drift(35.0)})
    save_json(out, res)
    print(res["measurements"][-1])


def line(r):
    if "error" in r:
        return f"{r['task']:12s} {r['backend']:5s} N={r['n']:6d}  {r['error']}"
    ph = f" physics {r['physics']['steps_per_s']['median']:>12,.0f}" if "physics" in r else ""
    mem = f" {r['memory_mb']:.0f} MB" if "memory_mb" in r else ""
    e = r["episodes"]
    return (f"{r['task']:12s} {r['backend']:5s} N={r['n']:6d} w={r['workers']} env {r['env']['steps_per_s']['median']:>12,.0f}"
            f" (sd {r['env']['steps_per_s']['std']:,.0f}){ph}{mem} compile {r['compile_s']} s success {e['success']}/{e['n']}"
            f" overflow {e['overflow']} load {r['load_before']}"
            + (f" {r['during']['gpu_temp_c']['mean']:.0f} C" if "gpu_temp_c" in r["during"] else ""))


class Store:
    """A result file that is written after every point and continued when it already exists."""

    def __init__(self, path, head):
        self.path = Path(path)
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {**head, "sessions": [], "points": []}
        self.res["sessions"].append({"note": head.get("note", ""), **system_info()})
        self.res["system"] = self.res["sessions"][0]

    def get(self, **key):
        """A finished point. A failed one does not count, so a continued run tries it again."""
        return next((p for p in self.res["points"] if "error" not in p and all(p.get(k) == v for k, v in key.items())), None)

    def add(self, r):
        self.res["points"].append(r)
        save_json(self.path, self.res)
        print(line(r), flush=True)
        return r


def heat(seconds):
    """Run the GPU at full load until its temperature settles, so that no point starts cold."""
    if seconds <= 0:
        return
    from vlam.scale import make_env

    t0, log = now(), []
    with make_env("drawer", "warp", 8192, ranges="full", track="off") as env:
        env.reset()
        while now() - t0 < seconds:
            t = now()
            while now() - t < 15:
                env.run(20)
                env.sync()
            log.append(float(gpu_query("temperature.gpu")[0]))
            if len(log) >= 6 and max(log[-5:]) - min(log[-5:]) <= 1:
                break
    print(f"warm-up: {now() - t0:.0f} s, GPU at {log[-1]:.0f} C", flush=True)


def tune(a):
    """CPU pool. First the number of workers at 64 environments each, then, for the two fastest
    worker counts, the number of environments per worker."""
    st = Store(a.out or RESULTS / "cpu_tuning.json", {"note": a.note})

    def measure(task, w, per, stage):
        r = st.get(task=task, workers=w, per_worker=per)
        if r is None:
            r = spawn(task, "cpu", w * per, a.repeats, workers=w, physics=False)
            r = st.add({**r, "per_worker": per, "stage": stage, "repeats": a.repeats})
        return r["env"]["steps_per_s"]["median"]

    for task in a.tasks.split(","):
        speed = {w: measure(task, w, 64, "workers") for w in (int(x) for x in a.worker_list.split(","))}
        for w in sorted(speed, key=speed.get)[-2:]:
            for per in (int(x) for x in a.per_worker.split(",")):
                measure(task, w, per, "batch")


def sweep(a):
    """All points in one shuffled order, so that slow drifts (temperature, clocks) do not favour a
    backend, a task or a batch size."""
    st = Store(a.out or RESULTS / "scaling.json", {"note": a.note, "option": S.NOMINAL_OPTION})
    todo = []
    for task in a.tasks.split(","):
        for backend in a.backends.split(","):
            for n in (GRID[backend] if not a.sizes else [int(x) for x in a.sizes.split(",")]):
                if n <= min(a.max_n, MAX_N.get((task, backend), 10 ** 9)) and st.get(task=task, backend=backend, n=n) is None:
                    todo.append((task, backend, n))
    random.Random(0).shuffle(todo)
    if any(b != "cpu" for _, b, _ in todo):
        heat(a.heat)
    for k, (task, backend, n) in enumerate(todo):
        key = n in KEY_N[backend] or (task, backend) == ("drawer", "mjx")    # MJX is close to the CPU pool there
        reps = a.repeats if key else min(a.repeats, 3)
        r = spawn(task, backend, n, reps, workers=min(n, a.workers), env_args=json.loads(a.env_args),
                  physics=n <= PHYSICS_MAX_N[backend])
        st.add({**r, "repeats": reps, "order": len(st.res["points"])})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("tune", "sweep", "largest", "cold", "clock", "point"))
    ap.add_argument("--task", default="drawer")
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--backend", default="warp")
    ap.add_argument("--backends", default="cpu,warp,mjx")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--worker-list", default="1,4,8,12")
    ap.add_argument("--per-worker", default="16,32,128,256")
    ap.add_argument("--env-args", default="{}", help="JSON keyword arguments for make_env")
    ap.add_argument("--ticks", type=int, default=0)
    ap.add_argument("--ranges", default="full")
    ap.add_argument("--heat", type=float, default=0, help="seconds (at most) of GPU load before the first point")
    ap.add_argument("--physics", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.mode == "point":
        print(MARK + json.dumps(point(a)), flush=True)
    elif a.mode == "tune":
        tune(a)
    elif a.mode == "largest":
        largest(a)
    elif a.mode == "cold":
        cold(a)
    elif a.mode == "clock":
        clock(a)
    else:
        sweep(a)


if __name__ == "__main__":
    main()
