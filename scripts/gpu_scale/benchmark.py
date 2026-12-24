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
    python scripts/gpu_scale/benchmark.py point --task drawer --backend warp --n 2048
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

from vlam.contact import scenes as S
from vlam.scale.stats import RESULTS, gpu_query, save_json, spread, system_info

MARK = "@@RESULT "
GRID = {"warp": (1, 4, 16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
                 98304, 131072, 163840),
        "mjx": (1, 16, 64, 256, 1024, 2048, 4096), "cpu": (1, 4, 12, 48, 192, 768, 3072)}
PHYSICS_MAX_N = 32768   # the recorded command table of the physics-only workload also takes device memory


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
    t0 = time.perf_counter()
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
    t_build = time.perf_counter() - t0
    ticks = a.ticks or env.tm.ticks
    t = time.perf_counter()
    env.run(ticks)          # compiles and warms up; also runs one full reset
    env.sync()
    t_first = time.perf_counter() - t
    sampler = Sampler(gpu)
    sampler.start()
    runs = {"env": []}
    for _ in range(a.repeats):
        t = time.perf_counter()
        env.run(ticks)
        env.sync()
        runs["env"].append(time.perf_counter() - t)
    after = used_mb() if gpu else None
    rec = env.drain()
    out = {"task": a.task, "backend": a.backend, "n": a.n, "ticks": ticks, "n_sub": env.tm.n_sub,
           "env_args": json.loads(a.env_args), "workers": getattr(env, "workers", None)}
    if a.physics:
        runs["physics"] = []
        env.reset()
        table = env.record_ctrl(ticks)
        for k in range(a.repeats + 1):
            env.reset()
            env.sync()
            t = time.perf_counter()
            env.run_physics(table)
            env.sync()
            if k:
                runs["physics"].append(time.perf_counter() - t)
    steps = a.n * ticks * env.tm.n_sub
    for k, walls in runs.items():
        out[k] = {"wall_s": [round(w, 5) for w in walls], "steps_per_s": spread([steps / w for w in walls])}
        out[k]["control_steps_per_s"] = out[k]["steps_per_s"]["median"] / env.tm.n_sub
        out[k]["real_time_factor"] = out[k]["steps_per_s"]["median"] * env.tm.dt
    out["start_s"], out["first_run_s"] = round(t_build, 2), round(t_first, 2)
    out["compile_s"] = round(t_build + t_first - out["env"]["wall_s"][0], 2)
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


def spawn(task, backend, n, repeats, workers=0, env_args=None, physics=True, ticks=0, timeout=3600, ranges="full"):
    """Run one point in a fresh process; a failure (for example out of memory) is a result too."""
    cmd = [sys.executable, os.path.abspath(__file__), "point", "--task", task, "--backend", backend, "--n", str(n),
           "--repeats", str(repeats), "--workers", str(workers), "--env-args", json.dumps(env_args or {}),
           "--ticks", str(ticks), "--ranges", ranges] + (["--physics"] if physics else [])
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"task": task, "backend": backend, "n": n, "error": f"timeout after {timeout} s"}
    for line in p.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    text = p.stderr + p.stdout
    oom = any(w in text for w in ("out of memory", "RESOURCE_EXHAUSTED", "Failed to allocate"))
    last = [ln for ln in text.strip().splitlines() if ln.strip()][-1:] or ["no output"]
    return {"task": task, "backend": backend, "n": n, "env_args": env_args or {},
            "error": "out of memory" if oom else os.path.basename(last[0])[:200], "exit_code": p.returncode}


def line(r):
    if "error" in r:
        return f"{r['task']:12s} {r['backend']:5s} N={r['n']:6d}  {r['error']}"
    ph = f" physics {r['physics']['steps_per_s']['median']:>12,.0f}" if "physics" in r else ""
    mem = f" {r['memory_mb']:.0f} MB" if "memory_mb" in r else ""
    e = r["episodes"]
    return (f"{r['task']:12s} {r['backend']:5s} N={r['n']:6d} w={r['workers']} env {r['env']['steps_per_s']['median']:>12,.0f}"
            f" (sd {r['env']['steps_per_s']['std']:,.0f}){ph}{mem} compile {r['compile_s']} s success {e['success']}/{e['n']}"
            f" overflow {e['overflow']} load {r['load_before']}")


def tune(a):
    """CPU pool: worker count and environments per worker."""
    res = {"system": system_info(), "repeats": a.repeats, "note": a.note, "points": []}
    for task in a.tasks.split(","):
        for w in (int(x) for x in a.worker_list.split(",")):
            for per in (int(x) for x in a.per_worker.split(",")):
                r = spawn(task, "cpu", w * per, a.repeats, workers=w, physics=True)
                r["per_worker"] = per
                res["points"].append(r)
                print(line(r), flush=True)
                save_json(a.out or RESULTS / "cpu_tuning.json", res)
    res["system_after"] = system_info()
    save_json(a.out or RESULTS / "cpu_tuning.json", res)


def sweep(a):
    out = a.out or RESULTS / "scaling.json"
    res = {"system": system_info(), "repeats": a.repeats, "note": a.note, "option": S.NOMINAL_OPTION, "points": []}
    for task in a.tasks.split(","):
        for backend in a.backends.split(","):
            for n in (GRID[backend] if not a.sizes else [int(x) for x in a.sizes.split(",")]):
                if n > a.max_n:
                    continue
                r = spawn(task, backend, n, a.repeats, workers=min(n, a.workers), env_args=json.loads(a.env_args),
                          physics=n <= PHYSICS_MAX_N)
                res["points"].append(r)
                print(line(r), flush=True)
                save_json(out, res)
                if r.get("error") == "out of memory":
                    break
    res["system_after"] = system_info()
    save_json(out, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("tune", "sweep", "point"))
    ap.add_argument("--task", default="drawer")
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--backend", default="warp")
    ap.add_argument("--backends", default="cpu,warp,mjx")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--worker-list", default="1,2,4,6,8,10,12")
    ap.add_argument("--per-worker", default="1,8,32,128")
    ap.add_argument("--env-args", default="{}", help="JSON keyword arguments for make_env")
    ap.add_argument("--ticks", type=int, default=0)
    ap.add_argument("--ranges", default="full")
    ap.add_argument("--physics", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.mode == "point":
        print(MARK + json.dumps(point(a)), flush=True)
    elif a.mode == "tune":
        tune(a)
    else:
        sweep(a)


if __name__ == "__main__":
    main()
