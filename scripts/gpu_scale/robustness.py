"""Robustness map of the scripted controllers: the same randomized episodes on the GPU and in C MuJoCo.

Every episode draws friction, mass, damping, drawer friction loss, actuator gain, peg clearance,
pose error and object layout from the "wide" ranges (``vlam.scale.params.WIDE``). The GPU
(MuJoCo Warp) and the C MuJoCo worker pool run the *same* episodes, so the result holds

* success against each parameter and against pairs of parameters, with Wilson intervals
* wall time for identical work, start-up and compilation included and excluded
* every GPU failure checked in C MuJoCo, the per-episode disagreements, and the largest
  difference in success rate that the paired sample does not rule out
* for the disagreements: how often C MuJoCo itself changes its answer when the object is moved by
  1e-7 to 1e-5 m, compared with episodes on which the backends agree

    python scripts/gpu_scale/robustness.py run --episodes 24576 --n 4096 --workers 12
    python scripts/gpu_scale/robustness.py analyze        # from the stored episodes, no simulation

``run`` stores one compressed record per episode (results/gpu_scale/robustness_<task>.npz).
Parameters are not stored: they are a pure function of the seed and the episode id.
"""

import argparse
import json

import numpy as np

from benchmark import heat

from vlam.clock import now
from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale import params as P
from vlam.scale.api import OVERFLOW, UNSTABLE
from vlam.scale.stats import RESULTS, disk_guard, newcombe, rate, save_json, system_info

SEED = 2026
BINS = 12
PARAMS = {"peg_in_hole": ("friction", "damping", "gain", "clearance", "err_x", "err_y", "err"),
          "stack3": ("friction", "mass", "damping", "gain", "err_x", "err_y", "err", "yaw"),
          "drawer": ("friction", "mass", "damping", "gain", "frictionloss", "err_x", "err_y", "err")}
PAIRS = {"peg_in_hole": (("err", "clearance"), ("gain", "friction"), ("err_x", "err_y")),
         "stack3": (("friction", "mass"), ("gain", "mass"), ("err_x", "err_y")),
         "drawer": (("frictionloss", "friction"), ("frictionloss", "gain"), ("err_x", "err_y"))}
SCALE = {"clearance": 1e3, "err_x": 1e3, "err_y": 1e3, "err": 1e3, "yaw": 180 / np.pi, "frictionloss": 2.0}
UNIT = {"clearance": "mm per side", "err_x": "mm", "err_y": "mm", "err": "mm", "yaw": "deg", "frictionloss": "N"}


def columns(task, p):
    """Named, unit-converted parameter columns. ``err`` is the length of the pose error,
    ``yaw`` the largest block rotation."""
    c = {k: p[:, i] for i, k in enumerate(P.NAMES)}
    c["err"] = np.hypot(p[:, P.ERR_X], p[:, P.ERR_Y])
    if task == "stack3":
        c["yaw"] = np.abs(p[:, P.LAYOUT + 6:P.LAYOUT + 9]).max(axis=1)
    return {k: c[k] * SCALE.get(k, 1.0) for k in PARAMS[task]}


def timed_run(task, backend, n_env, episodes, **kw):
    disk_guard()
    t0 = now()
    with make_env(task, backend, n_env, ranges="wide", seed=SEED, track="off", **kw) as env:
        env.reset()
        env.run(1)
        env.sync()
        t1 = now()
        r = env.run_episodes(episodes)
        t2 = now()
        steps = episodes * env.tm.ticks * env.tm.n_sub
    return r, {"envs": n_env, "episodes": episodes, "physics_steps": steps, "start_and_compile_s": round(t1 - t0, 2),
               "episodes_s": round(t2 - t1, 2), "total_s": round(t2 - t0, 2), "steps_per_s": round(steps / (t2 - t1))}


def fastest_pool(task, most):
    """(workers, environments) of the fastest C MuJoCo pool of the tuning run, up to ``most`` workers."""
    path = RESULTS / "cpu_tuning.json"
    pts = json.loads(path.read_text())["points"] if path.exists() else []
    pts = [p for p in pts if p["task"] == task and "error" not in p and p["workers"] <= most]
    if not pts:
        return most, 64 * most
    p = max(pts, key=lambda p: p["env"]["steps_per_s"]["median"])
    return p["workers"], p["n"]


def bistability(task, ids, workers, replicas=16):
    """Fraction of C MuJoCo replicas, moved by 1e-7..1e-5 m, that disagree with the unmoved run."""
    ids = np.asarray(ids)
    if len(ids) == 0:
        return np.zeros(0)
    base = P.sample(np, task, SEED, ids, P.WIDE)
    rng = np.random.default_rng(0)
    p = np.repeat(base, replicas + 1, axis=0)
    size = 10.0 ** rng.uniform(-7, -5, (len(p), 1))
    move = size * rng.choice([-1.0, 1.0], (len(p), 2))
    move[::replicas + 1] = 0.0
    p[:, P.LAYOUT:P.LAYOUT + 2] += move
    with make_env(task, "cpu", len(p), ranges="wide", seed=SEED, track="off", workers=workers, auto_reset=False) as env:
        env.reset(params=p)
        env.run(env.tm.ticks)
        ok = env.drain()["success"].reshape(len(ids), replicas + 1).astype(bool)
    return (ok[:, 1:] != ok[:, :1]).mean(axis=1)


def replay_exact(task, ids, workers):
    """C MuJoCo on the float32 parameters the GPU used, for the given episodes."""
    p = P.sample(np, task, SEED, ids, P.WIDE).astype(np.float32).astype(float)
    with make_env(task, "cpu", len(p), ranges="wide", seed=SEED, track="step", workers=workers, auto_reset=False) as env:
        env.reset(params=p)
        env.run(env.tm.ticks)
        return env.drain()


def run(a):
    path = RESULTS / "robustness_runs.json"
    res = json.loads(path.read_text()) if path.exists() else {"tasks": {}}
    if "system" not in res:
        res.update({"system": system_info(), "seed": SEED, "note": a.note})
    for task in a.tasks.split(","):
        if res["tasks"].get(task, {}).get("warp", {}).get("episodes") == a.episodes:
            continue        # finished in an earlier session
        heat(a.heat)
        gpu, tg = timed_run(task, "warp", a.n, a.episodes)
        print(task, "warp", tg, flush=True)
        w, n_cpu = (a.workers, a.cpu_envs) if a.cpu_envs else fastest_pool(task, a.workers)
        cpu, tc = timed_run(task, "cpu", n_cpu, a.episodes, workers=w)
        tc["workers"] = w
        print(task, "cpu", tc, flush=True)
        np.savez_compressed(RESULTS / f"robustness_{task}.npz", gpu_success=np.packbits(gpu["success"].astype(bool)),
                            cpu_success=np.packbits(cpu["success"].astype(bool)), gpu_flags=gpu["flags"].astype(np.uint8),
                            cpu_flags=cpu["flags"].astype(np.uint8),
                            gpu_measures=(1e6 * np.stack([gpu[k] for k in ("m0", "m1", "m2")], 1)).round().clip(-2e9, 2e9).astype(np.int32))
        x, y = gpu["success"].astype(bool), cpu["success"].astype(bool)
        rng = np.random.default_rng(1)
        flips = np.flatnonzero(x != y)
        agree = np.flatnonzero(x == y)
        pick = rng.permutation(flips)[:a.flip_sample]
        ctrl = rng.permutation(agree)[:len(pick)]
        fails = rng.permutation(np.flatnonzero(~x))[:a.replay]
        out = {"warp": tg, "cpu": tc, "flips_examined": len(pick)}
        if len(pick):
            bf, bc = bistability(task, pick, a.workers), bistability(task, ctrl, a.workers)
            out["replicas"] = {"per_episode": 16, "moved_by_m": [1e-7, 1e-5],
                               "flipped_episodes_that_also_change_in_c": int((bf > 0).sum()),
                               "agreeing_episodes_that_change_in_c": int((bc > 0).sum()), "episodes_each": len(pick)}
        if len(fails):
            r = replay_exact(task, fails, a.workers)
            g = np.stack([gpu[k][fails] for k in ("m0", "m1", "m2")], 1)
            c = np.stack([r[k] for k in ("m0", "m1", "m2")], 1)
            same = ~r["success"].astype(bool)
            out["failure_replay"] = {"sampled": len(fails), "fail_in_c_too": rate(same.sum(), len(fails)),
                                     "final_measure_difference_mm": {q: float(np.percentile(1e3 * np.abs(g - c).max(1)[same], v))
                                                                     for q, v in (("median", 50), ("p90", 90))},
                                     "c_unstable": int((r["flags"] & UNSTABLE > 0).sum())}
        res["tasks"][task] = out
        res["system_after"] = system_info()
        save_json(path, res)
        print(json.dumps({k: out[k] for k in out if k not in ("warp", "cpu")}), flush=True)


def load(task):
    z = np.load(RESULTS / f"robustness_{task}.npz")
    n = len(z["gpu_flags"])
    bits = {k: np.unpackbits(z[k])[:n].astype(bool) for k in ("gpu_success", "cpu_success")}
    return {**{k: z[k] for k in ("gpu_flags", "cpu_flags", "gpu_measures")}, **bits, "n": n}


def edges(x, bins=BINS):
    return np.linspace(x.min(), x.max(), bins + 1)


def digitize(x, e):
    return np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)


def analyze(a):
    runs = json.loads((RESULTS / "robustness_runs.json").read_text())
    res = {"seed": SEED, "ranges": {k: v for k, v in vars(P.WIDE).items()}, "bins": BINS, "tasks": {}}
    for task in runs["tasks"]:
        z = load(task)
        n, x, y = z["n"], z["gpu_success"], z["cpu_success"]
        cols = columns(task, P.sample(np, task, SEED, np.arange(n), P.WIDE))
        only_g, only_c = int((x & ~y).sum()), int((~x & y).sum())
        d = (only_g - only_c) / n
        half = 1.96 * np.sqrt(max(only_g + only_c - (only_g - only_c) ** 2 / n, 0.0)) / n
        # with no or few disagreements the normal interval collapses: use the rule of three as a floor
        half = max(half, 3.0 / n)
        lo, hi = newcombe(int(x.sum()), n, int(y.sum()), n)
        w, c = runs["tasks"][task]["warp"], runs["tasks"][task]["cpu"]
        row = {"episodes": n, "gpu": rate(x.sum(), n), "cpu": rate(y.sum(), n),
               "gpu_overflow": int((z["gpu_flags"] & OVERFLOW > 0).sum()), "gpu_unstable": int((z["gpu_flags"] & UNSTABLE > 0).sum()),
               "cpu_unstable": int((z["cpu_flags"] & UNSTABLE > 0).sum()),
               "agreement": {"flips": only_g + only_c, "only_gpu_succeeds": only_g, "only_cpu_succeeds": only_c,
                             "flip_rate": rate(only_g + only_c, n), "difference": round(d, 6),
                             "paired_ci": [round(d - half, 6), round(d + half, 6)],
                             "largest_difference_not_ruled_out": round(max(abs(d - half), abs(d + half)), 6),
                             "unpaired_ci": [round(lo, 5), round(hi, 5)]},
               "gpu_failures": int((~x).sum()), "gpu_failures_that_fail_in_c": rate((~x & ~y).sum(), max((~x).sum(), 1)),
               "speedup_episodes_only": round(c["episodes_s"] / w["episodes_s"], 2),
               "speedup_with_start_up": round(c["total_s"] / w["total_s"], 2), "curves": {}, "maps": {}}
        for k, v in cols.items():
            e = edges(v)
            b = digitize(v, e)
            pts = [rate(x[b == i].sum(), int((b == i).sum())) for i in range(BINS)]
            row["curves"][k] = {"unit": UNIT.get(k, "x nominal"), "edges": np.round(e, 4).tolist(), "gpu": pts,
                                "cpu_rate": [round(float(y[b == i].mean()), 4) for i in range(BINS)],
                                "span": round(max(q["rate"] for q in pts) - min(q["rate"] for q in pts), 4)}
        for u, v in PAIRS[task]:
            eu, ev = edges(cols[u], 10), edges(cols[v], 10)
            bu, bv = digitize(cols[u], eu), digitize(cols[v], ev)
            cnt, k = np.zeros((10, 10), int), np.zeros((10, 10), int)
            np.add.at(cnt, (bv, bu), 1)
            np.add.at(k, (bv, bu), x)
            cells = [[rate(k[i, j], cnt[i, j]) if cnt[i, j] else None for j in range(10)] for i in range(10)]
            row["maps"][f"{u}:{v}"] = {"x": u, "y": v, "x_edges": np.round(eu, 4).tolist(), "y_edges": np.round(ev, 4).tolist(),
                                       "n": cnt.tolist(), "k": k.tolist(),
                                       "largest_ci_half_width": round(max((q["hi"] - q["lo"]) / 2 for r in cells for q in r if q), 4)}
        res["tasks"][task] = row
        print(task, row["gpu"], row["agreement"], "speedup", row["speedup_episodes_only"], row["speedup_with_start_up"])
        print("   spans", {k: v["span"] for k, v in row["curves"].items()})
    save_json(RESULTS / "robustness.json", res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "analyze"))
    ap.add_argument("--episodes", type=int, default=24576)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cpu-envs", type=int, default=0, help="0: the fastest pool of cpu_tuning.json")
    ap.add_argument("--flip-sample", type=int, default=256)
    ap.add_argument("--replay", type=int, default=512)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--note", default="")
    ap.add_argument("--heat", type=float, default=0, help="seconds (at most) of GPU load before each task")
    a = ap.parse_args()
    if a.mode == "run":
        run(a)
    analyze(a)


if __name__ == "__main__":
    main()
