"""Do MuJoCo Warp and MJX reproduce C MuJoCo on the three contact tasks?

For every task and backend this compares, against C MuJoCo in float64 with the same model options:

* same state:     contacts, penetration and object accelerations computed from identical states, taken along C episodes
* short horizon:  state error after 1, 5 and 25 control ticks (10, 50, 250 physics steps) from
                  those states with identical actuator commands
* episodes:       success of the scripted controller on the same seeded episodes, with Wilson
                  intervals and paired disagreements
* energy:         a resting tower and a 5 cm drop of the three blocks, 5 s

A second C MuJoCo run with object positions moved by 1e-7 m (one float32 rounding error) is the
reference for how much episodes differ from rounding alone.

    python scripts/gpu_scale/correctness.py --episodes 256
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from vlam.clock import now
from vlam.contact import control as C
from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale import params as P
from vlam.scale.api import OVERFLOW, SOLVER_LIMIT, UNSTABLE
from vlam.scale.stats import RESULTS, newcombe, rate, save_json, system_info

HORIZONS = (1, 5, 25)


def variants(names):
    v = {"cpu": ("cpu", {}), "warp": ("warp", {}), "warp_gjk": ("warp", {"disable": ()}),
         "mjx": ("mjx", {}), "mjx_euler": ("mjx", {"option": {"integrator": "euler"}}),
         "cpu_euler": ("cpu", {"option": {"integrator": "euler"}})}
    return {n: v[n] for n in names}


def make(task, name, n, **kw):
    backend, extra = variants([name])[name]
    if backend == "cpu":
        kw["workers"] = kw.pop("workers", 4)
    else:
        kw.pop("workers", None)
    return make_env(task, backend, n, **{**kw, **extra})


def split_error(tm, qa, qb):
    """Largest arm joint error (rad) and object position error (m), per environment."""
    arm = np.abs(qa[:, :7] - qb[:, :7]).max(axis=1)
    if tm.task == "stack3":
        o = [a + k for a in tm.obj_qadr for k in range(3)]
        obj = np.abs(qa[:, o] - qb[:, o]).max(axis=1)
    elif tm.task == "drawer":
        obj = np.abs(qa[:, tm.obj_qadr] - qb[:, tm.obj_qadr]).max(axis=1)
    else:
        obj = np.zeros(len(qa))
    return arm, obj


def record_reference(task, ranges, seed, n, every, workers):
    """States, actuator commands and later states along C MuJoCo episodes."""
    env = make(task, "cpu", n, ranges=ranges, seed=seed, auto_reset=False, track="off", workers=0)
    env.reset()
    states, ctrls = [env.get_state()], []
    for _ in range(env.tm.ticks):
        env.step()
        states.append(env.get_state())
        ctrls.append(np.stack([d.ctrl for d in env._shard.data]).copy())
    starts = list(range(every, env.tm.ticks - max(HORIZONS), every))
    return env, states, ctrls, starts


def pct(x):
    x = np.asarray(x, dtype=float)
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def short_horizon(task, names, ranges, seed, n, every, workers):
    ref, states, ctrls, starts = record_reference(task, ranges, seed, n, every, workers)
    out = {"envs": n, "start_ticks": starts, "samples": n * len(starts), "ranges": ranges, "backends": {}}
    ref.set_state(states[0]["qpos"], states[0]["qvel"])
    ref_contacts, ref_acc = {}, {}
    for s in starts:
        ref.set_state(states[s]["qpos"], states[s]["qvel"], ctrl=ctrls[s])
        ref_contacts[s] = ref.contacts()
        ref_acc[s] = ref.get_state()["qacc"][:, ref.tm.obj_dofs]
    for name in names:
        # C MuJoCo itself is included: restarted from the recorded state it shows the floor of the test.
        env = make(task, name, n, ranges=ranges, seed=seed, auto_reset=False, track="off", workers=0)
        env.reset()
        err = {h: ([], []) for h in HORIZONS}
        dn, dd, n_c, touching = [], [], [], 0
        acc = []
        for s in starts:
            st = states[s]
            env.set_state(st["qpos"], st["qvel"], st["warmstart"], ctrl=ctrls[s])
            acc.extend(np.abs(env.get_state()["qacc"][:, env.tm.obj_dofs] - ref_acc[s]).max(axis=1) if len(env.tm.obj_dofs) else [])
            for (ga, da), (_, db) in zip(ref_contacts[s], env.contacts()):
                pa, pb = da[da < 0], db[db < 0]
                if len(pa) or len(pb):
                    touching += 1
                    n_c.append(len(pa))
                    dn.append(len(pb) - len(pa))
                    dd.append(abs(min(pa.min(initial=0), 0) - min(pb.min(initial=0), 0)))
            for k in range(max(HORIZONS)):
                env.step_ctrl(ctrls[s + k])
                if k + 1 in HORIZONS:
                    a, o = split_error(env.tm, env.get_state()["qpos"], states[s + k + 1]["qpos"])
                    err[k + 1][0].extend(a)
                    err[k + 1][1].extend(o)
        dn = np.asarray(dn)
        out["backends"][name] = {
            "arm_error_rad": {str(h): pct(err[h][0]) for h in HORIZONS},
            "object_error_mm": {str(h): pct(1e3 * np.asarray(err[h][1])) for h in HORIZONS},
            "object_acceleration_error": {**pct(acc), "share_above_1": float(np.mean(np.asarray(acc) > 1.0))} if acc else None,
            "same_state_contacts": {
                "states_in_contact": touching, "mean_contacts_cpu": float(np.mean(n_c)) if n_c else 0.0,
                "mean_count_difference": float(dn.mean()) if len(dn) else 0.0,
                "states_with_equal_count": int((dn == 0).sum()),
                "states_where_only_one_reports_contact": int(sum(1 for a, b in zip(n_c, dn) if (a == 0) != (a + b == 0))),
                "deepest_penetration_difference_mm": pct(1e3 * np.asarray(dd)) if dd else None}}
        env.close()
    return out


def summarize(r):
    f = r["flags"]
    return {"success": rate(r["success"].sum(), len(f)), "unstable": int((f & UNSTABLE > 0).sum()),
            "overflow": int((f & OVERFLOW > 0).sum()), "solver_limit": int((f & SOLVER_LIMIT > 0).sum()),
            "pen_max_mm": pct(1e3 * r["pen_max"]), "ncon_max": int(r["ncon_max"].max()),
            "ncon_max_mean": float(r["ncon_max"].mean()), "nefc_max": int(r["nefc_max"].max())}


def paired(a, b):
    n = len(a["success"])
    x, y = a["success"].astype(bool), b["success"].astype(bool)
    lo, hi = newcombe(int(y.sum()), n, int(x.sum()), n)
    return {"disagree": int((x != y).sum()), "only_cpu": int((x & ~y).sum()), "only_other": int((~x & y).sum()),
            "rate_difference": round(float(y.mean() - x.mean()), 4), "difference_ci": [round(lo, 4), round(hi, 4)],
            "median_abs_measure_mm": [float(1e3 * np.median(np.abs(a[m] - b[m]))) for m in ("m0", "m1", "m2")]}


def episodes(task, names, ranges, seed, n, workers):
    out, ref = {}, {}
    for name in names:
        with make(task, name, n, ranges=ranges, seed=seed, track="step", workers=workers) as env:
            t = now()
            r = env.run_episodes(n)
            out[name] = {**summarize(r), "wall_s": round(now() - t, 1)}
            ref[name] = r
            base = "cpu_euler" if name == "mjx_euler" else "cpu"
            if name not in ("cpu", "cpu_euler"):
                out[name]["vs_" + base] = paired(ref[base], r)
        print(f"  {task} {ranges} {name}: {out[name]['success']}", flush=True)
    # rounding-level perturbation of the same C MuJoCo episodes
    p = P.sample(np, task, seed, np.arange(n), P.get_ranges(ranges))
    p[:, P.LAYOUT] += 1e-7
    with make(task, "cpu", n, ranges=ranges, seed=seed, track="step", auto_reset=False, workers=workers) as env:
        env.reset(params=p)
        env.run(env.tm.ticks)
        r = env.drain()
        out["cpu_perturbed"] = {**summarize(r), "vs_cpu": paired(ref["cpu"], r)}
    return out


def block_energy(tm, qpos, qvel):
    """Potential + kinetic energy (mJ) of the blocks, per environment."""
    m, e = tm.model, 0.0
    for b, a, v in zip(tm.obj_bodies, tm.obj_qadr, tm.obj_dadr):
        mass, inertia = m.body_mass[b], m.body_inertia[b]
        e = e + mass * 9.81 * qpos[:, a + 2] + 0.5 * mass * (qvel[:, v:v + 3] ** 2).sum(1)
        e = e + 0.5 * (inertia * qvel[:, v + 3:v + 6] ** 2).sum(1)
    return 1e3 * e


def energy(names, workers):
    """Passive blocks: a resting tower, and three blocks dropped 5 cm onto the floor."""
    out = {}
    for name in names:
        env = make("stack3", name, 2, auto_reset=False, track="step", workers=0, max_ticks=10 ** 6)
        env.reset(params=np.repeat(P.nominal_params("stack3"), 2, axis=0))
        tm = env.tm
        q = np.tile(tm.home["qpos"], (2, 1))
        for i, a in enumerate(tm.obj_qadr):
            q[0, a:a + 7] = [0.55, 0.0, S.BLOCK_HALF * (2 * i + 1), 1, 0, 0, 0]
            q[1, a:a + 7] = [0.55, -0.15 + 0.15 * i, S.BLOCK_HALF + 0.05, 1, 0, 0, 0]
        env.set_state(q, np.zeros((2, tm.model.nv)))
        ctrl = np.tile(np.concatenate([tm.home["qpos"][:7] + tm.home["bias"] / np.asarray(C.ARM_KP), [C.GRIP_OPEN]]), (2, 1))
        e = [block_energy(tm, *(env.get_state()[k].astype(float) for k in ("qpos", "qvel")))]
        for _ in range(250):
            env.step_ctrl(ctrl)
            st = env.get_state()
            e.append(block_energy(tm, st["qpos"].astype(float), st["qvel"].astype(float)))
        e = np.asarray(e)
        st = env.get_state()
        top = st["qpos"][0, tm.obj_qadr[2]:tm.obj_qadr[2] + 3]
        speed = np.abs(st["qvel"][:, 9:]).max(axis=1)
        out[name] = {k: {"start_mJ": float(e[0, i]), "end_mJ": float(e[-1, i]),
                         "largest_rise_mJ": float((e[:, i] - np.minimum.accumulate(e[:, i])).max()),
                         "final_speed": float(speed[i]), "curve_mJ": np.round(e[::5, i], 4).tolist()}
                     for i, k in enumerate(("tower", "drop"))}
        out[name]["tower"]["top_shift_mm"] = float(1e3 * np.hypot(top[0] - 0.55, top[1]))
        out[name]["tower"]["top_sink_mm"] = float(1e3 * (5 * S.BLOCK_HALF - top[2]))
        env.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--backends", default="cpu,warp,warp_gjk,mjx")
    ap.add_argument("--horizon-envs", type=int, default=32)
    ap.add_argument("--every", type=int, default=20, help="ticks between start states")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(RESULTS / "correctness.json"))
    a = ap.parse_args()
    names = a.backends.split(",")
    # Written after every part; a file made with the same arguments is continued.
    args = {k: v for k, v in vars(a).items() if k != "out"}
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {
        "system": system_info(), "args": args, "option": S.NOMINAL_OPTION, "mujoco": mujoco.__version__,
        "short_horizon": {}, "episodes": {}}
    if res["args"] != args:
        raise SystemExit(f"{a.out} was made with {res['args']}")
    if "energy" not in res:
        print("energy", flush=True)
        res["energy"] = energy(names, a.workers)
        save_json(a.out, res)
    for task in a.tasks.split(","):
        if task not in res["short_horizon"]:
            print(task, "short horizon", flush=True)
            res["short_horizon"][task] = short_horizon(task, names, "full", a.seed, a.horizon_envs, a.every, a.workers)
            save_json(a.out, res)
        done = res["episodes"].setdefault(task, {})
        for r in ("nominal", "full", "wide"):
            if r not in done:
                done[r] = episodes(task, names, r, a.seed, a.episodes, a.workers)
                save_json(a.out, res)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
