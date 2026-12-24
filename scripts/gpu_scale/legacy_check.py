"""How the batched CPU backend relates to the single-environment suite (contact/env.py).

1. Success under "full" randomization, on large samples: the suite's own episodes for every way
   of applying the mass multiplier (paired, same seeds) and without its timestep jitter, the
   batched environment, and the batched environment's episodes replayed one by one in ContactEnv.
2. Where the CPU speed comes from: a ladder from ContactEnv to the batched backend in a single
   process, one change at a time, with the state difference against the first rung.

    python scripts/gpu_scale/legacy_check.py --episodes 2048 --workers 4
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from vlam.contact.dr import MASS_MODES, DRConfig
from vlam.contact.env import ContactEnv
from vlam.scale import make_env
from vlam.scale import params as P
from vlam.scale.stats import RESULTS, rate, save_json, spread, system_info


def draw_of(task, p):
    """The ContactEnv draw equivalent to a parameter row (no pose error, nominal clearance)."""
    lay = p[P.LAYOUT:]
    d = {"task": task, "config": "batched", "timestep": 1.0, "actuator_gain": float(p[P.GAIN]),
         **{k: float(p[i]) for i, k in enumerate(("friction", "mass", "damping", "frictionloss"))}}
    if task == "stack3":
        return {**d, "block_xy": lay[:6].reshape(3, 2).tolist(), "block_yaw": lay[6:9].tolist()}
    return {**d, ("hole_xy" if task == "peg_in_hole" else "frame_xy"): lay[:2].tolist()}


def _legacy(job):
    task, cfg, seeds, draws = job
    env = ContactEnv(task, dr=cfg, track_contacts=False)
    out = []
    for i, s in enumerate(seeds):
        r = env.rollout(int(s), draw=None if draws is None else draws[i])
        out.append((bool(r["success"]), bool(r["unstable"])))
    return out


def legacy(task, cfg, n, workers, seed0=10000, draws=None):
    """(success, unstable) arrays of n single-environment episodes."""
    parts = np.array_split(np.arange(n), workers * 4)
    jobs = [(task, cfg, seed0 + i, None if draws is None else [draws[k] for k in i]) for i in parts]
    with mp.get_context("spawn").Pool(workers) as pool:
        return np.array([x for part in pool.map(_legacy, jobs) for x in part]).T


def ztest(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return round(float((k1 / n1 - k2 / n2) / se), 2) if se else 0.0


def success_study(task, n, workers, seed=100, small=256):
    """Suite seeds 10000+, one run per mass mode on the same seeds; batched seed 100, episodes
    0..n-1, whose first 256 are the episodes of correctness.py, also replayed in ContactEnv."""
    full = DRConfig.full()
    res, base = {"mass_modes": {}}, None
    for mode in MASS_MODES:
        ok, bad = legacy(task, dataclasses.replace(full, mass_mode=mode), n, workers)
        base = (ok, bad) if base is None else base
        res["mass_modes"][mode] = {
            **rate(ok.sum(), n), "unstable": int(bad.sum()), "failed_and_unstable": int((~ok & bad).sum()),
            "first_50_seeds": rate(ok[:50].sum(), 50), "paired_with_mass_only": {
                "fixed": int((ok & ~base[0]).sum()), "broken": int((~ok & base[0]).sum()),
                "unstable_fixed": int((base[1] & ~bad).sum()), "unstable_new": int((~base[1] & bad).sum())}}
        print(task, mode, res["mass_modes"][mode], flush=True)
    no_jitter = dataclasses.replace(full, timestep=(1.0, 1.0))
    b, b_bad = legacy(task, no_jitter, n, workers)
    res["without_timestep_jitter"] = {**rate(b.sum(), n), "unstable": int(b_bad.sum())}
    with make_env(task, "cpu", n, ranges="full", seed=seed, workers=workers) as env:
        c = env.run_episodes(n)["success"].astype(bool)
    res["batched"] = rate(c.sum(), n)
    draws = [draw_of(task, p) for p in P.sample(np, task, seed, np.arange(n), P.FULL)]
    for mode in ("mass_only", "consistent"):
        d, d_bad = legacy(task, no_jitter, n, workers, draws=[{**w, "mass_mode": mode} for w in draws])
        res[f"batched_episodes_in_contact_env_{mode}"] = {
            **rate(d.sum(), n), "unstable": int(d_bad.sum()), "flips_vs_batched": int((c != d).sum())}
    k1, k2 = int(c[:small].sum()), int(c[small:].sum())
    res["correctness_subset"] = {"first_256": rate(k1, small), "remaining": rate(k2, n - small), "z": ztest(k1, small, k2, n - small)}
    res["seeds"] = {"suite": f"10000..{10000 + n - 1}", "batched": f"seed {seed}, episodes 0..{n - 1}"}
    return res


def ladder(task, repeats, seconds=1.5):
    """Single-process physics steps/s of whole episodes, nominal ranges, identical episodes."""
    n = 64
    p = P.sample(np, task, 0, np.arange(n), P.NOMINAL)

    def contact_env(lean, track, chunk):
        env = ContactEnv(task, track_contacts=track, lean=lean)

        def run():
            k, steps, t, final = 0, 0, time.perf_counter(), None
            while time.perf_counter() - t < seconds or k == 0:
                env.reset(0, draw=draw_of(task, p[k % n]))
                done = False
                while not done:
                    a = env.scripted_action()
                    if chunk:      # ContactEnv.step without its per-step bookkeeping
                        env.data.ctrl[:] = env.compute_ctrl(a)
                        mujoco.mj_step(env.model, env.data, env.n_substeps)
                        env._k += 1
                        env.t = env._k * env.n_substeps * env.model.opt.timestep
                        env.obs(), env.reward()
                        done = env.t >= env.horizon - 1e-9
                    else:
                        done = env.step(a)[2]
                    steps += env.n_substeps
                final = env.data.qpos.copy() if k == 0 else final
                k += 1
            return steps / (time.perf_counter() - t), final
        return run

    def batched():
        env = make_env(task, "cpu", n, ranges="nominal", track="off", auto_reset=False)

        def run():
            env.reset()
            t = time.perf_counter()
            env.run(env.tm.ticks)
            return n * env.tm.ticks * env.tm.n_sub / (time.perf_counter() - t), env.get_state()["qpos"][0]
        return run

    rungs = [("ContactEnv, full model, per-step contact statistics", contact_env(False, True, False)),
             ("+ no contact statistics", contact_env(False, False, False)),
             ("+ lean model (no visual geometry)", contact_env(True, False, False)),
             ("+ one mj_step call per control tick", contact_env(True, False, True)),
             ("+ controller and rewards batched over 64 environments", batched())]
    out, ref = [], None
    for name, run in rungs:
        r = [run() for _ in range(repeats)]
        ref = r[0][1] if ref is None else ref
        out.append({"rung": name, "steps_per_s": spread([x[0] for x in r]),
                    "final_state_difference": float(np.abs(r[0][1] - ref).max())})
        print(f"  {task} {name}: {out[-1]['steps_per_s']['median']:,.0f} diff {out[-1]['final_state_difference']:.1e}", flush=True)
    return {"timestep": 0.002, "rungs": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--part", default="success,ladder")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(RESULTS / "legacy_check.json"))
    a = ap.parse_args()
    # each part records its own system state, so the parts can be measured at different times
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    if "success" in a.part:
        res["full_randomization"] = {"system": system_info()}
        for task in ("peg_in_hole", "stack3", "drawer"):
            res["full_randomization"][task] = success_study(task, a.episodes, a.workers)
            print(task, res["full_randomization"][task], flush=True)
            save_json(a.out, res)
    if "ladder" in a.part:
        res["cpu_ladder"] = {"system": system_info(), "note": a.note, "repeats": a.repeats}
        res["cpu_ladder"].update({t: ladder(t, a.repeats) for t in ("peg_in_hole", "stack3", "drawer")})
        res["cpu_ladder"]["load_after"] = os.getloadavg()[0]
    save_json(a.out, res)


if __name__ == "__main__":
    main()
