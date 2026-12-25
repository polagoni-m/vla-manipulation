"""How the batched CPU backend relates to the single-environment suite (contact/env.py).

1. Success under "full" randomization, on large samples: the suite's own episodes for every way
   of applying the mass multiplier (paired, same seeds) and without its timestep jitter, the
   batched environment, and the batched environment's episodes replayed one by one in ContactEnv.
2. The published rows with a randomized object mass, as published and with the constants that
   MuJoCo derives from the masses recomputed.
3. Which of those constants cause the unstable stacking episodes: all 16 on/off combinations.
4. Where the CPU speed comes from: a ladder from ContactEnv to the batched backend in a single
   process, one change at a time, with the state difference against the first rung.

    python scripts/gpu_scale/legacy_check.py --episodes 2048 --workers 4
"""

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import mujoco
import numpy as np

from vlam.clock import now
from vlam.contact.dr import MASS_MODES, DRConfig, Nominal, object_bodies
from vlam.contact.env import ContactEnv
from vlam.scale import make_env
from vlam.scale import params as P
from vlam.scale.stats import RESULTS, rate, save_json, spread, system_info

ROOT = Path(__file__).resolve().parents[2]
# what the episodes of this study depend on
SOURCES = ("contact/dr.py", "contact/env.py", "contact/control.py", "contact/scenes.py")


def draw_of(task, p):
    """The ContactEnv draw equivalent to a parameter row (no pose error, nominal clearance)."""
    lay = p[P.LAYOUT:]
    d = {"task": task, "config": "batched", "timestep": 1.0, "actuator_gain": float(p[P.GAIN]),
         **{k: float(p[i]) for i, k in enumerate(("friction", "mass", "damping", "frictionloss"))}}
    if task == "stack3":
        return {**d, "block_xy": lay[:6].reshape(3, 2).tolist(), "block_yaw": lay[6:9].tolist()}
    return {**d, ("hole_xy" if task == "peg_in_hole" else "frame_xy"): lay[:2].tolist()}


def cached(name, fn):
    """(success, unstable) arrays of one set of episodes, kept in outputs/ so that an interrupted
    study continues. The key includes the simulation sources: changed code is run again."""
    src = b"".join((ROOT / "src" / "vlam" / f).read_bytes() for f in SOURCES)
    path = ROOT / "outputs" / "legacy_check" / f"{name}-{hashlib.sha256(src).hexdigest()[:12]}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = np.asarray(fn(), dtype=bool)
        np.save(path.with_suffix(".part.npy"), r)
        os.replace(path.with_suffix(".part.npy"), path)
    return np.load(path)


def _legacy(job):
    task, cfg, seeds, draws, update = job
    env = SomeConstants(task, dr=cfg, track_contacts=False)
    env.update = update
    out = []
    for i, s in enumerate(seeds):
        r = env.rollout(int(s), draw=None if draws is None else draws[i])
        out.append((bool(r["success"]), bool(r["unstable"])))
    return out


def legacy(name, task, cfg, n, workers, seed0=10000, draws=None, update=()):
    """(success, unstable) arrays of n single-environment episodes in C MuJoCo."""
    def run():
        parts = np.array_split(np.arange(n), min(workers * 4, n))
        jobs = [(task, cfg, seed0 + i, None if draws is None else [draws[k] for k in i], update) for i in parts]
        with mp.get_context("spawn").Pool(workers) as pool:
            return np.array([x for part in pool.map(_legacy, jobs, chunksize=1) for x in part]).T
    return cached(f"{task}-{name}-{n}", run)


class SomeConstants(ContactEnv):
    """ContactEnv, with a chosen set of derived constants brought up to date after each draw."""

    update = ()

    def _place_objects(self):
        if self.update:
            m = self.model
            ref = mujoco.MjModel.__copy__(m)
            mujoco.mj_setConst(ref, mujoco.MjData(ref))
            for f in self.update:
                getattr(m, f)[:] = getattr(ref, f)
        super()._place_objects()


def changed_by_setconst(task, mass=1.4):
    """Names of the model arrays that mj_setConst changes after body_mass was edited."""
    env = ContactEnv(task, lean=True)
    m = env.model
    m.body_mass[object_bodies(m, task)] *= mass
    ref = mujoco.MjModel.__copy__(m)
    mujoco.mj_setConst(ref, mujoco.MjData(ref))
    names = [f for f in dir(m) if not f.startswith("_") and isinstance(getattr(m, f), np.ndarray)]
    out = [f for f in names if getattr(m, f).shape and not np.allclose(getattr(m, f), getattr(ref, f), rtol=1e-6, atol=1e-12)]
    return out + (["stat.meaninertia"] if abs(m.stat.meaninertia / ref.stat.meaninertia - 1) > 1e-6 else [])


def against(ok, bad, base):
    return {"fixed": int((ok & ~base[0]).sum()), "broken": int((~ok & base[0]).sum()),
            "unstable_fixed": int((base[1] & ~bad).sum()), "unstable_new": int((~base[1] & bad).sum())}


def cause_grid(task, n, workers):
    """Published mass handling (inertia nominal) with every subset of the derived constants
    brought up to date: which of them decide whether episodes become unstable."""
    names = Nominal.DERIVED
    changed = changed_by_setconst(task)
    if set(changed) != set(names):
        raise SystemExit(f"mj_setConst changes {changed}, the grid covers {names}")
    out = {"backend": "C MuJoCo, ContactEnv", "constants": list(names), "seeds": f"10000..{10000 + n - 1}", "rows": []}
    base = None
    for k in range(2 ** len(names)):
        up = tuple(f for i, f in enumerate(names) if k >> i & 1)
        ok, bad = legacy(f"grid{k:02d}", task, DRConfig.full(), n, workers, update=up)
        base = (ok, bad) if base is None else base
        out["rows"].append({"updated": list(up), **rate(ok.sum(), n), "unstable": int(bad.sum()), "vs_published": against(ok, bad, base)})
        print(task, out["rows"][-1], flush=True)
    # A single cause: whether episodes become unstable depends on this constant and on no other.
    out["single_cause"] = [f for f in names if all((r["unstable"] == 0) == (f in r["updated"]) for r in out["rows"])]
    out["unstable_with_it_updated"] = {f: [r["unstable"] for r in out["rows"] if f in r["updated"]] for f in names}
    out["unstable_with_it_stale"] = {f: [r["unstable"] for r in out["rows"] if f not in r["updated"]] for f in names}
    return out


def published_rows(workers):
    """The rows of docs/failure_modes.md that randomize an object mass, as published and with the
    derived constants recomputed: same configurations, seeds and simulator."""
    path = ROOT / "results" / "contact_suite" / "baselines" / "summary.json"
    pub = json.loads(path.read_text())
    out = {"backend": "C MuJoCo, ContactEnv", "seeds_from": pub["seeds_from"], "rows": []}
    for task in ("stack3", "drawer"):
        for config in ("full", "mass_lo", "mass_hi"):
            p = pub["results"][f"{task}/{config}"]
            cfg = DRConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in pub["dr_configs"][config].items()})
            row = {"task": task, "config": config, "n": p["n"],
                   "published": {"success": p["success"], "unstable": p["unstable"], "failed_seeds": p["failed_seeds"]}}
            for mode in ("mass_only", "constants", "consistent"):
                ok, bad = legacy(f"published-{config}-{mode}", task, dataclasses.replace(cfg, mass_mode=mode), p["n"], workers,
                                 seed0=pub["seeds_from"])
                row[mode] = {**rate(ok.sum(), p["n"]), "success": int(ok.sum()), "unstable": int(bad.sum()),
                             "failed_seeds": (pub["seeds_from"] + np.flatnonzero(~ok)).tolist(),
                             "unstable_seeds": (pub["seeds_from"] + np.flatnonzero(bad)).tolist()}
            row["reproduces_published"] = all(row["mass_only"][k] == row["published"][k] for k in ("success", "unstable", "failed_seeds"))
            out["rows"].append(row)
            print(row, flush=True)
    return out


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
        ok, bad = legacy(mode, task, dataclasses.replace(full, mass_mode=mode), n, workers)
        base = (ok, bad) if base is None else base
        res["mass_modes"][mode] = {
            **rate(ok.sum(), n), "unstable": int(bad.sum()), "failed_and_unstable": int((~ok & bad).sum()),
            "first_50_seeds": rate(ok[:50].sum(), 50), "paired_with_mass_only": against(ok, bad, base)}
        print(task, mode, res["mass_modes"][mode], flush=True)
    no_jitter = dataclasses.replace(full, timestep=(1.0, 1.0))
    b, b_bad = legacy("no_jitter", task, no_jitter, n, workers)
    res["without_timestep_jitter"] = {**rate(b.sum(), n), "unstable": int(b_bad.sum())}
    with make_env(task, "cpu", n, ranges="full", seed=seed, workers=workers) as env:
        c = env.run_episodes(n)["success"].astype(bool)
    res["batched"] = rate(c.sum(), n)
    draws = [draw_of(task, p) for p in P.sample(np, task, seed, np.arange(n), P.FULL)]
    for mode in ("mass_only", "consistent"):
        d, d_bad = legacy(f"batched_{mode}", task, no_jitter, n, workers, draws=[{**w, "mass_mode": mode} for w in draws])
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
            k, steps, t, final = 0, 0, now(), None
            while now() - t < seconds or k == 0:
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
            return steps / (now() - t), final
        return run

    def batched():
        env = make_env(task, "cpu", n, ranges="nominal", track="off", auto_reset=False)

        def run():
            env.reset()
            t = now()
            env.run(env.tm.ticks)
            return n * env.tm.ticks * env.tm.n_sub / (now() - t), env.get_state()["qpos"][0]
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
    ap.add_argument("--part", default="success,published,grid,ladder")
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
    if "published" in a.part:
        res["published_mass_rows"] = {"system": system_info(), **published_rows(a.workers)}
        save_json(a.out, res)
    if "grid" in a.part:
        res["stack_instability_grid"] = {"system": system_info(), **cause_grid("stack3", a.episodes, a.workers)}
        save_json(a.out, res)
    if "ladder" in a.part:
        res["cpu_ladder"] = {"system": system_info(), "note": a.note, "repeats": a.repeats}
        res["cpu_ladder"].update({t: ladder(t, a.repeats) for t in ("peg_in_hole", "stack3", "drawer")})
        res["cpu_ladder"]["load_after"] = os.getloadavg()[0]
    save_json(a.out, res)


if __name__ == "__main__":
    main()
