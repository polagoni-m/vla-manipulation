"""Where the time of one MuJoCo Warp control tick goes, per kernel, at several batch sizes.

Kernels are timed on the device (CUDA events) while one tick per 25 of an episode runs without
graph capture. Small batches show the fixed cost of launching kernels, large ones the cost per
environment.

    python scripts/gpu_scale/profile_warp.py
"""

import argparse
import collections
import re

import warp as wp

from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale.stats import RESULTS, save_json, system_info

GROUPS = (("collision", ("collision", "broadphase", "nxn", "sap", "primitive", "narrow", "ccd", "contact_params", "geom_pairs")),
          ("this repo", ("vlam", "plan_action", "controller", "finish", "observe", "track_", "sample_params", "field_", "place_static", "reset_state")),
          ("constraint rows", ("efc", "constraint", "contact_pyramidal", "contact_elliptic", "friction_dof", "limit_", "equality")),
          ("solver", ("solver", "linesearch", "cholesky", "solve_", "jtdaj", "update_", "ctx", "grad", "search", "cost", "warmstart", "tile")))


def group(name, modules):
    text = (modules.get(name, "") + " " + name).lower()
    for g, words in GROUPS:
        if any(w in text for w in words):
            return g
    return "kinematics, inertia, integration"


def kernel_modules():
    out = {}
    for m in list(wp._src.context.user_modules.values()):
        for k in m.kernels.values():
            out[k.key] = m.name.replace("mujoco_warp._src.", "")
    return out


def profile(task, n, every):
    env = make_env(task, "warp", n, ranges="full", track="off")
    env.reset()
    total, count, ticks = collections.Counter(), collections.Counter(), 0
    with wp.ScopedDevice(env.device):
        env._tick_ops("script")     # load every kernel before timing
        env.reset()
        for t in range(0, env.tm.ticks - 1, every):
            env.run(every - 1)
            env.sync()
            wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_KERNEL_BUILTIN)
            env._tick_ops("script")
            for r in wp.timing_end():
                name = re.sub(r"^forward kernel |^builtin kernel ", "", r.name)
                total[name] += r.elapsed
                count[name] += 1
            ticks += 1
    mods = kernel_modules()
    steps = ticks * env.tm.n_sub
    ms = sum(total.values())
    g = collections.Counter()
    for k, v in total.items():
        g[group(k, mods)] += v
    env.close()
    return {"n": n, "profiled_ticks": ticks, "kernel_launches_per_step": round(sum(count.values()) / steps, 1),
            "kernel_us_per_step": round(1e3 * ms / steps, 1), "kernel_us_per_step_per_env": round(1e3 * ms / steps / n, 5),
            "share_pct": {k: round(100 * v / ms, 1) for k, v in g.most_common()},
            "top_kernels": [{"kernel": re.sub(r"_[0-9a-f]{8}$", "", k), "module": mods.get(k, ""), "share_pct": round(100 * v / ms, 1),
                             "launches_per_step": round(count[k] / steps, 1)} for k, v in total.most_common(14)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="16,1024,8192")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--out", default=str(RESULTS / "profile_warp.json"))
    a = ap.parse_args()
    res = {"system": system_info(), "tasks": {}}
    for task in a.tasks.split(","):
        res["tasks"][task] = [profile(task, int(n), a.every) for n in a.sizes.split(",")]
        for r in res["tasks"][task]:
            print(task, {k: v for k, v in r.items() if k != "top_kernels"}, flush=True)
            for k in r["top_kernels"][:8]:
                print("    ", k, flush=True)
    save_json(a.out, res)


if __name__ == "__main__":
    main()
