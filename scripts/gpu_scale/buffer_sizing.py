"""Contact and constraint high-water marks over many randomized episodes with oversized buffers.

MuJoCo Warp drops contacts when its fixed buffers are full, so the sizes used everywhere else
(warp_env.BUFFERS) come from these measurements.

    python scripts/gpu_scale/buffer_sizing.py --episodes 32768
"""

import argparse

import numpy as np

from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale.api import OVERFLOW
from vlam.scale.stats import RESULTS, save_json, system_info
from vlam.scale.warp_env import BUFFERS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=32768)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--out", default=str(RESULTS / "buffer_sizing.json"))
    a = ap.parse_args()
    res = {"system": system_info(), "episodes": a.episodes, "envs": a.n, "tasks": {}}
    for task in S.TASKS:
        row = {"chosen_nconmax": BUFFERS[task][0], "chosen_njmax": BUFFERS[task][1]}
        for ranges in ("full", "wide"):
            env = make_env(task, "warp", a.n, ranges=ranges, seed=a.seed, track="step", nconmax=128, njmax=512)
            r = env.run_episodes(a.episodes)
            use = env.buffer_use()
            row[ranges] = {"rows_per_world_max": int(r["nefc_max"].max()),
                           "rows_per_world_p99.9": float(np.percentile(r["nefc_max"], 99.9)),
                           "contacts_per_world_max": int(r["ncon_max"].max()),
                           "contacts_per_world_pool_mean": round(use["contacts"] / a.n, 2),
                           "candidate_pairs_per_world_pool_mean": round(use["pairs"] / a.n, 2),
                           "overflow": int((r["flags"] & OVERFLOW > 0).sum()), "success": int(r["success"].sum())}
            print(task, ranges, row[ranges], flush=True)
        res["tasks"][task] = row
    save_json(a.out, res)


if __name__ == "__main__":
    main()
