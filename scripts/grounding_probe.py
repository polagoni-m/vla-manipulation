"""Language-grounding probe for a trained policy.

For each seed and each cube in the scene, reset to the same layout, give the
instruction "put the <colour> cube in the bin" and record where the TCP first
descends below 5 cm. If the instruction is grounded, the descent point lands on
the named cube; if localisation is coarse, it lands between cubes.

    python scripts/grounding_probe.py --ckpt ~/data/vla/ckpt/act_v3/last.pt --out results/diagnostics/grounding_act_v3.json
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from vlam.envs.tabletop import TabletopEnv  # noqa: E402
from vlam.envs.tasks import Task  # noqa: E402
from vlam.policy.runner import PolicyRunner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=100000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    env = TabletopEnv(image_size=96)
    runner = PolicyRunner(os.path.expanduser(args.ckpt), device=args.device, cache_dir=os.path.expanduser("~/models/hf"))
    rows = []
    for seed in range(args.seed_base, args.seed_base + args.seeds):
        env.reset(seed=seed)
        cubes = {c: env.cube_pos(c)[:2].copy() for c in env.colors_present()}
        centroid = np.mean(list(cubes.values()), axis=0)
        for target in cubes:
            env.reset(seed=seed)
            task = Task("pick_place", {"object": target})
            runner.reset(task.instruction(0))
            obs = env.get_obs()
            descent = None
            for _ in range(40):
                obs = env.step(runner.act(obs))
                if env.tcp_pos()[2] < 0.05:
                    descent = env.tcp_pos()[:2].copy()
                    break
            row = {"seed": seed, "target": target, "descended": descent is not None}
            if descent is not None:
                d = {c: float(np.linalg.norm(descent - p)) for c, p in cubes.items()}
                row.update(
                    err_to_target_m=d[target],
                    nearest_cube=min(d, key=d.get),
                    err_to_centroid_m=float(np.linalg.norm(descent - centroid)),
                )
            rows.append(row)

    desc = [r for r in rows if r["descended"]]
    summary = {
        "ckpt": args.ckpt,
        "probes": len(rows),
        "descended": len(desc),
        "nearest_cube_is_target": sum(r["nearest_cube"] == r["target"] for r in desc),
        "median_err_to_target_m": float(np.median([r["err_to_target_m"] for r in desc])) if desc else None,
        "within_2cm_of_target": sum(r["err_to_target_m"] < 0.02 for r in desc),
        "median_err_to_centroid_m": float(np.median([r["err_to_centroid_m"] for r in desc])) if desc else None,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "probes": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
