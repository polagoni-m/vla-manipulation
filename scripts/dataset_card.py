"""Write a dataset card + stats + sample-frame montage for a collected demo dataset.

Usage: python scripts/dataset_card.py --root ~/data/vla/demos_v1 --out results/data
Writes <out>/dataset_card.md, <out>/dataset_stats.json, <out>/sample_frames.png and copies the card to <root>/README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import imageio
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/data/vla/demos_v1")
    ap.add_argument("--out", default="results/data")
    a = ap.parse_args()
    root = Path(os.path.expanduser(a.root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.load(open(root / "meta" / "info.json"))
    eps = [json.loads(l) for l in open(root / "meta" / "vlam_episodes.jsonl")]
    lens = {}
    for e in eps:
        lens.setdefault(e["skill"], []).append(e["length"])
    stats = {
        "format": f"LeRobot dataset {info.get('codebase_version')} (written with lerobot.datasets.LeRobotDataset)",
        "fps": info["fps"],
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "episodes_per_skill": {k: len(v) for k, v in lens.items()},
        "episode_length_mean_per_skill": {k: round(float(np.mean(v)), 1) for k, v in lens.items()},
        "episode_length_minmax_per_skill": {k: [int(min(v)), int(max(v))] for k, v in lens.items()},
        "noised_episodes": sum(e["noise_std"] > 0 for e in eps),
        "preconditioned_episodes": sum(e["prior_task"] is not None for e in eps),
        "instruction_templates_used": dict(Counter(e["template_idx"] for e in eps)),
        "unique_instructions": len({e["instruction"] for e in eps}),
        "features": {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in info["features"].items()},
        "disk_size_mb": round(sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6, 1),
    }

    # sample frames: first frame of the first episode of each skill (front | wrist), decoded from the stored videos
    from vlam.data.lerobot_io import _decode_video

    tiles = []
    import pandas as pd

    epmeta = pd.read_parquet(sorted((root / "meta" / "episodes").rglob("*.parquet"))[0])
    for skill in ["pick_place", "stack", "push", "open_drawer"]:
        e = next(x for x in eps if x["skill"] == skill)
        row = epmeta[epmeta["episode_index"] == e["episode_index"]].iloc[0]
        pair = []
        for cam in ("front", "wrist"):
            key = f"observation.images.{cam}"
            rel = info["video_path"].format(video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]),
                                            file_index=int(row[f"videos/{key}/file_index"]))
            vid = _decode_video(root / rel, info["fps"])
            start = int(round(float(row[f"videos/{key}/from_timestamp"]) * info["fps"]))
            mid = start + e["length"] // 2
            pair.append(vid[mid])
        tiles.append(np.concatenate(pair, axis=0))
    from vlam.data.lerobot_io import DECODE_REPORT

    stats["frames_failed_to_decode"] = {Path(k).parent.parent.name: v for k, v in DECODE_REPORT.items()}
    json.dump(stats, open(out / "dataset_stats.json", "w"), indent=2)
    montage = np.concatenate(tiles, axis=1)
    montage = np.kron(montage, np.ones((2, 2, 1), dtype=np.uint8))
    imageio.imwrite(out / "sample_frames.png", montage)

    card = f"""# Dataset card: vlam tabletop demos (simulation)

- **Format:** {stats['format']}, {stats['fps']} Hz. Layout: `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`,
  `meta/episodes/`, `data/chunk-*/file-*.parquet`, `videos/<camera>/chunk-*/file-*.mp4` (AV1, lossy).
  Extra per-episode metadata (skill, arguments, seed, noise, pre-conditioning): `meta/vlam_episodes.jsonl`.
- **Source:** MuJoCo simulation, Franka Panda (mujoco_menagerie), privileged scripted expert. No real-robot data.
- **Episodes / frames:** {stats['total_episodes']} / {stats['total_frames']}; per skill: {stats['episodes_per_skill']}.
- **Episode length (steps) mean per skill:** {stats['episode_length_mean_per_skill']}.
- **Observations:** `observation.state` (TCP xyz, finger opening, 7 joint angles), `observation.images.front`,
  `observation.images.wrist` (96x96 RGB).
- **Action:** absolute TCP target xyz (m, world frame) + gripper close command (0/1), applied at 10 Hz.
- **Language:** `task` = instruction string (3 paraphrase templates per skill; {stats['unique_instructions']} unique strings).
- **Augmentation during collection:** {stats['noised_episodes']} episodes with Gaussian noise (std 8 mm) added to the
  executed TCP targets while the clean expert action is recorded (DART-style); {stats['preconditioned_episodes']}
  episodes start after one random expert skill was executed first (drawer already open, cube already in the bin, ...).
- **Filtering:** only successful expert episodes are kept; attempt counts are in `results/data/collection_stats.json`.
- **Size on disk:** {stats['disk_size_mb']} MB.
- **Known defect:** frames that failed to decode (one corrupted AV1 packet in the encoder output) per video file:
  {stats['frames_failed_to_decode']}. The reader (`vlam.data.lerobot_io._decode_video`) indexes frames by timestamp
  and fills a missing frame with the previous one.
"""
    (out / "dataset_card.md").write_text(card)
    shutil.copy(out / "dataset_card.md", root / "README.md")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
