# Dataset card: vlam tabletop demos (simulation)

- **Format:** LeRobot dataset v3.0 (written with lerobot.datasets.LeRobotDataset), 10 Hz. Layout: `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`,
  `meta/episodes/`, `data/chunk-*/file-*.parquet`, `videos/<camera>/chunk-*/file-*.mp4` (AV1, lossy).
  Extra per-episode metadata (skill, arguments, seed, noise, pre-conditioning): `meta/vlam_episodes.jsonl`.
- **Source:** MuJoCo simulation, Franka Panda (mujoco_menagerie), privileged scripted expert. No real-robot data.
- **Episodes / frames:** 767 / 56737; per skill: {'pick_place': 200, 'stack': 200, 'push': 167, 'open_drawer': 200}.
- **Episode length (steps) mean per skill:** {'pick_place': 70.0, 'stack': 74.4, 'push': 86.6, 'open_drawer': 67.0}.
- **Observations:** `observation.state` (TCP xyz, finger opening, 7 joint angles), `observation.images.front`,
  `observation.images.wrist` (96x96 RGB).
- **Action:** absolute TCP target xyz (m, world frame) + gripper close command (0/1), applied at 10 Hz.
- **Language:** `task` = instruction string (3 paraphrase templates per skill; 63 unique strings).
- **Augmentation during collection:** 490 episodes with Gaussian noise (std 8 mm) added to the
  executed TCP targets while the clean expert action is recorded (DART-style); 235
  episodes start after one random expert skill was executed first (drawer already open, cube already in the bin, ...).
- **Filtering:** only successful expert episodes are kept; attempt counts are in `results/data/collection_stats.json`.
- **Size on disk:** 77.7 MB.
- **Known defect:** frames that failed to decode (one corrupted AV1 packet in the encoder output) per video file:
  {'observation.images.front': [], 'observation.images.wrist': [14199]}. The reader (`vlam.data.lerobot_io._decode_video`) indexes frames by timestamp
  and fills a missing frame with the previous one.
