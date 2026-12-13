"""Write / read demonstrations in the LeRobot dataset format (v3.0) using the
official ``lerobot`` package (``LeRobotDataset.create / add_frame / save_episode``).

Extra per-episode metadata that LeRobot has no slot for (skill, arguments, seed,
noise level, scene pre-conditioning) goes to ``meta/vlam_episodes.jsonl``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vlam.envs.tabletop import ACTION_DIM, STATE_DIM

STATE_NAMES = ["tcp_x", "tcp_y", "tcp_z", "finger_width"] + [f"joint{i}" for i in range(1, 8)]
ACTION_NAMES = ["tcp_target_x", "tcp_target_y", "tcp_target_z", "gripper_close"]
REPO_ID = "local/vlam_tabletop"
FPS = 10


def make_features(cameras, image_size: int) -> dict:
    feats = {
        "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ACTION_NAMES},
    }
    for c in cameras:
        feats[f"observation.images.{c}"] = {
            "dtype": "video",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channels"],
        }
    return feats


class DemoWriter:
    def __init__(self, root: str | Path, cameras=("front", "wrist"), image_size: int = 96):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root = Path(root)
        self.cameras = tuple(cameras)
        self.ds = LeRobotDataset.create(
            repo_id=REPO_ID,
            fps=FPS,
            features=make_features(self.cameras, image_size),
            root=self.root,
            robot_type="franka_panda_mujoco",
            use_videos=True,
        )
        self.meta_path = self.root / "meta" / "vlam_episodes.jsonl"
        self.n = 0

    def add_episode(self, ep) -> None:
        for t in range(ep.length):
            frame = {
                "observation.state": np.asarray(ep.states[t], dtype=np.float32),
                "action": np.asarray(ep.actions[t], dtype=np.float32),
                "task": ep.instruction,
            }
            for c in self.cameras:
                frame[f"observation.images.{c}"] = ep.images[c][t]
            self.ds.add_frame(frame)
        self.ds.save_episode()
        rec = {
            "episode_index": self.n,
            "seed": ep.seed,
            "skill": ep.task.skill,
            "args": ep.task.args,
            "instruction": ep.instruction,
            "template_idx": ep.template_idx,
            "noise_std": ep.noise_std,
            "prior_task": ep.prior_task.to_dict() if ep.prior_task else None,
            "length": ep.length,
        }
        with open(self.meta_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.n += 1

    def finalize(self) -> None:
        self.ds.finalize()


DECODE_REPORT: dict[str, list[int]] = {}


def _decode_video(path: Path, fps: int = FPS) -> np.ndarray:
    """Decode a whole video into (T, H, W, 3), placing frames by timestamp.

    Robust to an undecodable packet: frames are indexed by their pts (not by
    decode order), and any missing frame is filled with the previous frame.
    Missing indices are recorded in ``DECODE_REPORT[str(path)]``.
    """
    import av

    frames: dict[int, np.ndarray] = {}
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        tb = float(st.time_base)
        for pkt in c.demux(st):
            try:
                for f in pkt.decode():
                    frames[int(round(f.pts * tb * fps))] = f.to_ndarray(format="rgb24")
            except av.error.InvalidDataError:
                continue
    n = max(frames) + 1
    first = frames[min(frames)]
    out = np.empty((n, *first.shape), dtype=np.uint8)
    missing = []
    prev = first
    for i in range(n):
        if i in frames:
            prev = frames[i]
        else:
            missing.append(i)
        out[i] = prev
    DECODE_REPORT[str(path)] = missing
    return out


def load_dataset_arrays(root: str | Path, cameras=("front", "wrist")) -> dict:
    """Load a LeRobot dataset into numpy arrays (frames decoded into RAM).

    Returns dict with state (N,11), action (N,4), episode_index (N,), frame_index (N,),
    task (list[str] per frame), images {cam: (N,H,W,3) uint8}, episodes (meta list).
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    ds = LeRobotDataset(REPO_ID, root=root)
    hf = ds.hf_dataset.with_format("numpy")
    cols = hf[:]
    state = np.asarray(cols["observation.state"], dtype=np.float32)
    action = np.asarray(cols["action"], dtype=np.float32)
    ep_idx = np.asarray(cols["episode_index"], dtype=np.int64)
    fr_idx = np.asarray(cols["frame_index"], dtype=np.int64)
    ts = np.asarray(cols["timestamp"], dtype=np.float64)
    task_idx = np.asarray(cols["task_index"], dtype=np.int64)
    tasks_df = ds.meta.tasks
    idx_to_task = {int(r): t for t, r in zip(tasks_df.index, tasks_df["task_index"])}
    tasks = [idx_to_task[int(i)] for i in task_idx]

    images = {}
    eps = ds.meta.episodes
    for c in cameras:
        key = f"observation.images.{c}"
        out = None
        cache: dict[str, np.ndarray] = {}
        for e in range(len(eps)):
            row = eps[e]
            rel = ds.meta.video_path.format(
                video_key=key,
                chunk_index=int(row[f"videos/{key}/chunk_index"]),
                file_index=int(row[f"videos/{key}/file_index"]),
            )
            if rel not in cache:
                cache.clear()
                cache[rel] = _decode_video(root / rel, ds.fps)
            vid = cache[rel]
            start = int(round(float(row[f"videos/{key}/from_timestamp"]) * ds.fps))
            sel = np.where(ep_idx == int(row["episode_index"]))[0]
            frames = vid[start + fr_idx[sel]]
            if out is None:
                out = np.zeros((len(state), *frames.shape[1:]), dtype=np.uint8)
            out[sel] = frames
        images[c] = out

    meta_path = root / "meta" / "vlam_episodes.jsonl"
    episodes = [json.loads(line) for line in open(meta_path)] if meta_path.exists() else []
    return {"state": state, "action": action, "episode_index": ep_idx, "frame_index": fr_idx,
            "timestamp": ts, "task": tasks, "images": images, "episodes": episodes,
            "decode_report": {k: v for k, v in DECODE_REPORT.items() if str(root) in k}}
