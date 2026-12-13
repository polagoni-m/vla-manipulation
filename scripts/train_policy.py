"""Train the language-conditioned ACT policy on the LeRobot demo dataset.

Usage: python scripts/train_policy.py --config configs/train_act.yaml [--steps N] [--device cuda]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from vlam.data.lerobot_io import load_dataset_arrays
from vlam.envs.tabletop import ACTION_DIM, STATE_DIM
from vlam.policy.act import ACTConfig, ACTPolicy
from vlam.policy.data import ChunkDataset, Normalizer, to_device
from vlam.policy.text_encoder import TEXT_DIM, TextEncoder


def select_episodes(meta: list[dict], max_per_skill, rng):
    by_skill = {}
    for m in meta:
        by_skill.setdefault(m["skill"], []).append(m["episode_index"])
    chosen = []
    for sk, eps in sorted(by_skill.items()):
        eps = sorted(eps)
        if max_per_skill:
            eps = eps[:max_per_skill]
        chosen += eps
    return np.array(sorted(chosen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_act.yaml")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--max-episodes-per-skill", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--log-dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("steps", "max_episodes_per_skill", "out_dir", "log_dir", "batch_size"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    out_dir = Path(os.path.expanduser(cfg["out_dir"]))
    log_dir = Path(cfg["log_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    cams = tuple(cfg["cameras"])

    t0 = time.time()
    arr = load_dataset_arrays(os.path.expanduser(cfg["dataset"]), cameras=cams)
    print(f"loaded {len(arr['state'])} frames in {time.time() - t0:.0f}s; undecodable frames: "
          f"{ {k: len(v) for k, v in arr['decode_report'].items()} }", flush=True)

    eps = select_episodes(arr["episodes"], cfg.get("max_episodes_per_skill"), rng)
    perm = rng.permutation(eps)
    n_val = max(4, int(len(eps) * cfg["val_fraction"]))
    val_eps, train_eps = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    unique_tasks = sorted(set(arr["task"]))
    tid = {t: i for i, t in enumerate(unique_tasks)}
    task_ids = np.array([tid[t] for t in arr["task"]])
    enc = TextEncoder(cfg["text_encoder"], cache_dir=os.path.expanduser("~/models/hf"))
    text_emb = enc.encode(unique_tasks)

    train_mask = np.isin(arr["episode_index"], train_eps)
    norm = Normalizer.fit(arr["state"][train_mask], arr["action"][train_mask])
    mc = ACTConfig(state_dim=STATE_DIM, action_dim=ACTION_DIM, text_dim=TEXT_DIM, n_cameras=len(cams),
                   image_size=arr["images"][cams[0]].shape[1], **cfg["model"])
    train_ds = ChunkDataset(arr, train_eps, text_emb, task_ids, norm, mc.chunk_size, cams)
    val_ds = ChunkDataset(arr, val_eps, text_emb, task_ids, norm, mc.chunk_size, cams)
    print(f"train frames {len(train_ds)} ({len(train_eps)} eps), val frames {len(val_ds)} ({len(val_eps)} eps)", flush=True)

    dev = torch.device(a.device)
    model = ACTPolicy(mc).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.") and "film" not in n and "proj" not in n]
    bb_ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([{"params": rest, "lr": cfg["lr"]}, {"params": bb, "lr": cfg["backbone_lr"]}],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]))
    use_amp = cfg["amp"] and dev.type == "cuda"

    val_rng = np.random.default_rng(123)
    val_batches = [val_ds.sample(cfg["batch_size"], val_rng) for _ in range(8)]

    def evaluate():
        model.eval()
        l1s = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for b in val_batches:
                bd = to_device(b, dev)
                pred, _ = model(bd["images"], bd["state"], bd["text"])  # z = 0 at inference
                err = (pred.float() - bd["actions"]).abs().mean(-1)
                l1s.append(((err * (~bd["is_pad"])).sum() / (~bd["is_pad"]).sum()).item())
        model.train()
        return float(np.mean(l1s))

    log_path = log_dir / "train_log.csv"
    fields = ["step", "loss", "l1", "kl", "val_l1", "lr", "elapsed_s"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()
    model.train()
    run = {"loss": 0.0, "l1": 0.0, "kl": 0.0}
    n_run = 0
    best = float("inf")
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)  # prepare the next batch on the CPU while the GPU trains

    def _next():
        b = train_ds.sample(cfg["batch_size"], rng)
        return {k: v.pin_memory() for k, v in b.items()} if dev.type == "cuda" else b

    fut = pool.submit(_next)
    for step in range(1, cfg["steps"] + 1):
        cpu_batch = fut.result()
        fut = pool.submit(_next)
        batch = to_device(cpu_batch, dev, augment_shift=cfg["augment_shift"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, info = model.compute_loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
        for k in run:
            run[k] += info[k]
        n_run += 1
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            val_l1 = evaluate()
            row = {"step": step, **{k: round(v / n_run, 5) for k, v in run.items()}, "val_l1": round(val_l1, 5),
                   "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, fields).writerow(row)
            print(row, flush=True)
            run = {k: 0.0 for k in run}
            n_run = 0
            ckpt = {"model": model.state_dict(), "config": asdict(mc), "normalizer": norm.to_dict(),
                    "cameras": list(cams), "text_encoder": cfg["text_encoder"], "step": step, "val_l1": val_l1}
            torch.save(ckpt, out_dir / "last.pt")
            if val_l1 < best:
                best = val_l1
                torch.save(ckpt, out_dir / "best.pt")
    summary = {"steps": cfg["steps"], "params": n_params, "train_episodes": len(train_eps), "val_episodes": len(val_eps),
               "train_frames": len(train_ds), "best_val_l1": best,
               "undecodable_frames_filled": {k: v for k, v in arr["decode_report"].items()}, "wall_time_s": round(time.time() - t0, 1),
               "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0,
               "config": cfg}
    json.dump(summary, open(log_dir / "train_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
