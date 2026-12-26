# vla-manipulation: LLM task planner + language-conditioned visuomotor policy (MuJoCo)

[![CI](https://github.com/polagoni-m/vla-manipulation/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/vla-manipulation/actions/workflows/ci.yml)

A local open LLM turns a natural-language instruction into a validated sequence of skill calls,
and one language-conditioned ACT policy, trained here from scratch on scripted demonstrations
stored in the LeRobot format, executes every skill from camera images on a simulated Franka Panda
(MuJoCo).

![demo](results/media/demo.gif)

*Full system (LLM planner, then the learned ACT policy), long-horizon trial 5: "open the drawer, put the green cube in the bin, then stack the red cube on the yellow cube". The drawer and bin steps succeed. The planner replaced the stack step with `pick_place(red)` (its most common error). The policy then dropped the red cube on top of the green cube already in the bin, with its centre above the rim height, so that step is scored as failed; the stack goal was never attempted, so the instruction counts as a failure. The demos contain no placement into an occupied bin. Overview camera, with the policy's two 96x96 camera inputs on the right; rendered from MuJoCo.*

**Everything here is simulation (MuJoCo).** No physical robot was used at any stage.

## What is trained here and what is pretrained

| Component | Origin |
|---|---|
| ACT visuomotor policy (11.4 M parameters) | **Trained from scratch in this repo** on 767 scripted demos (56,737 frames). Its ResNet-18 image backbone starts from ImageNet weights (torchvision). |
| Instruction encoder for the policy: all-MiniLM-L6-v2 | Pretrained, **frozen** (sentence embeddings only). |
| Task planner: Qwen2.5-1.5B-Instruct | Pretrained, used **few-shot, not fine-tuned**, run locally (no API). |
| Scripted expert | Hand-written controller that reads privileged simulator state. It produces the demos and is the baseline. |
| Franka Panda model | google-deepmind/mujoco_menagerie (Apache-2.0), unmodified. |

### Why this is not called a "VLA"
A vision-language-action model (RT-2, OpenVLA, pi0) is a single network, usually built on a
pretrained vision-language model, that maps images plus the instruction directly to robot
actions. This system is hierarchical: the LLM never sees pixels and never outputs actions (it
outputs symbolic skill calls), and the policy that does see pixels is a small network trained from
scratch whose language input is a frozen sentence embedding. The accurate name is an **LLM task
planner + language-conditioned visuomotor policy** (the SayCan-style split). The repository name
refers to the research area the project targets.

## Architecture

```mermaid
flowchart LR
    U["instruction: 'put the red cube in the bin,<br/>then stack blue on green'"] --> P
    S["scene object list (cube colours)"] --> P
    subgraph Planner["LLM task planner (pretrained, few-shot, local)"]
        P["Qwen2.5-1.5B-Instruct<br/>grammar-constrained JSON decoding"] --> V["schema + scene validator<br/>(invalid plan -> refuse)"]
    end
    V -->|"[pick_place(red), stack(blue, green)]"| X["skill sequencer:<br/>skill -> canonical instruction"]
    X -->|"'stack the blue cube on the green cube'"| T["frozen MiniLM<br/>sentence embedding"]
    subgraph Policy["language-conditioned ACT (trained here)"]
        T --> A["CVAE transformer<br/>-> action chunk 20 x 4"]
        C1["front RGB 96x96"] --> R["ResNet-18 to layer2 (stride 8)<br/>FiLM by language"] --> A
        C2["wrist RGB 96x96"] --> R
        Q["proprioception (11)"] --> A
    end
    A -->|"TCP target xyz + gripper @ 10 Hz<br/>(temporal ensembling)"| IK["damped-least-squares IK<br/>-> joint position targets"]
    IK --> M["MuJoCo: Franka Panda, 3 cubes,<br/>bin, drawer, push pad"]
    M --> C1 & C2 & Q
    E["scripted expert<br/>(privileged state)"] -->|"767 demos, DART-style noise"| D["LeRobot v3.0 dataset<br/>(parquet + AV1 video)"] --> Policy
```

**Scene and skills.** Every episode randomises the bin, drawer and pad positions, which 3 of 4
cube colours appear, and the cube positions and yaw (±20°). The four skills are
`pick_place(cube)` (into the bin), `stack(cube, base)`, `push(cube)` (onto the white pad, without
grasping) and `open_drawer()` (a sliding tray on a prismatic joint with a handle post). Success is
checked from simulator state: the cube is inside the bin; the cube rests on the base within 2.5 cm
and has been released; the cube centre is within 4.5 cm of the pad centre; the drawer is open by
more than 10 cm.

## Results

All numbers below are copied from `results/` (summary in [`results/RESULTS.md`](results/RESULTS.md)).
Seeds: demonstrations 0 to 1290 (kept episodes), expert tuning 1000 to 1029 (inside the demo range; both are training-side), skill evaluation 100000+, long-horizon
evaluation 200000+.

### Per-skill success, 50 seeded trials per skill

The scripted expert reads privileged simulator state and is the upper reference. The learned policy (ACT v3) sees only the two 96x96 camera images, 11-D proprioception and the instruction. Brackets show 95% Wilson intervals. Source: `results/eval/expert/summary.json`, `results/eval/act_v3/summary.json`.

| skill | scripted expert | learned policy (ACT v3) | main policy failure (count of failed trials) |
|---|---|---|---|
| pick_place | 50/50 (0.93–1.00) | 32/50 (0.50–0.76) | grasp missed 15, dropped 3 |
| stack | 50/50 (0.93–1.00) | 3/50 (0.02–0.16) | grasp missed 42, dropped/misplaced 4, wrong cube 1 |
| push | 45/50 (0.79–0.96) | 14/50 (0.17–0.42) | pushed off target 26, no contact 10 |
| open_drawer | 50/50 (0.93–1.00) | 48/50 (0.87–0.99) | opened only partly 2 |
| **all** | **195/200 (0.94–0.99)** | **97/200 (0.42–0.55)** | |

![per-skill success](results/plots/success_per_skill.png)

### Policy variants and ablations (same 200 evaluation episodes)

| run | image features | augmentation | demos | train steps | pick_place | stack | push | open_drawer | all |
|---|---|---|---|---|---|---|---|---|---|
| act_v1_n50 | stride 16 | 4 px shift | 50 per skill | 30k | 1/50 | 0/50 | 4/50 | 50/50 | 55/200 |
| act_v1 | stride 16 | 4 px shift | all (200 per skill, push 167) | 30k | 19/50 | 0/50 | 3/50 | 50/50 | 72/200 |
| act_v2 | stride 16 | none | all | 20k | 6/50 | 0/50 | 2/50 | 50/50 | 58/200 |
| **act_v3** (reported) | **stride 8** | 4 px shift | all | 30k | 32/50 | 3/50 | 14/50 | 48/50 | 97/200 |

v2 also trained for fewer steps (20k vs 30k), so it is not a clean single-factor ablation. Training curves are in `results/train/<run>/train_log.csv` and `results/plots/training_act_v*.png`.

### Planner: 70 hand-labelled instructions (`benchmarks/planner_instructions.jsonl`)

Exact match means the executed skill sequence (the plan if it parses and fits the scene, otherwise a refusal) equals the label. Source: `results/planner/prompt_v1/`, `results/planner/prompt_v2/`.

| planner | all (70) | single (17) | two-step (16) | three-step (8) | ordering (7) | implicit (14) | infeasible (8) | parse-valid |
|---|---|---|---|---|---|---|---|---|
| keyword baseline | 0.80 | 1.00 | 0.94 | 0.88 | 0.29 | 0.50 | 1.00 | 1.00 |
| Qwen2.5-1.5B, prompt v1, free decoding | 0.71 | 0.88 | 0.75 | 0.62 | 0.57 | 0.43 | 1.00 | 0.96 |
| Qwen2.5-1.5B, prompt v2, free decoding | 0.80 | 0.94 | 0.88 | 0.88 | 0.71 | 0.43 | 1.00 | 1.00 |
| prompt v2, constrained to scene objects | 0.70 | 0.94 | 0.88 | 0.88 | 0.71 | 0.43 | 0.12 | 1.00 |
| **prompt v2, constrained to colour vocabulary + scene check** (default) | **0.80** | 0.94 | 0.88 | 0.88 | 0.71 | 0.43 | 1.00 | 1.00 |

Mean planner latency on the RTX 4050 with prompt v2: 1.11 s (default constrained mode), 2.38 s (free decoding). These are single measurements on a shared machine: a later re-run gave identical plans for all 210 predictions but latencies of 1.35 s and 1.68 s, so treat the timings as rough. The LLM does not beat the keyword baseline overall on this benchmark (0.80 vs 0.80); it is better on ordering words ("before", "after", "first") and slightly worse on implicit requests. See Limitations for why the baseline number is optimistic.

### Long-horizon instructions end to end (50 trials, 2–3 skills each)

Each trial is a templated instruction such as "open the drawer, put the green cube in the bin, then stack the red cube on the yellow cube". Success means every ground-truth goal holds in the final state. The four configurations run on the same 50 seeds and separate planner errors from policy errors. Source: `results/long_horizon/summary.json`, `trials.jsonl`.

| configuration | plan | executor | instruction success | goals completed |
|---|---|---|---|---|
| oracle+expert | ground truth | scripted expert | 46/50 (0.92) | 0.96 |
| llm+expert | LLM | scripted expert | 31/50 (0.62) | 0.80 |
| oracle+policy | ground truth | ACT v3 | 3/50 (0.06) | 0.40 |
| **llm+policy** (full system) | LLM | ACT v3 | **2/50 (0.04)** | 0.37 |

The LLM's plan matched the label in 33/50 instructions (0.66). All 17 wrong plans contain a `pick_place` that the instruction did not ask for. The model copies the first step's pattern: in 8 plans the extra `pick_place` replaces a later skill, in 7 it is inserted before the stack or push (sometimes with the stack arguments swapped), and in 2 it repeats cubes already placed. With the scripted expert executing, planner errors cost 15 of 50 instructions (46/50 with oracle plans vs 31/50 with LLM plans). The full system is limited mainly by the policy: chaining 2–3 skills at the per-skill rates above leaves few complete successes, although about 40% of individual goals are reached. The first run of this evaluation showed llm+expert at 27/50 because of a bug in the expert: a second cube dropped onto the first at the bin centre ended up above the rim. That run is kept in `results/long_horizon_before_bin_fix/`. The expert now drops into a free corner, single-skill expert results are identical, and the policy rows did not change.

![long-horizon](results/plots/long_horizon.png)

### Dataset

767 successful scripted episodes, 56,737 frames at 10 Hz (200 per skill, 167 for push), 77.7 MB in LeRobot v3.0 format. 490 episodes carry DART-style action noise (σ = 8 mm) and 235 start after a random earlier skill. Expert success during collection, noise included: pick_place 0.87, stack 0.87, push 0.51, open_drawer 0.99 (`results/data/collection_stats.json`, `results/data/dataset_card.md`).

## How to run

Tested on Ubuntu 24.04 (WSL2), Python 3.12, an RTX 4050 Laptop GPU (6 GB) for training, and
software (llvmpipe) EGL rendering.

```bash
git clone https://github.com/polagoni-m/vla-manipulation && cd vla-manipulation
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,llm]"          # mujoco, torch, lerobot[dataset]==0.7.1, transformers
bash scripts/fetch_assets.sh              # Franka Panda from mujoco_menagerie (pinned commit)
export MUJOCO_GL=egl                      # or osmesa
pytest -q                                 # 48 unit tests; no LLM download (stubbed)

# 1. demonstrations -> LeRobot dataset in ~/data/vla/demos_v1 (about 25 min with 4 CPU workers)
python scripts/collect_demos.py --config configs/collect.yaml
python scripts/dataset_card.py --root ~/data/vla/demos_v1 --out results/data
# 2. train ACT. Final model (v3) took 74 min on the RTX 4050 (CPU shared with other jobs), peak 1.6 GB VRAM
python scripts/train_policy.py --config configs/train_act.yaml                 # v3: stride 8, shift aug
python scripts/train_policy.py --config configs/train_act_v1.yaml              # v1: stride 16
python scripts/train_policy.py --config configs/train_act_v2.yaml              # v2: stride 16, no aug, 20k steps
python scripts/train_policy.py --config configs/train_act_v1.yaml --max-episodes-per-skill 50 \
    --out-dir ~/data/vla/ckpt/act_n50 --log-dir results/train/act_n50
# 3. per-skill evaluation, 50 seeded trials per skill
python scripts/eval_policy.py --controller expert --out results/eval/expert
python scripts/eval_policy.py --controller policy --ckpt ~/data/vla/ckpt/act_v3/last.pt --out results/eval/act_v3
python scripts/eval_policy.py --controller policy --ckpt ~/data/vla/ckpt/act_n50/last.pt --out results/eval/act_v1_n50
python scripts/grounding_probe.py --ckpt ~/data/vla/ckpt/act_v3/last.pt --out results/diagnostics/grounding_act_v3.json
# 4. planner benchmark (downloads Qwen2.5-1.5B-Instruct, about 3 GB, no login)
python scripts/eval_planner.py --prompt v1 --out results/planner/prompt_v1
python scripts/eval_planner.py --prompt v2 --modes free,constrained_scene,constrained_vocab --out results/planner/prompt_v2
# 5. long-horizon instructions end to end (also writes GIFs to results/long_horizon/gifs, git-ignored)
python scripts/run_long_horizon.py --ckpt ~/data/vla/ckpt/act_v3/last.pt \
    --configs llm+policy,oracle+policy,llm+expert,oracle+expert --out results/long_horizon
# 6. plots and results/RESULTS.md
python scripts/make_report.py
```

Datasets, checkpoints and model weights stay outside the repo (`~/data/vla`, `~/models/hf`).

## Contact-rich environment suite and failure-mode study

A separate, smaller suite (`src/vlam/contact/`) for studying contact dynamics rather than
learning: three contact-heavy tasks on the same menagerie Panda, each with a
`reset / step / obs / reward / success` API, a scripted baseline, seeded domain randomisation,
and a batched MJX (JAX) rollout path that runs the same controller on the GPU.

| task | contact problem | nominal success (CPU, 50 seeds) | full DR (50 seeds) |
|---|---|---|---|
| peg-in-hole | 20 mm square peg, **0.5 mm radial clearance**, 3 mm chamfer | 50/50 | 34/50 |
| 3-block stack | 40 mm cubes, grasp, place, release, settle | 50/50 | 49/50 |
| drawer | slide joint, damping 5 N·s/m, frictionloss 2 N | 50/50 | 50/50 |

These rates are 50-episode samples with the suite's default mass randomisation
(`mass_mode="mass_only"`). Larger samples and a corrected mass mode are in the next section.

The contact parameters of every geom (condim, friction, solref, solimp, margin) are in one
table (`scenes.py::CONTACT`) and documented in the study. Domain randomisation covers friction,
mass, damping, drawer frictionloss, servo gain, timestep jitter, object pose and block yaw;
every episode's draw is logged and can be replayed bit-identically on CPU.

**The study, with plots and a symptom → cause → fix table: [`docs/failure_modes.md`](docs/failure_modes.md).**
Key results (all from `results/contact_suite/`):

- **dt × solver × iterations** (2160 episodes): with Newton/20 every task succeeds up to
  dt = 10 ms; at 20 ms peg and stack succeed 0/10 and penetration reaches 33 mm. One solver
  iteration breaks stacking for every solver, and in a passive tower Newton/CG with one
  iteration *created* energy without producing NaN.
- **Soft contacts:** with MuJoCo's default solref (0.02 s) a cube passes through a 4 mm wall at
  5 m/s even at dt = 0.5 ms; with 0.004 s it bounces up to 10 m/s for dt ≤ 5 ms. With the
  `refsafe` clamp off, timeconst ≤ 1·dt blew up the tower; with it on, asking for a stiffer
  contact at dt = 10 ms changed nothing.
- **Peg jamming:** at the nominal μ = 0.3 a held 1 mm lateral error jams the peg on the
  chamfer; at μ ≥ 0.6, 0.5 mm does. The 16 peg failures under full DR were traced by replay to
  the servo-gain factor (gravity compensation assumes the nominal gain); a 5 mm integral clamp
  fixes them (50/50).
- **Determinism:** CPU MuJoCo was bit-identical across runs and processes (12/12).
  MJX was bit-identical run to run on the JAX CPU backend, and on the GPU only with
  `--xla_gpu_deterministic_ops=true` (by default one of three task batches differed on a rerun, and all three in a second, independent run, `mjx_gpu_default_rerun.json`;
  non-deterministic GPU reductions are the likely cause, inferred from the flag's effect).
  On every backend the same env gave different bits in a batch of a different size.
- **MJX vs CPU:** same seeds, same controller, 8 envs per task: success matched 8/8 in every
  configuration; final task-state divergence stayed below 0.3 mm. The early arm
  divergence (9e-4 rad after one 20 ms tick, even in float64) was traced to `implicitfast` with
  actuator force limits: with Euler or without force limits, float64 MJX matched C MuJoCo to
  round-off (about 1e-16 rad after one tick, under 1e-12 rad over the peg episode). This fits
  the MuJoCo 4.1.0 sources: C MuJoCo drops force-clamped actuators from the implicit velocity
  derivative (`mjd_actuatorDerivSkip`), MJX's `deriv_smooth_vel` does not.
- **Throughput** (shared RTX 4050 Laptop GPU): MJX reached 52k–98k physics steps/s at
  N = 1024 envs, above one CPU process (30k–44k) but below 6 CPU processes (110k–171k); at
  N = 1 it ran 160–271 steps/s.

```bash
pip install -r requirements-contact.txt          # mujoco, mujoco-mjx, jax (CPU or CUDA build)
pytest -q tests/test_contact_suite.py            # 18 tests, CPU only, about 35 s
python scripts/contact_suite/baselines.py        # nominal / full / one-factor DR success
python scripts/contact_suite/sweep_solver.py     # dt x solver x iterations (2160 episodes, parallel workers)
python scripts/contact_suite/instability.py      # tunnelling, peg jamming, drawer, ramp creep
python scripts/contact_suite/solref_sensitivity.py
python scripts/contact_suite/replay_debug.py     # replay every failed DR episode, one factor at a time
python scripts/contact_suite/determinism.py --mode cpu
python scripts/contact_suite/mjx_agreement.py --backend gpu
python scripts/contact_suite/mjx_root_cause.py   # fp64 C vs MJX, per integrator
python scripts/contact_suite/mjx_throughput.py
python scripts/contact_suite/make_report.py      # plots + results/contact_suite/tables.md
```

Caveats: simulation only; the baselines are scripted controllers reading privileged state, not
learned policies; seed counts per cell are small (5–50); wall times come from a shared laptop
(12 CPU cores, a 6 GB RTX 4050 with other jobs on it, MJX memory capped at 22%). The arm links
of the MJX Panda model do not collide; only the hand and fingertip pads do.

<!-- gpu-scale:begin -->

## Batched GPU simulation of the contact tasks

**MuJoCo Warp simulates the three contact tasks at 1.6–5.0 million physics steps per second on a
laptop GPU, 3.8–5.7 times a tuned 12-process C MuJoCo pool, with success rates within 0.27 percentage points
of C MuJoCo on 73,728 matched episodes.** The speeds are for complete environments: controller,
domain randomization, observation, reward and per-environment reset included.

A later repeat gave lower rates for the CPU pool: peg-in-hole 637k instead of 876k (-27.3 %), 3-block stack 325k instead of 413k (-21.2 %), drawer 646k instead of 765k (-15.5 %). The higher first values are kept as the reference, which favours the CPU. The cause of the difference was not established. The MuJoCo Warp rates repeated within 2.7 %.

![64 of 4,096 peg-in-hole environments](results/gpu_scale/media/peg_in_hole_grid.gif)

`src/vlam/scale/` runs the same three tasks behind one interface on three backends: C MuJoCo on
worker processes, MJX (JAX) and MuJoCo Warp.

| task | CPU pool, best | MuJoCo Warp, best | MJX, best | Warp / CPU | MJX / CPU | Warp passes the CPU pool's best at |
|---|---|---|---|---|---|---|
| peg-in-hole | 876k (12 workers, 768 envs) | 5.01M (8,192 envs) | 87k (1,024 envs) | **5.7x** | 0.10x | 256 |
| 3-block stack | 413k (12 workers, 1,536 envs) | 1.56M (2,048 envs) | 107k (4,096 envs) | **3.8x** | 0.26x | 128 |
| drawer | 765k (12 workers, 1,536 envs) | 4.04M (8,192 envs) | 303k (4,096 envs) | **5.3x** | 0.40x | 256 |

![Throughput against number of environments](results/gpu_scale/figures/scaling.png)

- **Where the GPU loses**: with up to 128, 64 and 128 environments (peg, stack, drawer) the CPU pool is faster,
  and MJX on JAX stays below the pool's best at the three sizes measured (1, 1,024 and 4,096).
- **Checked against C MuJoCo before measuring speed**: contacts and penetration at identical states,
  short-horizon state error, energy, and paired episode outcomes.
- **Randomized world-fixed bodies keep their collision geometry.** MuJoCo Warp fixes the pose of
  such geoms when the data is created; the environment updates them at every reset, and a
  regression test covers it.
- **No dropped contacts.** Buffer overflow is recorded per episode. No episode in the scaling and
  robustness runs overflowed.
- **Before and after** each optimization, speed is reported together with task success.
- **Robustness maps** of the scripted controllers over 24,576 randomized episodes per task, with the
  same episodes run in C MuJoCo.
- **Larger samples of the rates in the previous section**, from the same first seed and with full
  randomization: peg-in-hole 60.3 % (58.2–62.4 %, 2,048 episodes), which supersedes 34/50; stacking
  94.5 % as published and 100.0 % with mass-derived constants that follow the randomized mass; drawer 100.0 %.
- **Tests** run without a GPU, and 31 of 31 bugs planted on purpose are caught.

Design, correctness, bottlenecks, negative results and limits: [`docs/gpu_scale.md`](docs/gpu_scale.md).
Simulation on one laptop (AMD Ryzen 5 8645HS, NVIDIA GeForce RTX 4050 Laptop GPU). All durations are measured with
`CLOCK_MONOTONIC_RAW`, because the default timers ran slow under WSL2 (by 1.9 % at worst during
this session). The steps/s in the previous section predate that and are not comparable.

```bash
pip install -r requirements-gpu-scale.txt
pytest -q tests/test_scale_params.py tests/test_scale_env.py      # no GPU needed
python scripts/gpu_scale/benchmark.py sweep --tasks drawer --backends cpu,warp --sizes 1024 --workers 12 --out outputs/try.json
```

<!-- gpu-scale:end -->

## Repository layout

```
src/vlam/envs/      scene (MjSpec), DLS IK, TabletopEnv, tasks + success detectors
src/vlam/expert/    closed-loop scripted expert (phase machine)
src/vlam/data/      demo rollouts, LeRobot writer/reader
src/vlam/policy/    ACT model, chunk dataset, text encoder, closed-loop runner
src/vlam/planner/   prompt + LLM backend, grammar-constrained decoding, schema/scene validation, keyword baseline
src/vlam/eval/      skill execution + failure categorisation
src/vlam/contact/   contact suite: MJCF scenes, scripted controller, env API, DR, MJX rollout, probes
scripts/contact_suite/  contact-suite experiments and report
docs/failure_modes.md   contact failure-mode study
src/vlam/scale/     batched environments: C MuJoCo workers, MJX, MuJoCo Warp
scripts/gpu_scale/  correctness, scaling, before/after, robustness map, planted-bug check
docs/gpu_scale.md   batched simulation: design, correctness, scaling, limits
scripts/            collect / train / eval / planner / long-horizon / report
benchmarks/         70 hand-labelled planner instructions
configs/            YAML configs for collection and training
tests/              pytest suite (env, expert, success detectors, dataset round-trip, policy, planner)
results/            metrics, logs, plots, GIFs (results/contact_suite/ for the contact study)
```

## Design decisions and trade-offs

- **MuJoCo with `MjSpec`, one scene for all skills.** The table, three cubes, bin, drawer and push pad are built in code around the unmodified menagerie Panda (`src/vlam/envs/scene.py`). The bin and drawer frame are static bodies that are moved per episode through `model.body_pos`, so randomising the layout needs no recompile. Rendering uses software EGL (llvmpipe). Shadows are off because they made rendering about 30x slower on the CPU renderer.
- **Action space: absolute TCP position + gripper at 10 Hz.** The policy outputs `[x, y, z, grip]`, and damped-least-squares IK with a null-space posture term (`ik.py`) turns that into joint position targets over 50 physics substeps. Four numbers per step are easy to learn and to read, and the expert, the policy and the dataset share one interface. The cost is that orientation is fixed (top-down) and IK, not the policy, handles redundancy.
- **Closed-loop scripted expert with DART-style noise.** The expert is a phase machine over TCP waypoints that re-reads privileged object poses every step. During collection, 70% of attempted episodes add Gaussian noise (σ = 8 mm) to the executed action while the expert keeps labelling the clean correction, so the data contains recoveries from states the expert alone would not visit. 35% of attempts start after a random earlier skill (a cube already in the bin, the drawer already open), so the policy sees the states it meets inside long-horizon instructions. Failed attempts are discarded, so 490 of the 767 kept episodes are noised and 235 are pre-conditioned. When the bin already holds a cube, the expert drops the next one into a free corner. This fix came after the long-horizon evaluation exposed the bug; the demos predate it. Because of the bug, every collected pick_place that started with a cube already in the bin failed and was discarded, so the dataset contains no demonstration of placing into an occupied bin (prior/task pairs in the dataset's `meta/vlam_episodes.jsonl`). The policy was never taught this case. Re-collecting with the fixed expert is a next step. The push skill was the hardest to script; a pusher height sweep is in `results/expert_tuning/push_height_sweep.json`.
- **Official LeRobot writer instead of a look-alike layout.** `lerobot==0.7.1` installed cleanly in Python 3.12, so the demos are written with `LeRobotDataset.create/add_frame/save_episode` (format v3.0: parquet + AV1 video + `meta/stats.json`). The training loader reads parquet and decodes the videos by timestamp. One AV1 packet in the wrist video was corrupt (frame 14199 of 56,737). The decoder fills it with the nearest decodable frame and records it in every training summary (`undecodable_frames_filled`), rather than failing or skipping silently.
- **ACT, written here in PyTorch, conditioned on language.** CVAE transformer (4 encoder and 4 decoder layers, d = 256), chunks of 20 actions, temporal ensembling at run time (m = 0.01). Language enters twice: the frozen MiniLM sentence embedding is a token in the transformer encoder, and it FiLM-modulates the ResNet-18 feature maps, so the visual features themselves depend on which cube the instruction names. The KL term collapsed to about 0.005 (`results/train/*/train_log.csv`), so the latent carries almost no information and the policy acts as a deterministic chunk predictor. This is expected with unimodal scripted demos.
- **What the policy variants showed** (same 50 seeds per skill; see the ablation table). v1 (ResNet-18 to layer3, stride 16) learned the drawer (50/50) but mostly missed grasps. A grounding probe (`scripts/grounding_probe.py`: same layout, one instruction per cube, record where the gripper first drops below 5 cm) showed that v1 went for the named cube in 46/60 probes and landed a median 3.0 cm from it (`results/diagnostics/grounding_act_v1.json`). It mostly understood which cube was meant but localised it too coarsely. v2 removed the random-shift augmentation to test whether augmentation blurred localisation. It made things worse (58/200 vs 72/200), so augmentation stays. v3 stops the backbone at layer2 (stride 8, a 12x12 feature grid instead of 6x6 for 96x96 images) and applies FiLM after layer1. It is the best variant (97/200) and is the reported model. On the same probe it chose the named cube in 60/60 cases, at a median 2.4 cm (`results/diagnostics/grounding_act_v3.json`); with a 4 cm cube, that is still often not enough for a clean grasp. Training on 50 instead of about 200 demos per skill (v1 settings) dropped pick-and-place from 19/50 to 1/50.
- **Planner: few-shot LLM, grammar-constrained decoding, validation.** Qwen2.5-1.5B-Instruct runs locally with greedy decoding. In constrained mode a regex grammar over the plan JSON is enforced token by token (`grammar.py`): at each step only tokens that keep the output a valid prefix are allowed, so every output parses. Two grammars were compared. Restricting colours to the objects in the scene makes the model unable to say "this object isn't here", so it substitutes another cube (infeasible accuracy 0.12). Restricting colours to the whole vocabulary and then checking the plan against the scene lets the validator refuse an infeasible request (infeasible accuracy 1.00). The second option is the default.
- **Evaluation protocol.** Skill evaluation uses seeds 100000+ (never used for data or tuning) and 50 trials per skill, with 95% Wilson intervals. Success detectors read simulator state. Each failure is put in one category (`grasp_missed`, `dropped_or_misplaced`, `wrong_object`, `no_contact`, `push_off_target`, `handle_missed`, `partial_open`) from the trace (`src/vlam/eval/rollout.py`). Long-horizon instructions are scored on the scene's final state against the ground-truth goals, so a wrong plan counts as a failure even if every skill succeeds.

## Limitations

- **Simulation only.** No physical robot was used for data, training or evaluation. There is no domain randomisation of lighting, textures or camera pose, and no real images.
- **The learned policy is far below the expert.** 97/200 against 195/200. Stacking is the weakest skill (3/50): it needs centimetre accuracy twice, and 42 of its 47 failures are missed grasps. Pushing is 14/50. A 96x96 image, 767 demos and 30k training steps are small for this precision.
- **Long-horizon success compounds.** Per-skill success multiplies across 2–3 skills, so the planner + learned policy chain is weak end to end (see the long-horizon table). There is no re-planning or retry; one failed skill fails the instruction. The demos contain no placement into an already-occupied bin (see Design decisions), and that case occurs in long-horizon instructions with two pick_place steps.
- **The final model was chosen on the evaluation seeds.** v1, v2 and v3 were all scored on the same 200 evaluation episodes, and v3 was picked because it scored best. There is no separate validation-rollout split, so the v3 number is slightly optimistic. The differences between variants (72 vs 58 vs 97 of 200) are larger than the Wilson intervals, but they come from a single training seed each; seed-to-seed variance was not measured.
- **Planner benchmark caveats.** The 70 instructions, their labels and the keyword baseline were all written by the same person, so the baseline is tuned to that phrasing and its score is optimistic. Prompt v2 was written after reading prompt v1's errors on the same 70 instructions, so v2's scores are optimistic too (there is no held-out split). Two of v2's added few-shot examples (a "before ..." ordering instruction and a tower instruction) have the same shape as benchmark categories v1 got wrong, though different wording and colours. The LLM is a 1.5B model used few-shot. Its weakest category is implicit instructions such as tower building or "all except" (0.43).
- **Language generalisation is barely tested for the policy.** Skill evaluation uses the canonical phrasing, one of the three training paraphrases. The planner maps free text to canonical skills, so the policy never sees new wording.
- **Only ACT was trained.** Diffusion Policy (or any other action head) was not implemented or compared; it is listed under Next steps.
- **Scripted demonstrations.** They are smoother and more consistent than human teleoperation, so results do not transfer directly to human-demo datasets.
- **Small skill library.** Four skills with a fixed top-down gripper. The drawer is a simplified open-top tray with a handle post.
- **Success detectors read privileged simulator state.** They are for evaluation only; a physical setup would need perception-based success checks instead.

## Next steps

- Re-collect demos with the fixed expert, so placing into an occupied bin is covered, and retrain.
- Re-plan on failure: feed per-skill success or failure back to the planner (Inner Monologue style) and retry.
- Diffusion Policy or flow-matching action head on the same data and protocol, to compare with ACT.
- Fine-tune a small pretrained VLA (for example LeRobot's SmolVLA) on the same LeRobot dataset, to get a real VLA baseline.
- Domain randomisation (lighting, textures, camera pose) and held-out paraphrases, to test robustness and language generalisation.
- A learned termination signal instead of fixed per-skill time budgets.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.

## Licenses and attribution

- This repository: MIT (see `LICENSE`).
- Franka Emika Panda MJCF and meshes: [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache-2.0. They are fetched by `scripts/fetch_assets.sh` and not redistributed here.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and MJX, [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [NVIDIA Warp](https://github.com/NVIDIA/warp), [JAX](https://github.com/jax-ml/jax): Apache-2.0.
- [LeRobot](https://github.com/huggingface/lerobot) (dataset format and writer, `lerobot==0.7.1`): Apache-2.0.
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct): Apache-2.0. Downloaded at run time, not redistributed.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): Apache-2.0.
- ACT architecture: Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware", RSS 2023 ([paper](https://arxiv.org/abs/2304.13705), [reference code](https://github.com/tonyzhaozh/act), MIT). The implementation in `src/vlam/policy/act.py` is a separate PyTorch implementation of that architecture, with language conditioning added.
- ResNet-18 ImageNet weights: torchvision (BSD-3-Clause).
