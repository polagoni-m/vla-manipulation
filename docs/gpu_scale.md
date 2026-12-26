# Batched GPU simulation of the contact tasks

The three contact tasks of this repository (peg-in-hole, three-block stack, drawer) as batched
environments with one interface over three physics backends: C MuJoCo on a pool of worker
processes, MJX (JAX) and MuJoCo Warp. This document covers how they are built, how they were
checked against C MuJoCo, how fast they run and why, and what a large batch of episodes says
about the scripted controllers.

Every measured number below is filled in from the files in `results/gpu_scale` by
`scripts/gpu_scale/render_docs.py`, and a test fails when text and results differ.

**Results**

- **Speed.** MuJoCo Warp runs the complete environments at 5.01M (peg), 1.56M (stack) and 4.04M
  (drawer) physics steps per second: 5.7x, 3.8x and 5.3x the fastest C MuJoCo pool found on the same laptop. A later repeat gave lower rates for the CPU pool: peg-in-hole 637k instead of 876k (-27.3 %), 3-block stack 325k instead of 413k (-21.2 %), drawer 646k instead of 765k (-15.5 %). The higher first values are kept as the reference, which favours the CPU. The cause of the difference was not established. The MuJoCo Warp rates repeated within 2.7 %.
- **Agreement.** On 73,728 matched episodes, success rates differ from C MuJoCo by +0.20 (+0.12 to +0.27) percentage points for the
  peg, +0.01 (-0.04 to +0.06) for the stack and +0.00 (-0.01 to +0.01) for the drawer (95 % intervals in brackets).
- **Where the GPU loses.** MJX on its JAX implementation, measured with 1, 1,024 and 4,096 environments,
  stays below the CPU pool's best rate on all three tasks (0.10x, 0.26x, 0.40x). With up to 128, 64 and 128 environments MuJoCo Warp is
  slower than the pool's best rate (it is ahead from 256, 128 and 256 on), and with one environment it is 8 to 11 times slower than a single CPU process.
- **What it was used for.** Maps of where each scripted controller works, over 24,576 randomized
  episodes per task (section 6).

## Scope

- Simulation in MuJoCo. No physical robot is involved, and nothing here measures how a result
  would transfer to one.
- One laptop: AMD Ryzen 5 8645HS w/ Radeon 760M Graphics (12 threads) and
  NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB, driver 610.91), Ubuntu 24.04 under WSL2.
  Ratios between CPU and GPU depend on both parts.
- State-based environments: no cameras or rendering in the loop.
- The controllers are scripted and read the simulator state. They are not learned.
- In the Panda model used here (the MJX variant of MuJoCo Menagerie) the hand and fingertips
  collide; the arm links do not.
- Versions: mujoco 4.1.0, mujoco-mjx 4.1.0, mujoco-warp 4.1.0, warp-lang 1.20.1, jax 0.12.1, numpy 2.5.5.

## 1. Interface

```python
from vlam.scale import make_env

env = make_env("peg_in_hole", "warp", num_envs=4096, seed=0, ranges="full")   # or "cpu", "mjx"
obs = env.reset()
out = env.step()                    # scripted controller; env.step(action) for your own policy
out.obs, out.reward, out.done, out.success, out.episode
records = env.run_episodes(10_000)  # one record per episode, with failure flags
```

| part | where | what it does |
|---|---|---|
| task description | `scale/model.py` | compiled model, plan tables, home configuration, map from episode parameters to model fields |
| sampling | `scale/params.py` | counter-based generator, ranges |
| controller, observation, reward, success | `scale/batched.py` (NumPy and JAX), `scale/warp_kernels.py` (Warp) | same definitions as the single-environment suite |
| backends | `scale/cpu_env.py`, `scale/mjx_env.py`, `scale/warp_env.py` | reset, step, auto-reset, episode records |

Choices that matter for correctness at scale:

- **An episode is a pure function of `(seed, episode id)`.** Parameters come from a PCG hash of
  those two integers, with identical random bits in NumPy, JAX and Warp. Environment `i` of `N` runs
  episodes `i, i+N, i+2N, ...`, so an episode id names the same episode on every backend and at
  every batch size. That is what makes paired comparison and replay possible.
- **Auto-reset happens inside the step**, per environment. The record of the finished episode is
  written to a ring buffer on the device; reading it late raises an error instead of losing records.
- **Resets write known kinematics.** Every episode starts from the same arm pose, so the poses the
  first controller call reads are constants. No forward pass is needed (section 5).
- **The scripted plan is a table per control tick**, computed once in float64. Deciding in float32
  whether tick time 1.8 s lies before the waypoint at 1.8 s could move the gripper command by one
  tick between backends.
- **Failures are data.** Instability, buffer overflow and the solver's iteration cap are flags in
  every episode record.

Control runs at 50 Hz with 10 physics steps of 2 ms per control step, Newton solver with 20
iterations, `implicitfast`, pyramidal friction cones. All backends are given the same options. One of
them is changed by the library: MuJoCo Warp raises the solver tolerance from 1e-8 to 1e-6, the value
its authors consider suitable for float32 (`mujoco_warp/_src/io.py`, line 834).

## 2. Backend choices

- **C MuJoCo** (float64) is the reference and the CPU baseline. Persistent workers, shared memory,
  one `mj_step(model, data, 10)` call per control tick, controller and rewards vectorized over the
  worker's environments.
- **MJX, JAX implementation.** It allocates a slot for every possible contact, so nothing can
  overflow, and every step pays for all slots: the peg task has
  570 constraint rows per environment in MJX, while MuJoCo Warp needed at most
  57 in 65,536 episodes.
- **MuJoCo Warp**, used directly rather than through MJX. Contacts are generated as they occur into
  fixed buffers. Direct use gives access to the overflow bits, the solver's early exit, and one
  CUDA graph that holds the whole control tick, including controller and conditional reset.

Box contacts: MuJoCo Warp's default for box pairs is an iterative GJK/EPA routine with up to 4
contacts. C MuJoCo uses an analytic box routine with up to 8. MuJoCo Warp has that routine too,
selected with the `NATIVECCD` disable flag, and it is used here because it was both closer to C
MuJoCo and faster (sections 3 and 5). C MuJoCo stays the reference. MuJoCo Warp still differs from it in

- float32 arithmetic, and the order in which contacts and constraint rows are processed,
- the solver tolerance (1e-6 instead of 1e-8),
- the solver's starting point: always the previous solution, where C MuJoCo takes the better of that
  and the unconstrained acceleration,
- the force it integrates: the product M·qacc, where C MuJoCo uses the sum of smooth and constraint
  forces. The two are equal once the solver has converged (section 5).

## 3. Correctness

### Same states, same actuator commands

States were taken every 20 control ticks along 32 randomized C MuJoCo episodes per task. Each backend was
set to those states, its contacts compared, then stepped with the recorded commands.

| task | backend | arm error after 1 tick, rad (median / max) | after 25 ticks | object error after 25 ticks, mm | object acceleration error above 1, share of states | states with equal contact count | largest penetration difference, mm |
|---|---|---|---|---|---|---|---|
| peg-in-hole | C MuJoCo restarted | 0 / 0 | 0 / 0 | – | – | 61/61 | 0 |
| peg-in-hole | MuJoCo Warp | 2.1e-07 / 0.0023 | 3.7e-07 / 0.0018 | – | – | 59/61 | 0.00018 |
| peg-in-hole | Warp, GJK boxes | 2.1e-07 / 0.0011 | 3.7e-07 / 0.0018 | – | – | 59/61 | 0.00019 |
| peg-in-hole | MJX | 5.3e-07 / 0.0023 | 1.7e-06 / 0.017 | – | – | 0/66 | 0.026 |
| 3-block stack | C MuJoCo restarted | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 % | 864/864 | 0 |
| 3-block stack | MuJoCo Warp | 2.1e-07 / 7.2e-07 | 3.1e-07 / 1.7e-05 | 0.00026 / 0.16 | 0.00 % | 864/864 | 0.00021 |
| 3-block stack | Warp, GJK boxes | 2.1e-07 / 7.2e-07 | 3.1e-07 / 1.6e-05 | 0.0025 / 0.48 | 24.77 % | 505/864 | 0.0074 |
| 3-block stack | MJX | 4.3e-07 / 2.7e-06 | 1.2e-06 / 7.1e-05 | 0.0043 / 1.5 | 23.26 % | 484/864 | 0.0095 |
| drawer | C MuJoCo restarted | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 % | 320/320 | 0 |
| drawer | MuJoCo Warp | 2.1e-07 / 5.1e-06 | 3.8e-07 / 6.6e-05 | 5e-05 / 0.039 | 0.00 % | 314/320 | 0.00019 |
| drawer | Warp, GJK boxes | 2.1e-07 / 5.1e-06 | 3.9e-07 / 6.6e-05 | 5e-05 / 0.037 | 0.00 % | 314/320 | 0.00018 |
| drawer | MJX | 1e-05 / 4.3e-05 | 3.5e-05 / 0.00036 | 0.0061 / 0.29 | 1.12 % | 19/320 | 0.0073 |

"C MuJoCo restarted" is C MuJoCo itself put through the same procedure.
For the stack, MuJoCo Warp with the analytic box routine has the same number of contacts as C
MuJoCo in 864 of 864 states, and the block accelerations differ by at most 0.061 (m/s² or rad/s²).
With its default box routine the count agrees in 505 of 864 states, and in 25 % of them a block
acceleration differs by more than 1. MJX uses a different contact set as well. The next
table shows what this means for whole episodes.

### Task success on the same episodes

256 episodes per cell. In brackets: episodes whose outcome differs from C MuJoCo.

| task | ranges | C MuJoCo | MuJoCo Warp | Warp, GJK boxes | MJX | C, moved 1e-7 m |
|---|---|---|---|---|---|---|
| peg-in-hole | nominal | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |
| peg-in-hole | full | 139/256 | 138/256 (1) | 141/256 (6) | 138/256 (3) | 139/256 (0) |
| peg-in-hole | wide | 97/256 | 97/256 (0) | 98/256 (3) | 95/256 (4) | 97/256 (0) |
| 3-block stack | nominal | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |
| 3-block stack | full | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |
| 3-block stack | wide | 249/256 | 250/256 (1) | 251/256 (4) | 245/256 (6) | 249/256 (0) |
| drawer | nominal | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |
| drawer | full | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |
| drawer | wide | 256/256 | 256/256 (0) | 256/256 (0) | 256/256 (0) | 256/256 (0) |

The last column is C MuJoCo with the object moved by 1e-7 m, about one float32 rounding error. It
shows how many episodes are decided by rounding in the reference itself. In all
6,912 episodes of this table on the GPU backends there were 0 buffer overflows and 0 unstable
episodes. Section 6 repeats the paired comparison on a much larger sample.

### Energy

Three blocks resting as a tower for 5 s, and three blocks dropped from 5 cm. A resting tower must
neither gain energy nor creep.

| backend | tower energy, mJ | largest rise, mJ | top block shift, mm | final speed (m/s, rad/s) | drop energy, mJ | largest rise, mJ |
|---|---|---|---|---|---|---|
| C MuJoCo | 88.290 → 88.060 | 0.16 | 0.0000 | 2.6e-08 | 103.01 → 29.36 | 4.9 |
| MuJoCo Warp | 88.290 → 88.060 | 0.14 | 0.0000 | 1e-06 | 103.01 → 29.36 | 4.9 |
| Warp, GJK boxes | 88.290 → 88.028 | 0.14 | 0.0000 | 0.0027 | 103.01 → 29.36 | 4.9 |
| MJX | 88.290 → 88.066 | 0.024 | 0.0000 | 1.2e-06 | 103.01 → 29.36 | 4.9 |
The tower loses a little energy while it settles into its contacts and then stays in place on every backend.

### Static geometry and randomized bodies

MuJoCo Warp computes the world pose of geoms on world-fixed bodies once, in `make_data` (version
4.1.0, `mujoco_warp/_src/smooth.py`, lines 212-215: "for such static geoms, geom_xpos and
geom_xquat are computed only once during make_data"). If `body_pos` of such a body changes later,
the body and its sites move and its collision geometry does not.

- **Symptom.** The peg task randomizes the position of a world-fixed socket this way. Without
  further measures the controller aims at a socket that is somewhere else for the contact solver:
  nominal success collapses and penetrations of several millimetres appear, with no overflow, no
  instability and no error message.
- **What the code does.** `place_static_geoms` in `warp_kernels.py` rewrites those geom poses at every
  reset.
- **Test.** `test_static_collision_geometry_follows_the_randomized_body` compares the collision
  geometry with C MuJoCo after randomization, and fails when the kernel is removed (one of the
  planted bugs in `mutations.json`).

### Relation to the published single-environment suite

The batched C MuJoCo backend reproduces `ContactEnv` in every observation and reward
(`test_cpu_backend_reproduces_contact_env`, tolerance 1e-7). The published success rates are
50-episode samples. Running 2,048 episodes from the same first seed, with the same "full" ranges:

| task | mass mode | first 50 seeds | all seeds (95 % interval) | unstable | episodes gained / lost against published |
|---|---|---|---|---|---|
| peg-in-hole | `mass_only` (published) | 34/50 | 1,235/2,048 = 60.3 % (58.2–62.4 %) | 0 | – |
| peg-in-hole | inertia scaled, constants nominal | 34/50 | 1,235/2,048 = 60.3 % (58.2–62.4 %) | 0 | 0 / 0 |
| peg-in-hole | constants updated, inertia nominal | 34/50 | 1,235/2,048 = 60.3 % (58.2–62.4 %) | 0 | 0 / 0 |
| peg-in-hole | `consistent` | 34/50 | 1,235/2,048 = 60.3 % (58.2–62.4 %) | 0 | 0 / 0 |
| 3-block stack | `mass_only` (published) | 49/50 | 1,935/2,048 = 94.5 % (93.4–95.4 %) | 111 | – |
| 3-block stack | inertia scaled, constants nominal | 49/50 | 1,935/2,048 = 94.5 % (93.4–95.4 %) | 110 | 0 / 0 |
| 3-block stack | constants updated, inertia nominal | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | 113 / 0 |
| 3-block stack | `consistent` | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | 113 / 0 |
| drawer | `mass_only` (published) | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | – |
| drawer | inertia scaled, constants nominal | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | 0 / 0 |
| drawer | constants updated, inertia nominal | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | 0 / 0 |
| drawer | `consistent` | 50/50 | 2,048/2,048 = 100.0 % (99.8–100.0 %) | 0 | 0 / 0 |

- **Peg-in-hole.** The first 50 seeds still give the published 34/50. The larger sample
  supersedes it. The task has no randomized object mass, so the mass mode changes nothing. The
  256 episodes of the table above are the first of the 2,048 batched ones;
  against the remaining 1,792 they differ by z = -1.87, within sampling error.
- **Stacking.** 111 of the 113 failures are numerical instabilities, explained below.
- **Drawer.** 0 episodes changed their outcome between `mass_only` and `consistent`.

### Correction: randomized mass in the published suite

`docs/failure_modes.md` says that `mj_setConst` is not run again after a mass is changed. This is
what follows from it. MuJoCo derives 4 arrays that affect the motion from the masses at compile time
(`body_subtreemass`, `body_invweight0`, `dof_invweight0`, `dof_M0`), and
editing `body_mass` in a compiled model leaves all of them at their old values. One effect is easy
to state: C MuJoCo takes the inertia of free blocks and of the drawer's slide from `dof_M0`, while
gravity uses `body_mass`. A block with 1.5 times the mass is then pulled 1.5 times as hard with
unchanged inertia, and falls at 1.5 g. MuJoCo Warp rebuilds that inertia at every step and does
not have the effect.

The published rows with a randomized object mass, same seeds and simulator (C MuJoCo, `ContactEnv`):

| task | ranges | published | run again as published | constants recomputed | constants and inertia |
|---|---|---|---|---|---|
| 3-block stack | full | 49/50 (1 NaN) | 49/50 (1 NaN) | 50/50 (0 NaN) | 50/50 (0 NaN) |
| 3-block stack | object mass x0.7 only | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) |
| 3-block stack | object mass x1.5 only | 18/20 (2 NaN) | 18/20 (2 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) |
| drawer | full | 50/50 (0 NaN) | 50/50 (0 NaN) | 50/50 (0 NaN) | 50/50 (0 NaN) |
| drawer | object mass x0.7 only | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) |
| drawer | object mass x1.5 only | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) | 20/20 (0 NaN) |

The first column repeats exactly, down to the failing seeds. The 3 unstable stacking episodes, seed 10032
among them, do not occur when the constants are recomputed. The drawer rows are the same in all modes.

Which of the constants cause the unstable stacking episodes was tested with every combination of
them brought up to date, on the same 2,048 seeds, in C MuJoCo with nominal inertia:

| `body_subtreemass` | `body_invweight0` | `dof_invweight0` | `dof_M0` | success | unstable |
|---|---|---|---|---|---|
|  |  |  |  | 1,935/2,048 | 111 |
| yes |  |  |  | 2,048/2,048 | 0 |
|  | yes |  |  | 1,919/2,048 | 127 |
| yes | yes |  |  | 2,048/2,048 | 0 |
|  |  | yes |  | 1,935/2,048 | 111 |
| yes |  | yes |  | 2,048/2,048 | 0 |
|  | yes | yes |  | 1,919/2,048 | 127 |
| yes | yes | yes |  | 2,048/2,048 | 0 |
|  |  |  | yes | 1,945/2,048 | 99 |
| yes |  |  | yes | 2,048/2,048 | 0 |
|  | yes |  | yes | 1,933/2,048 | 113 |
| yes | yes |  | yes | 2,048/2,048 | 0 |
|  |  | yes | yes | 1,945/2,048 | 99 |
| yes |  | yes | yes | 2,048/2,048 | 0 |
|  | yes | yes | yes | 1,933/2,048 | 113 |
| yes | yes | yes | yes | 2,048/2,048 | 0 |

One constant decides it: `body_subtreemass`. The 8 combinations with an up-to-date value have 0 unstable
episodes, the 8 with the old value have 99 to 127. With the old value, `body_invweight0`
and `dof_M0` change which episodes become unstable, and `dof_invweight0` changes nothing. MuJoCo divides by this array to get the centre of mass of each
kinematic tree, the point that its spatial inertias and velocities refer to. With an old value that
point no longer matches the masses that were summed.

The suite has the corrected handling as an explicit option, `DRConfig(mass_mode="consistent")`. It
also scales the rotational inertia with the mass, which means uniform density. That is a choice of
this project: `mj_setConst` does not scale inertia. The default `mass_only` keeps every published
result reproducible, and the batched environments always use the consistent form.
`test_mass_randomization_equals_mj_setconst_in_every_array` compares every numeric array of the
model with MuJoCo's own `mj_setConst`, for masses from 0.5 to 3 times nominal, and
`test_accelerations_agree_with_c_mujoco` checks that heavy blocks fall at g on both simulators.

## 4. Scaling

Two workloads per point, each point in a fresh process: the **complete environment** (controller,
randomization, observation, reward, termination, auto-reset; one repeat is one whole episode of
every environment including its reset) and the **physics alone** (the recorded actuator commands of
the same episode replayed with nothing else in the loop). Compilation and warm-up are never inside
a timed repeat and are listed separately. In a timed run the CPU pool computes the observations once, at
the end, while MuJoCo Warp and MJX compute them at every control step, which slightly favours the CPU. The points around the crossover and the peak have 5
repeats, the others 3; the physics-only workload has 3. All points ran in one shuffled order after the
GPU had reached a steady temperature. GPU clock, temperature, power and CPU load are logged for
every point.

![Throughput against number of environments](../results/gpu_scale/figures/scaling.png)

The labels in the figure are the peaks of this scaling run. The CPU column of the table can be higher,
because it takes the best pool of all runs.

| task | CPU pool, best | MuJoCo Warp, best | MJX, best | Warp / CPU | MJX / CPU | Warp passes the CPU pool's best at |
|---|---|---|---|---|---|---|
| peg-in-hole | 876k (12 workers, 768 envs) | 5.01M (8,192 envs) | 87k (1,024 envs) | **5.7x** | 0.10x | 256 |
| 3-block stack | 413k (12 workers, 1,536 envs) | 1.56M (2,048 envs) | 107k (4,096 envs) | **3.8x** | 0.26x | 128 |
| drawer | 765k (12 workers, 1,536 envs) | 4.04M (8,192 envs) | 303k (4,096 envs) | **5.3x** | 0.40x | 256 |

"CPU pool" is the fastest configuration found. The tuning run covers 1, 4, 8, 12 workers and 32 to 128 environments per worker (`cpu_tuning.json`), and the scaling run is considered as well.

| physics steps/s, 64 envs per worker | 1 worker | 4 workers | 8 workers | 12 workers |
|---|---|---|---|---|
| peg-in-hole | 160k | 531k | 778k | 876k |
| 3-block stack | 71k | 245k | 365k | 411k |
| drawer | 130k | 432k | 668k | 746k |

### MuJoCo Warp

| task | envs | physics steps/s | range of repeats | physics alone | control steps/s | real time | MiB | start + compile, s |
|---|---|---|---|---|---|---|---|---|
| peg-in-hole | 1 | 4.5k | 4.4k–4.8k | 4.6k | 446 | 9x | 173 | 4.0 |
| peg-in-hole | 64 | 259k | 244k–261k | 260k | 26k | 518x | 176 | 4.0 |
| peg-in-hole | 128 | 597k | 578k–601k | 608k | 60k | 1,193x | 174 | 5.1 |
| peg-in-hole | 256 | 1.08M | 1.02M–1.09M | 1.10M | 108k | 2,163x | 179 | 3.5 |
| peg-in-hole | 1,024 | 3.01M | 2.93M–3.02M | 3.03M | 301k | 6,021x | 174 | 3.6 |
| peg-in-hole | 2,048 | 4.04M | 4.01M–4.05M | 4.08M | 404k | 8,077x | 202 | 4.1 |
| peg-in-hole | 4,096 | 4.75M | 4.73M–4.75M | 4.76M | 475k | 9,491x | 272 | 3.5 |
| peg-in-hole | 8,192 | 5.01M | 5.01M–5.04M | 5.01M | 501k | 10,016x | 366 | 3.6 |
| peg-in-hole | 16,384 | 4.93M | 4.91M–4.96M | – | 493k | 9,855x | 590 | 3.6 |
| peg-in-hole | 32,768 | 4.58M | 4.58M–4.59M | – | 458k | 9,168x | 1,038 | 3.4 |
| 3-block stack | 1 | 4.0k | 3.9k–4.1k | 4.1k | 399 | 8x | 174 | 3.6 |
| 3-block stack | 64 | 238k | 235k–240k | 242k | 24k | 476x | 172 | 3.7 |
| 3-block stack | 128 | 427k | 423k–431k | 435k | 43k | 855x | 172 | 4.1 |
| 3-block stack | 256 | 733k | 721k–736k | 746k | 73k | 1,465x | 170 | 3.9 |
| 3-block stack | 1,024 | 1.47M | 1.47M–1.48M | 1.47M | 147k | 2,945x | 211 | 4.0 |
| 3-block stack | 2,048 | 1.56M | 1.55M–1.57M | 1.55M | 156k | 3,121x | 266 | 3.5 |
| 3-block stack | 4,096 | 1.46M | 1.45M–1.46M | 1.45M | 146k | 2,917x | 366 | 3.9 |
| 3-block stack | 8,192 | 1.50M | 1.50M–1.52M | 1.50M | 150k | 3,008x | 590 | 3.4 |
| 3-block stack | 16,384 | 1.48M | 1.46M–1.49M | – | 148k | 2,962x | 1,036 | 3.3 |
| drawer | 1 | 4.3k | 4.2k–4.5k | 4.2k | 426 | 9x | 176 | 4.2 |
| drawer | 64 | 253k | 243k–256k | 255k | 25k | 507x | 174 | 3.7 |
| drawer | 128 | 529k | 511k–533k | 535k | 53k | 1,059x | 178 | 4.2 |
| drawer | 256 | 1.01M | 950k–1.01M | 1.01M | 101k | 2,010x | 176 | 3.7 |
| drawer | 1,024 | 2.66M | 2.59M–2.67M | 2.62M | 266k | 5,330x | 174 | 3.9 |
| drawer | 2,048 | 3.37M | 3.33M–3.38M | 3.38M | 337k | 6,744x | 203 | 3.7 |
| drawer | 4,096 | 3.88M | 3.87M–3.88M | 3.89M | 388k | 7,752x | 275 | 3.6 |
| drawer | 8,192 | 4.04M | 4.02M–4.07M | 4.01M | 404k | 8,072x | 368 | 3.6 |
| drawer | 16,384 | 3.82M | 3.81M–3.82M | – | 382k | 7,631x | 590 | 3.4 |
| drawer | 32,768 | 3.50M | 3.49M–3.51M | – | 350k | 7,005x | 1,024 | 3.3 |

### MJX

| task | envs | physics steps/s | range of repeats | physics alone | control steps/s | real time | MiB | start + compile, s |
|---|---|---|---|---|---|---|---|---|
| peg-in-hole | 1 | 697 | 687–922 | 957 | 70 | 1x | 396 | 19.0 |
| peg-in-hole | 1,024 | 87k | 85k–88k | – | 8.7k | 175x | 655 | 20.2 |
| peg-in-hole | 4,096 | 65k | 65k–66k | – | 6.5k | 131x | 1,170 | 16.3 |
| 3-block stack | 1 | 579 | 575–584 | 591 | 58 | 1x | 392 | 26.2 |
| 3-block stack | 1,024 | 98k | 98k–99k | – | 9.8k | 197x | 402 | 24.2 |
| 3-block stack | 4,096 | 107k | 107k–107k | – | 11k | 214x | 1,194 | 21.8 |
| drawer | 1 | 683 | 634–717 | 683 | 68 | 1x | 650 | 17.3 |
| drawer | 1,024 | 259k | 259k–260k | – | 26k | 519x | 656 | 19.2 |
| drawer | 4,096 | 303k | 301k–304k | – | 30k | 605x | 656 | 18.8 |

### Why the curve looks like this

- **Up to about 128 environments the step time is constant.** One physics step of the whole peg batch
  takes 214 µs with 16 environments and 215 µs with 128. That is the cost of launching the
  kernels, so throughput grows in proportion to the batch, and this decides the crossover.
- **Then the work itself takes over.** At 8,192 environments the step takes 1,636 µs (peg), 5,446 µs (stack) and
  2,030 µs (drawer), nearly proportional to the batch, and throughput is flat. 90 % of the
  peak is reached at 4,096, 1,024 and 4,096 environments. The stack flattens first because it has the most
  constraint rows per environment (section 5).
- **At the plateau the GPU is at its power limit.** It draws about 70 W from there on, and its clock falls from
  2,685 to 2,510 MHz on the stack.
- **Beyond the peak throughput drops a little:** by 8 % for the peg and 13 % for the drawer at 32,768 environments. The clock
  explains part of it at most; the rest was not investigated.
- **Controller, observation, reward and resets cost almost nothing on the GPU**, because they are part of
  the same graph: the complete environment and the physics alone differ by a few percent. On the CPU
  they matter more, so on physics alone the advantage is 4.7x, 3.3x and 4.2x.
- **MJX** computes every possible contact in every environment, so it does much more work per step.

### Conditions of the session

The points were measured in one session with two planned pauses; after each pause the GPU was warmed up again.
A 15 s log of the machine is summarized per point in `session_log.json`. The rule for disturbed
points was fixed during the session, after the first disturbance and before the remaining points:
another program using a full CPU core for more than 25 % of the point. 3 points are marked:
stack3 mjx N=1, drawer warp N=128, peg_in_hole warp N=1. The second is next to a crossover and was repeated once at the end:
529k at first and 544k in the repeat, against 765k for the CPU pool, so the crossover is the same with either
value. The tables and figures show the first measurement. The C MuJoCo drawer point with 768 environments
ran in the same minutes and is about a fifth slower than in the tuning run. The rule does not mark
it, and the comparison uses a faster pool.

### Second look at the headline points

Measured later by `spot_check.py`, by rules written before the run (`spot_rules.py`): repeated values never replace the first ones, and a larger CPU batch counts if it beats the smaller one in the same session.

Conditions: In the evening of the day of the timing session, on AC power, with nobody using the machine. Browser windows were open and Windows showed about 10 % background load. No program used a full core. The timing session in the morning had less background load. Background load and CPU clock were not logged per point in this run.

| task | backend | envs | first | repeated | repeated again after a disturbance |
|---|---|---|---|---|---|
| peg-in-hole | C MuJoCo pool | 768 | 876k | 637k (-27.3 %) | – |
| peg-in-hole | MuJoCo Warp | 8,192 | 5.01M | 4.93M (-1.6 %) | – |
| 3-block stack | C MuJoCo pool | 1,536 | 413k | 325k (-21.2 %) | – |
| 3-block stack | C MuJoCo pool | 3,072 | – | 328k | – |
| 3-block stack | MuJoCo Warp | 2,048 | 1.56M | 1.53M (-2.2 %) | – |
| drawer | C MuJoCo pool | 1,536 | 765k | 646k (-15.5 %) | – |
| drawer | C MuJoCo pool | 3,072 | – | 612k | – |
| drawer | MuJoCo Warp | 8,192 | 4.04M | 3.93M (-2.7 %) | – |

**3-block stack:** 256 environments per worker reach 328k, 128 in the same session 325k. The larger batch wins there, but stays below the published 413k, so the higher published value remains the reference. The repeats overlap (315k to 352k against 320k to 339k), so the two batches are not clearly different.

**Drawer:** 256 environments per worker reach 612k, 128 in the same session 646k. The larger batch does not win, and the reference stays. The repeats overlap (560k to 641k against 541k to 660k), so the two batches are not clearly different.

A later repeat gave lower rates for the CPU pool: peg-in-hole 637k instead of 876k (-27.3 %), 3-block stack 325k instead of 413k (-21.2 %), drawer 646k instead of 765k (-15.5 %). The higher first values are kept as the reference, which favours the CPU. The cause of the difference was not established. The MuJoCo Warp rates repeated within 2.7 %.

### Memory

![Device memory](../results/gpu_scale/figures/memory.png)

| task | backend | largest number of environments | MiB used | MiB held by other programs | KiB per environment | contacts / constraint rows per environment |
|---|---|---|---|---|---|---|
| peg-in-hole | MuJoCo Warp | 192,512 | 5,329 | 451 | 28 | 24 / 96 |
| peg-in-hole | MJX (JAX) | 32,768 | 4,443 | 517 | 139 | one slot per possible contact |
| 3-block stack | MuJoCo Warp | 94,208 | 5,299 | 456 | 58 | 40 / 160 |
| 3-block stack | MJX (JAX) | 32,768 | 4,567 | 518 | 143 | one slot per possible contact |
| drawer | MuJoCo Warp | 192,512 | 5,391 | 482 | 29 | 24 / 96 |
| drawer | MJX (JAX) | 114,688 | 4,905 | 647 | 44 | one slot per possible contact |

"Largest" is a rule of this benchmark, in steps of 4,096 environments: the environments must run,
with at most 92 % of the device memory in use after they are built. Under WSL2 the driver can
move allocations to host memory instead of reporting that the device is full, and runs then become
extremely slow. The largest size depends on what other programs hold, which is why that is listed.

### Buffer sizes and overflow

| task | ranges | most contacts in one env | most contacts, mean over the batch | pool size per env | most rows in one env | row limit |
|---|---|---|---|---|---|---|
| peg-in-hole | full | 13 | 1.41 | 24 | 54 | 96 |
| peg-in-hole | wide | 14 | 1.82 | 24 | 57 | 96 |
| 3-block stack | full | 24 | 18.28 | 40 | 97 | 160 |
| 3-block stack | wide | 27 | 18.31 | 40 | 109 | 160 |
| drawer | full | 10 | 5.08 | 24 | 43 | 96 |
| drawer | wide | 12 | 4.26 | 24 | 51 | 96 |

The high-water marks come from 32,768 episodes per range with oversized buffers. The library's own
default for these models is 48 contacts and 64 constraint rows per environment. With it,
0 of 4,096 peg-in-hole episodes, 4,096 of 4,096 3-block stack episodes and 0 of 4,096 drawer episodes overflowed. MuJoCo Warp then keeps running and drops contacts. Here the overflow bits
are carried into each episode record, and a test shrinks the buffers and checks that the flag
appears.

## 5. Bottlenecks, and what changed

Each stage of a physics step was recorded as its own CUDA graph and replayed many times from states
taken along an episode (`profile_warp.json`). This profile was taken on a shared machine, so the
shares matter more than the microseconds:

| task | envs | one physics step, µs | mean Newton iterations | kinematics and inertia | collision | constraint rows | velocity, actuation, smooth acceleration | constraint solver | integration |
|---|---|---|---|---|---|---|---|---|---|
| peg-in-hole | 16 | 297 | 1.2 | 10 % | 14 % | 8 % | 24 % | 34 % | 11 % |
| peg-in-hole | 1,024 | 366 | 1.1 | 11 % | 11 % | 8 % | 18 % | 43 % | 8 % |
| peg-in-hole | 8,192 | 1,738 | 1.1 | 10 % | 6 % | 6 % | 21 % | 49 % | 8 % |
| 3-block stack | 16 | 312 | 1.0 | 10 % | 14 % | 15 % | 25 % | 25 % | 12 % |
| 3-block stack | 1,024 | 734 | 1.0 | 6 % | 8 % | 22 % | 11 % | 43 % | 8 % |
| 3-block stack | 8,192 | 5,826 | 1.0 | 4 % | 6 % | 25 % | 10 % | 51 % | 5 % |
| drawer | 16 | 314 | 1.2 | 9 % | 13 % | 9 % | 25 % | 32 % | 12 % |
| drawer | 1,024 | 397 | 1.2 | 10 % | 11 % | 12 % | 16 % | 42 % | 9 % |
| drawer | 8,192 | 2,327 | 1.2 | 8 % | 7 % | 14 % | 19 % | 45 % | 7 % |

Three things follow from it.

- **A physics step has a fixed cost.** From 16 to 1,024 environments the peg step grows from 297 to
  366 µs, for 64 times the work. That time is spent starting many small kernels one after
  another, and it is why few environments are slow on a GPU. Work that adds launches (a forward
  pass at every reset, a separate launch per host call) is therefore expensive.
- **The constraint solver is the largest stage** at 8,192 environments: 45–51 %. Newton needs 1.0–1.2
  iterations on average, because the graph leaves the loop when every environment has converged and
  the previous solution is a good start. The cap of 20 is a safety limit, so lowering it saves
  little.
- **Stacking costs more per environment** because it has 63 constraint rows on average against 3 for
  the peg and 13 for the drawer.

### Before and after

One change at a time, from a direct port to the shipped configuration, with
2,048 environments. Success is on the same 4,096 episodes with the wide ranges.

![Speed and success after each change](../results/gpu_scale/figures/improvements.png)

| task | configuration (cumulative) | physics steps/s | success | episodes that differ from shipped | overflowed |
|---|---|---|---|---|---|
| peg-in-hole | direct port | 2.84M | 37.5 % | 14 | 0 |
| peg-in-hole | observations and rewards stay on the device | 2.97M | 37.4 % | 15 | 0 |
| peg-in-hole | no visual geometry in the model | 3.15M | 37.4 % | 14 | 0 |
| peg-in-hole | analytic box-box contacts | 3.52M | 37.5 % | 11 | 0 |
| peg-in-hole | reset inside the graph, no forward pass | 3.61M | 37.5 % | 6 | 0 |
| peg-in-hole | buffers sized from measurements | 4.08M | 37.5 % | 7 | 0 |
| 3-block stack | direct port | 1.29M | 98.8 % | 19 | 0 |
| 3-block stack | observations and rewards stay on the device | 1.31M | 98.8 % | 18 | 0 |
| 3-block stack | no visual geometry in the model | 1.34M | 98.8 % | 20 | 0 |
| 3-block stack | analytic box-box contacts | 1.49M | 98.6 % | 3 | 0 |
| 3-block stack | reset inside the graph, no forward pass | 1.50M | 98.7 % | 4 | 0 |
| 3-block stack | buffers sized from measurements | 1.54M | 98.7 % | 3 | 0 |
| drawer | direct port | 2.39M | 100.0 % | 0 | 0 |
| drawer | observations and rewards stay on the device | 2.48M | 100.0 % | 0 | 0 |
| drawer | no visual geometry in the model | 2.62M | 100.0 % | 0 | 0 |
| drawer | analytic box-box contacts | 2.96M | 100.0 % | 0 | 0 |
| drawer | reset inside the graph, no forward pass | 3.02M | 100.0 % | 0 | 0 |
| drawer | buffers sized from measurements | 3.32M | 100.0 % | 0 | 0 |

Together the changes give 1.44x, 1.20x and 1.39x, with success unchanged within its interval.

- **Analytic box contacts** give 11–13 %, and they are also the closer match to C MuJoCo (section 3).
- **Buffers sized from measurements** give 3–13 %.
- **No visual geometry** gives 2–6 %, and **keeping observations and rewards on the device** 2–5 %.
- **Resetting inside the graph without a forward pass** gives 1–3 %. All environments of this benchmark
  finish on the same tick. When they finish at different times almost every tick would
  need the forward pass; that case was not measured.

### Options tried on the shipped configuration

| task | change | simulated s per s | speed | success | differs from shipped | overflowed | C MuJoCo, same setting |
|---|---|---|---|---|---|---|---|
| peg-in-hole | **shipped** | 8,207 |  | 37.5 % |  | 0 |  |
| peg-in-hole | library default buffers | 8,390 | 1.02x | 37.4 % | 9 | 0 | – |
| peg-in-hole | 10 control ticks per graph | 8,203 | 1.00x | 37.5 % | 9 | 0 | – |
| peg-in-hole | sweep-and-prune broadphase | 7,464 | 0.91x | 37.5 % | 8 | 0 | – |
| peg-in-hole | solver iterations 20 -> 5 | 8,242 | 1.00x | 37.5 % | 16 | 0 | 35.5 % |
| peg-in-hole | solver iterations 20 -> 2 | 9,095 | 1.11x | 35.7 % | 188 | 0 | 21.4 % |
| peg-in-hole | solver iterations 20 -> 1 | 9,715 | 1.18x | 11.7 % | 1054 | 0 | 14.3 % |
| peg-in-hole | line search 10 -> 4 | 8,263 | 1.01x | 37.5 % | 7 | 0 | 29.5 % |
| peg-in-hole | CG instead of Newton | 4,930 | 0.60x | 37.5 % | 12 | 0 | 37.5 % |
| peg-in-hole | timestep 2 -> 4 ms | 16,022 | 1.95x | 37.6 % | 33 | 0 | 37.2 % |
| peg-in-hole | timestep 2 -> 10 ms | 36,861 | 4.49x | 38.4 % | 97 | 0 | 38.4 % |
| peg-in-hole | contact tracking every step | 8,164 | 0.99x | 37.5 % | 7 | 0 | – |
| 3-block stack | **shipped** | 3,084 |  | 98.6 % |  | 0 |  |
| 3-block stack | library default buffers | 3,107 | 1.01x | 98.7 % | 11 | 4096 | – |
| 3-block stack | 10 control ticks per graph | 3,078 | 1.00x | 98.6 % | 3 | 0 | – |
| 3-block stack | sweep-and-prune broadphase | 3,024 | 0.98x | 98.7 % | 4 | 0 | – |
| 3-block stack | solver iterations 20 -> 5 | 3,084 | 1.00x | 98.7 % | 11 | 0 | 86.5 % |
| 3-block stack | solver iterations 20 -> 2 | 3,167 | 1.03x | 98.8 % | 36 | 0 | 10.6 % |
| 3-block stack | solver iterations 20 -> 1 | 3,198 | 1.04x | 99.0 % | 47 | 0 | 0.0 % |
| 3-block stack | line search 10 -> 4 | 3,082 | 1.00x | 98.7 % | 2 | 0 | 71.5 % |
| 3-block stack | CG instead of Newton | 1,681 | 0.54x | 95.9 % | 129 | 0 | 73.2 % |
| 3-block stack | timestep 2 -> 4 ms | 5,925 | 1.92x | 98.3 % | 39 | 0 | 98.4 % |
| 3-block stack | timestep 2 -> 10 ms | 13,561 | 4.40x | 86.5 % | 527 | 0 | 86.5 % |
| 3-block stack | contact tracking every step | 3,060 | 0.99x | 98.6 % | 5 | 0 | – |
| drawer | **shipped** | 6,720 |  | 100.0 % |  | 0 |  |
| drawer | library default buffers | 6,867 | 1.02x | 100.0 % | 0 | 0 | – |
| drawer | 10 control ticks per graph | 6,713 | 1.00x | 100.0 % | 0 | 0 | – |
| drawer | sweep-and-prune broadphase | 6,472 | 0.96x | 100.0 % | 0 | 0 | – |
| drawer | solver iterations 20 -> 5 | 6,480 | 0.96x | 100.0 % | 0 | 0 | 100.0 % |
| drawer | solver iterations 20 -> 2 | 7,309 | 1.09x | 100.0 % | 0 | 0 | 100.0 % |
| drawer | solver iterations 20 -> 1 | 7,760 | 1.15x | 100.0 % | 0 | 0 | 62.1 % |
| drawer | line search 10 -> 4 | 6,718 | 1.00x | 100.0 % | 0 | 0 | 89.0 % |
| drawer | CG instead of Newton | 3,624 | 0.54x | 100.0 % | 0 | 0 | 100.0 % |
| drawer | timestep 2 -> 4 ms | 12,542 | 1.87x | 100.0 % | 0 | 0 | 100.0 % |
| drawer | timestep 2 -> 10 ms | 28,793 | 4.28x | 100.0 % | 0 | 0 | 100.0 % |
| drawer | contact tracking every step | 6,692 | 1.00x | 100.0 % | 0 | 0 | – |

**Did not help.** Recording 10 control ticks in one graph changes nothing measurable. Sweep-and-prune is
slower than the default broadphase here. CG is about half as fast as Newton, which converges in about one
iteration on average.

**Rejected for what they do to the task.** One solver iteration is faster by up to 18 %, and peg success falls
to 11.7 %. A 10 ms timestep simulates more than four times as many seconds per second, and stacking success
falls to 86.5 %, in C MuJoCo as well (86.5 %).

**The library's default buffers** are as fast as the shipped ones, and every stacking episode overflows
(4,096 of 4,096). The success rate does not show it, which is why overflow is recorded separately.

**A 4 ms timestep** nearly doubles the simulated time per second with success within 0.3 points on all tasks. It was not
adopted, to keep the settings of the published suite.

**The two simulators differ when the solver is cut short, mostly because of the integrated force.** With
2 iterations, C MuJoCo stacks in 10.6 % of the episodes and MuJoCo Warp in 98.8 %. With `implicitfast`, C MuJoCo
integrates the sum of smooth and constraint forces, and MuJoCo Warp integrates M·qacc. At the solver's optimum the
two are equal, and before it they are not. `solver_differences.py` runs C MuJoCo with the force that MuJoCo Warp uses,
on 2,048 of the same episodes (MuJoCo Warp: 4,096):

| task | solver setting | C MuJoCo | C MuJoCo, integrating M·qacc | MuJoCo Warp |
|---|---|---|---|---|
| 3-block stack | solver iterations 20 -> 5 | 86.8 % | 98.5 % | 98.7 % |
| 3-block stack | solver iterations 20 -> 2 | 11.0 % | 98.8 % | 98.8 % |
| 3-block stack | solver iterations 20 -> 1 | 0.0 % | 98.8 % | 99.0 % |
| 3-block stack | line search 10 -> 4 | 71.5 % | 98.3 % | 98.7 % |
| 3-block stack | CG instead of Newton | 73.6 % | 97.8 % | 95.9 % |
| peg-in-hole | solver iterations 20 -> 2 | 21.4 % | 36.0 % | 35.7 % |
| peg-in-hole | line search 10 -> 4 | 29.7 % | 37.7 % | 37.5 % |
| 3-block stack | shipped | 98.6 % | 98.6 % | 98.6 % |

With that one change C MuJoCo reaches the rate of MuJoCo Warp within sampling error in every row except CG. There
1.9 points remain, more than sampling noise, so with CG the integrated force does not explain the whole gap. At the shipped settings the solver
converges and the change makes no difference to the stacking rate. Agreement between the simulators should
not be assumed for a truncated solver.

### On the CPU side

The baseline was tuned as well, since a slow baseline would flatter the GPU. One process, whole
episodes, identical trajectories (largest final state difference 1.8e-13), 2 ms timestep throughout:

| steps/s in one process | peg-in-hole | 3-block stack | drawer |
|---|---|---|---|
| ContactEnv, full model, per-step contact statistics | 54k | 29k | 43k |
| + no contact statistics | 53k | 35k | 51k |
| + lean model (no visual geometry) | 55k | 37k | 54k |
| + one mj_step call per control tick | 65k | 40k | 62k |
| + controller and rewards batched over 64 environments | 166k | 75k | 137k |

## 6. Robustness map

24,576 episodes per task with the wide ranges. The ranges were fixed from physical arguments and
committed before this run (`params.py`, `WIDE`): friction 0.2 to 2 times nominal, object mass 0.5
to 3 times, joint damping 0.5 to 2 times, servo gain 0.7 to 1.3 times, drawer friction 0 to 30 N,
peg clearance 0.2 to 2 mm per side, and an error of up to 6 mm per axis in the object position
the controller believes.

![Success against each parameter](../results/gpu_scale/figures/robustness_map.png)

| task | episodes | success, MuJoCo Warp (95 % interval) | success, C MuJoCo | episodes that differ (Warp / C succeeds) | Warp minus C, points (95 % interval) | GPU, s | CPU pool, s | speed-up | with start-up |
|---|---|---|---|---|---|---|---|---|---|
| peg-in-hole | 24,576 | 37.65 % (37.05–38.26 %) | 37.46 % | 92 (70 / 22) | +0.20 (+0.12 to +0.27) | 14.8 | 78.3 | 5.3x | 4.6x |
| 3-block stack | 24,576 | 98.82 % (98.67–98.94 %) | 98.80 % | 39 (21 / 18) | +0.01 (-0.04 to +0.06) | 105.5 | 358.5 | 3.4x | 3.3x |
| drawer | 24,576 | 100.00 % (99.98–100.00 %) | 100.00 % | 0 (0 / 0) | +0.00 (-0.01 to +0.01) | 20.6 | 105.2 | 5.1x | 4.6x |

**What limits each controller**

- **Peg-in-hole** depends most on the servo gain and on the position error. Success falls from 71 % in
  the lowest gain bin to 6 % in the highest, and from 65 % with the smallest position errors to 0 % with the largest. A larger clearance helps
  (25 % to 51 %). The gain dependence is the over-lift that `failure_modes.md` describes: gravity
  compensation uses the nominal gain.
- **Stacking** is robust in these ranges. Its 291 failures concentrate at low servo gain (93 % in the lowest bin) and
  low friction (96 %).
- **The drawer** has no failure anywhere in the ranges. With 24,576 episodes the success rate is above 99.98 %
  at 95 % confidence.

**Are the GPU's failures real?** The same episodes were run in C MuJoCo. Of the GPU's 15,322 peg failures 99.9 % fail
there too, and of its 291 stacking failures 93.8 %. A sample was also replayed in C MuJoCo from the exact float32
parameters: 511/512 (peg) and 273/291 (stack) fail again.

**The peg difference is small and systematic, and float32 is its likely cause.** Of the 92 peg episodes that end
differently, MuJoCo Warp succeeds in 70 and C MuJoCo in 22, more than sampling noise. All 24,576 episodes were
run again in C MuJoCo with one property of MuJoCo Warp at a time:

| C MuJoCo with | minus unchanged C, points (95 %) | minus Warp, points (95 %) | episodes that differ from Warp |
|---|---|---|---|
| unchanged | – | -0.20 (-0.27 to -0.12) | 92 |
| Warp's solver tolerance | +0.07 (+0.02 to +0.12) | -0.13 (-0.20 to -0.05) | 81 |
| Warp's integrated force | -0.07 (-0.11 to -0.03) | -0.26 (-0.35 to -0.18) | 111 |
| state rounded to float32 | +0.21 (+0.14 to +0.28) | +0.02 (-0.04 to +0.07) | 48 |
| all three | +0.22 (+0.15 to +0.29) | +0.02 (-0.03 to +0.07) | 40 |

Rounding `qpos` and `qvel` to float32 before every step gives C MuJoCo the same shift, in size and direction. Its interval against
MuJoCo Warp then contains zero, and 62 of the 92 differing episodes end as in MuJoCo Warp. Why rounding favours success slightly
was not studied. For the stack and the drawer the interval contains zero from the start.

**Are the differing episodes close calls?** Partly. In C MuJoCo, moving the object by 1e-7 to 1e-5 m (16 variants)
changes the outcome of 24 of the 92 differing peg episodes and 7 of the 39 stacking ones, and of 0 episodes in equally large samples on
which the simulators agree. The others need a larger change than that.

**Time.** The GPU column uses 4,096 environments and the CPU column the fastest pool of the tuning run. "With
start-up" adds the start of a fresh process with a filled kernel cache. The first run on a machine
also compiles the kernels, 39 to 58 s once (`cold_start.json`, measured on a shared machine).

## 7. Limits

- The GPU advantage needs a large batch. Below the crossover the CPU pool is faster.
- Episode-level agreement is statistical. Contact-rich episodes near the edge of success can end
  differently after a perturbation of one rounding error, on any backend.
- Repeated runs on the GPU are not identical. The last row of the before/after table is the shipped
  configuration run a second time: 7, 3 and 0 of 4,096 episodes (peg, stack, drawer) end differently.
  Exact repetition is tested on Warp's CPU device.
- Buffer sizes were measured for these tasks and ranges. Other objects or wider ranges need the
  measurement again; the overflow flag shows when.
- Times come from one laptop whose GPU clock depends on temperature and power.

## 8. Reproduce

```bash
bash scripts/fetch_assets.sh                       # Franka Panda from MuJoCo Menagerie, pinned
pip install -e . --no-deps && pip install -r requirements-gpu-scale.txt
pip install "jax[cuda12]==0.12.1"                  # GPU runs only
pytest -q tests/test_scale_params.py tests/test_scale_env.py tests/test_scale_docs.py tests/test_scale_measure.py   # no GPU needed

python scripts/gpu_scale/correctness.py            # section 3
python scripts/gpu_scale/legacy_check.py --part success
python scripts/gpu_scale/buffer_sizing.py
python scripts/gpu_scale/profile_warp.py
python scripts/gpu_scale/benchmark.py largest --backends warp,mjx
bash scripts/gpu_scale/timing_session.sh 12        # sections 4 to 6, needs an idle machine
python scripts/gpu_scale/improvements.py --cpu-check
python scripts/gpu_scale/solver_differences.py    # truncated solver, peg difference
python scripts/gpu_scale/spot_check.py            # second look at the headline points, needs an idle machine
python scripts/gpu_scale/mutation_check.py         # planted bugs
python scripts/gpu_scale/session_log.py --output ... --machine ... --notes ...   # optional, see its help
python scripts/gpu_scale/figures.py && python scripts/gpu_scale/render_docs.py
MUJOCO_GL=egl python scripts/gpu_scale/render_grid.py
```

## 9. Credits

MuJoCo, MJX and MuJoCo Warp (Google DeepMind and NVIDIA), NVIDIA Warp and JAX are Apache-2.0. The
Franka Panda model comes from MuJoCo Menagerie (Apache-2.0) and is fetched by script, not
redistributed. The PCG hash follows M. E. O'Neill's PCG family, in the GPU form described by
Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020.
