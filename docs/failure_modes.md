# Contact-rich MuJoCo/MJX suite: failure-mode study

Everything here is **simulation** (MuJoCo 4.1.0 and MJX 4.1.0 with JAX 0.12.1, CPU and an
RTX 4050 Laptop GPU shared with other jobs). The controllers are **scripted baselines** that
read privileged simulator state; no policy was trained for this study. Every number below
comes from a file in [`results/contact_suite/`](../results/contact_suite/); the full
generated tables are in [`results/contact_suite/tables.md`](../results/contact_suite/tables.md)
and the run logs in `results/contact_suite/logs/`.

Contents: [setup](#1-setup) · [baselines and DR](#2-baselines-and-domain-randomisation) ·
[timestep × solver × iterations](#3-timestep--solver--iterations) ·
[instability cases](#4-contact-instability-cases) ·
[soft-contact sensitivity](#5-soft-contact-sensitivity-solref-vs-dt) ·
[determinism](#6-determinism) · [MJX vs CPU](#7-mjx-vs-cpu-mujoco) ·
[throughput](#8-gpu-parallel-throughput) ·
[symptom → cause → fix](#9-symptom--cause--fix) · [caveats](#10-caveats)

## 1. Setup

| | peg-in-hole | 3-block stack | drawer |
|---|---|---|---|
| geometry | 20 mm square peg fixed to the hand (a tool, no grasp); square socket 40 mm deep, **0.5 mm radial clearance** (21 mm bore), 3 mm 45° entry chamfer | three 40 mm cubes, 50 g | tray on a slide joint, 20 cm travel, vertical handle post |
| success | peg tip ≥ 25 mm below the socket top, inside the bore | block1 on block0 and block2 on block1 within 15 mm (xy) and 6 mm (z), after 1 s with the gripper away | opening ≥ 12 cm |
| contact parameters | peg and socket: condim 3, μ 0.3, solref (0.005, 1), solimp (0.95, 0.99, 0.5 mm), margin 0 | cubes: condim 3, μ 0.8, solref (0.01, 1), solimp (0.95, 0.99, 1 mm), margin 0 | handle: condim 3, μ 1.0, solref (0.01, 1); slide damping 5 N·s/m, frictionloss 2 N, armature 0.01 |
| episode | 5.0 s | 11.6 s | 6.4 s |

Common: menagerie `mjx_panda.xml` (only the hand capsule and the fingertip pads collide; pads
keep the menagerie values condim 3, μ 1, solref (0.01, 1), solimp (0.99, 0.995, 10 mm)); floor
μ 1, solref (0.02, 1). Nominal options: dt 2 ms, Newton, 20 iterations, 10 line-search
iterations, `implicitfast`, pyramidal cone. Control at 50 Hz (substeps = 20 ms / dt).
The contact table lives in one place, `src/vlam/contact/scenes.py::CONTACT`, and a test checks
that the compiled model matches it.

The scripted controller (`src/vlam/contact/control.py`, shared by the CPU env and the MJX
rollout) follows minimum-jerk waypoints with one damped-least-squares IK step per tick, gravity
compensation through the position servos (`ctrl = q + dq + qfrc_bias / kp_nominal`), position
error saturation (50 mm in free motion, 10 mm during insertion) and a clamped integral term
(1 mm). Gains were tuned on seeds 0–7; all reported runs use seeds ≥ 10000.

## 2. Baselines and domain randomisation

`results/contact_suite/baselines/summary.json` (CPU, nominal options). "full" DR = friction
×0.6–1.4, object mass ×0.7–1.5, dof damping ×0.5–1.5, drawer frictionloss ×0.5–1.5, servo kp
×0.8–1.2, timestep ×0.9–1.1, object xy ±4 cm, block yaw ±15°. One-factor rows set one
parameter to the end of its full range with everything else nominal (20 seeds each).

| DR config | peg-in-hole | 3-block stack | drawer |
|---|---|---|---|
| nominal (layout only) | 50/50 | 50/50 | 50/50 |
| **full** | **34/50** (Wilson 0.54–0.79) | 49/50 (1 NaN) | 50/50 |
| servo kp ×1.2 only | **0/20** | 20/20 | 20/20 |
| object mass ×1.5 only | 20/20 | 18/20 (2 NaN) | 20/20 |
| every other single factor at either end | 20/20 | 20/20 | 20/20 |

**Debugging the failures by deterministic replay** (`scripts/contact_suite/replay_debug.py`,
`results/contact_suite/replay/replay.json`). Each failed full-DR episode was re-run from its
logged draw (every replay was bit-identical to the first), then with one factor reset to
nominal at a time, then with option changes:

- All 16 peg failures pass when the servo gain alone is reset to nominal (two of them also
  pass when damping or friction is reset). Mechanism (traced on seed 10000, gain ×1.2): the
  controller compensates gravity with the *nominal* kp, so a stiffer servo over-lifts the arm.
  The tip hovered about 3 mm off in x and 6 mm high before insertion, the 1 mm integral clamp
  could not remove it, the peg landed on the rim beyond the 3 mm chamfer and slid 20 mm
  sideways (`results/contact_suite/controller_ablation/peg_gain_hi_trace.json`). Raising the
  clamp to 5 mm fixes it: gain ×1.2 20/20, full DR **50/50**, nominal still 20/20
  (`results/contact_suite/controller_ablation/peg_integral_clamp.json`; 3 mm gives 0/20 and
  40/50). The reported baseline keeps the 1 mm clamp, so the table above shows the failure.
- The stacking NaN (seed 10032) happens when the fingers close on a cube; it passes when
  friction, mass, timestep or block yaw is reset, or with dt = 1 ms; it still fails with the
  elliptic cone, PGS or 100 iterations. It needs several factors at once (heavier, rotated
  cube, slightly longer step), which is why one-factor sweeps alone would miss it.

## 3. Timestep × solver × iterations

`scripts/contact_suite/sweep_solver.py`: dt ∈ {0.5, 1, 2, 5, 10, 20} ms × {Newton, CG, PGS} ×
max iterations {1, 4, 20, 100}, 10 seeds per cell per task (2160 episodes) plus a passive
resting-tower probe per cell (three cubes stacked, 5 s, no arm motion; energy = cubes'
potential + kinetic). Wall times were measured with six worker processes in parallel on a
shared 12-core machine, so compare them within the table, not with other machines.

![success](../results/contact_suite/plots/sweep_success.png)

![penetration](../results/contact_suite/plots/sweep_penetration.png)

Highlights (Newton, 20 iterations):

| dt | peg success | stack success | drawer success | stack max penetration (mm) | drawer max penetration (mm) | stack µs/step |
|---|---|---|---|---|---|---|
| 0.5 ms | 10/10 | 10/10 | 10/10 | 1.98 | 0.65 | 48 |
| 2 ms | 10/10 | 10/10 | 10/10 | 2.17 | 0.69 | 73 |
| 10 ms | 10/10 | 10/10 | 10/10 | 4.17 | 2.13 | 74 |
| 20 ms | **0/10** | **0/10** | 4/10 | 33.0 | 15.7 | 81 |

- **20 ms breaks peg-in-hole and stacking** for every solver and iteration count (0/10 in
  all 12 cells of each): one physics step per control tick, the 5–10 ms contact time
  constants are clamped to 40 ms (refsafe), and penetration reaches 6–33 mm (Newton/20). The
  drawer degrades but does not always fail at 20 ms (0–9/10 depending on solver and
  iterations; 4/10 with Newton/20). Up to 10 ms the scripted tasks still succeed with Newton/20.
- **Iteration cap 1 is not safe even at 0.5 ms.** Stacking fails 0/10 for every solver with
  one iteration. In the passive tower, Newton and CG with one iteration *create* energy (gain
  0.79 J at 0.5 ms Newton, up to 3e10 J for CG at 2 ms) without producing NaN: the run stays
  finite while the cubes are thrown around. PGS with one iteration dissipates instead
  (no energy gain) but the tower still falls.
- **Newton converges in one to two iterations per step** (mean 1.01–1.33 iterations for
  peg and stack and 1.05–1.68 for the drawer at ≤ 10 ms, up to 2.04 at 20 ms; Newton/20), so the cap barely matters from 4 up. **CG needs more at
  large dt**: the tower falls with CG/20 at 5, 10 and 20 ms and stacking fails with CG/20 at
  ≥ 5 ms, while CG/100 stacks 10/10 up to 10 ms. **PGS** with 4 iterations keeps the tower
  standing at ≤ 2 ms but lets it jitter (3.6–6.7 mm/s) and creep (3.2–5.5 mm); 20 iterations
  remove most of it.
- **Penetration grows with dt** at a fixed solver (stack 1.98 → 4.17 → 33 mm max, Newton/20,
  0.5 → 10 → 20 ms). The largest values in stacking are fingertip-pad/cube contacts while
  gripping (the menagerie pad parameters), not cube/cube contacts: resting cube/cube
  penetration in the tower is 0.058 mm at ≤ 5 ms and 0.13 mm at 10 ms.
- **Energy drift in the passive tower** (stable cells): −0.21 to −0.23 mJ at ≤ 2 ms (the
  cubes settle into the soft contacts), −0.47 mJ at 10 ms, −1.3 mJ at 20 ms, never positive.
  Positive drift appeared only in the iteration-starved CG/Newton cells.
- **Cost** (stack, 2 ms): PGS 90–117 µs/step for 4–100 iterations (2.9–19.9 mean
  iterations), Newton 61–73 µs (1.04 mean), CG 53–65 µs (2.5–6.3 mean). These were measured
  under load; treat differences below about 15 % as noise.

![cost](../results/contact_suite/plots/sweep_cost.png)

## 4. Contact instability cases

### 4.1 Tunnelling and pass-through (`results/contact_suite/instability/tunnelling*.json`)

A free 40 mm cube is shot at a 4 mm static wall (gravity off, Newton). MuJoCo has no
continuous collision detection.

![tunnelling](../results/contact_suite/plots/tunnelling.png)

Two different mechanisms show up:

1. **Soft-contact pass-through** (solref timeconst 0.02 s, the MuJoCo default): at 5 m/s the
   cube passes through even at dt = 0.5 ms, where it moves only 2.5 mm per step (less than the
   wall). The soft contact cannot stop it within the 22 mm it can penetrate before its centre
   crosses the wall's mid-plane (penetration reached 21.9 mm), after which the contact normal
   pushes it out the far side. With a stiffer contact (timeconst 0.004 s) the same cube
   bounces at every speed up to 10 m/s for dt ≤ 5 ms (max penetration 12.3 mm at 0.5 ms,
   10 m/s).
2. **Discrete-step tunnelling**: at dt = 20 ms (travel 40 mm per step at 2 m/s) the cube passes
   through at 2 m/s and above with either timeconst, and at dt = 10 ms at 10 m/s (100 mm per
   step). Stiffer contacts cannot fix this; only a smaller dt, thicker collision geometry or a
   speed limit can.

### 4.2 Peg jamming (`results/contact_suite/instability/peg.json`)

A lateral offset was injected into the peg plan (the controller then *holds* the tip off
centre) and the peg/socket friction overridden; 5 seeds per cell.

![peg](../results/contact_suite/plots/peg_jamming.png)

| friction \ offset | 0 | 0.5 mm | 1 mm | 2 mm | 3 mm | 4 mm |
|---|---|---|---|---|---|---|
| 0.1 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 |
| 0.3 (nominal) | 5/5 | 5/5 | **0/5** | 0/5 | 0/5 | 0/5 |
| 0.6 | 5/5 | **0/5** | 0/5 | 0/5 | 0/5 | 0/5 |
| 1.0 | 5/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |

Failed episodes stopped 0–3 mm deep, on the chamfer (one exception: μ = 1.0 with a 0.5 mm
offset jammed 10.5 mm inside the bore; `tables.md` lists per-cell means, up to 4.5 mm): the peg wedges between the chamfer and the
controller's lateral stiffness. With μ = 0.1 the chamfer centres the peg for offsets up to its
own width (3 mm); at μ ≥ 0.6 half a millimetre of held offset is enough to jam. Clearance from
0.1 to 2 mm made no difference at dt ≤ 10 ms (all 5/5) and none succeeded at 20 ms (0/5):
here the chamfer and the force-limited insertion, not the bore clearance, decide the outcome.

Pressing the peg 20 mm into the socket floor (error saturation raised to 50 mm) never pushed it
through the 20 mm base, but penetration grew from 0.11 mm (2 ms) to 1.79 mm (10 ms) and
10.9 mm (20 ms).

### 4.3 Drawer: dry friction and grasp slip (`results/contact_suite/instability/drawer_stick_slip.json`)

![drawer](../results/contact_suite/plots/drawer_stick_slip.png)

Slide frictionloss 0–30 N, dt 0.5/2/10 ms, Newton and PGS, 5 seeds each: **every run opened
the drawer past 12 cm** (opening 0.143–0.168 m). No stick-slip of the slide itself was
observed: MuJoCo's `frictionloss` is a single dry-friction coefficient (no separate static
value), and the drawer's velocity followed the commanded profile once moving. What did appear
is **grasp slip**: from 10 N the handle slides in the closed fingers by 20 mm (10 N) to
31–35 mm (15–30 N) while the drawer lags the commanded profile, then the drawer jumps to the
commanded speed when the hand re-engages it (left plot, seed 60000). The pad grip
(position-servo fingers, μ 1) is the weak link, not the slide. Solver and dt changed none of
these numbers by more than a few millimetres.

### 4.4 Creep on a ramp (`results/contact_suite/instability/slope_creep.json`)

A cube on a 20° ramp with μ = 0.8 (tan 20° = 0.36, so it should stick) slides anyway, because
friction is a soft constraint too: 8.4 mm in 5 s (1.66 mm/s) with the pyramidal cone, 4.4 mm
(0.87 mm/s) with the elliptic cone, independent of dt (0.5–10 ms) and of Newton vs PGS at 20
iterations. `impratio` is the lever: 10 → 0.17 (pyramidal) / 0.085 mm/s (elliptic); 100 →
0.017 / 0.006 mm/s. Starving PGS makes it much worse: 1 iteration 23.8 mm/s, 4 iterations
4.3 mm/s.

## 5. Soft-contact sensitivity: solref vs dt

`results/contact_suite/solref/tower.json`: cube solref timeconst 1–50 ms × dt 0.5–10 ms, with
MuJoCo's `refsafe` clamp (timeconst ≥ 2·dt) on and off.

![solref](../results/contact_suite/plots/solref_sensitivity.png)

- **Penetration at rest scales with the time constant**: 0.022 mm (1 ms), 0.031 mm (4 ms),
  0.058 mm (10 ms), 0.13 mm (20 ms), 0.42 mm (50 ms) at dt ≤ 2 ms.
- **refsafe off, the 2·dt rule is a hard stability limit here**: timeconst/dt ≤ 1 made the
  tower blow up in every case at dt ≤ 5 ms (e.g. 1 ms at 1 ms: 9.1 mm penetration and +175 mJ;
  2 ms at 2 ms: +147 mJ); ratio ≥ 2 stayed stable. At dt = 10 ms all refsafe-off rows also
  include a MuJoCo automatic state reset, because the flag is global and the gripper's
  finger-coupling equality (timeconst 5 ms) diverged too; those rows are not about the cubes.
- **refsafe on, it is silently softer**: with timeconst 1–20 ms at dt = 10 ms every row behaves
  like 20 ms (0.13 mm at rest, 3.65 mm max), because the clamp raised them all. Asking for a
  stiff contact at a large dt does nothing.
- Stacking succeeded 5/5 for every timeconst 1–50 ms at dt 2 and 5 ms; max penetration rose
  from 0.87–1.23 mm (1–4 ms) to 5.3 mm (50 ms).

## 6. Determinism

`scripts/contact_suite/determinism.py`, `results/contact_suite/determinism/`.

**CPU MuJoCo:** for all 3 tasks × {nominal, full DR} × 2 seeds, the qpos+qvel trajectory
hash was identical across two runs in one process and a run in a fresh process (12/12
cases); a different seed gives a different hash. DR draws are part of the logged episode, and
the replay tool re-runs a draw bit-identically (all 17 failed full-DR episodes, §2).

**MJX** (`--mode mjx`; 8 seeds, the probe env compared bit for bit over the whole qpos
trajectory; float32):

| check | GPU, default XLA | GPU, `--xla_gpu_deterministic_ops=true` | JAX on CPU |
|---|---|---|---|
| same batch of 8, run twice | peg, stack identical; **drawer differs (6.2e-5)** | identical (3/3) | identical (3/3) |
| same env at another position in the batch of 8 | only stack identical (peg 2.1e-6, drawer 7.3e-5) | identical (3/3) | identical (3/3) |
| same env alone (N = 1) vs inside N = 8 | differs (5e-6 to 5.5e-5) | differs (1.4e-6 to 1.2e-4) | differs (7e-7 to 9.3e-5) |
| same env inside N = 64 vs N = 8 | differs (2.9e-6 to 8.8e-5) | differs (5.7e-6 to 1.7e-4) | peg identical; stack 2.4e-5, drawer 7.6e-6 |

(numbers are the largest |Δqpos| over the episode, in m or rad.) What this shows:

- **Run-to-run on the GPU is not guaranteed by default.** The drawer batch gave different bits
  on a second identical call. Which batches differ is itself run-dependent: an independent
  rerun on another day (`determinism/mjx_gpu_default_rerun.json`) saw all three task batches
  differ on repeat (peg 3.3e-6, stack 1.1e-3, drawer 1.8e-5), while its
  `--xla_gpu_deterministic_ops=true` run was again bit-identical for every repeat and
  batch-position swap. With `--xla_gpu_deterministic_ops=true` every repeat and every
  batch-position swap was bit-identical, which is consistent with non-deterministic
  (atomic) reductions in the default GPU kernels. The HLO was not inspected, so that cause is
  an inference from the flag's effect.
- **Batch size changes the bits on every backend**, even with deterministic ops and even on
  CPU: a different N gives XLA a different program (vectorisation, fusion and reduction order),
  so float rounding differs. Deterministic replay of an MJX episode therefore needs the same
  batch size and flags, not just the same seed. The size of the difference stays small in
  these runs (final task state within 0.17 mm), but contact can amplify it (§7).
- **CPU vs GPU is never bit-identical** (float32 MJX vs float64 C; see §7 for the size).

## 7. MJX vs CPU MuJoCo

`scripts/contact_suite/mjx_agreement.py`: 8 seeds per task, same initial state (the CPU env's
reset state is copied into MJX), the same controller code (NumPy on CPU, jax.numpy in MJX),
nominal physics, CPU MuJoCo in float64 as the reference. Divergence = max over envs of
|task state MJX − CPU| (peg-tip position, block centres, drawer opening).

![mjx divergence](../results/contact_suite/plots/mjx_divergence.png)

| MJX config | peg: final divergence median / max | stack | drawer | success CPU / MJX |
|---|---|---|---|---|
| GPU float32, implicitfast | 0.002 / 0.004 mm | 0.031 / 0.282 mm | 0.018 / 0.078 mm | 8/8 = 8/8 in every task |
| GPU float32, Euler | 0.002 / 0.003 mm | 0.026 / 0.074 mm | 0.021 / 0.078 mm | same |
| JAX CPU float32, implicitfast | 0.000 / 0.000 mm | 0.147 / 0.169 mm | 0.019 / 0.077 mm | same |
| JAX CPU float64, implicitfast | 0.000 / 0.000 mm | 0.026 / 0.049 mm | 0.020 / 0.077 mm | same |
| JAX CPU float64, Euler | 0.000 / 0.000 mm | 0.021 / 0.255 mm | 0.026 / 0.077 mm | same |

Every episode had the same outcome on both simulators (120/120 pairs). The largest divergence
during an episode was about 0.9 mm (peg tip during the free-space approach, implicitfast
configs) and 2.5 mm (one transient in stacking, below). Two effects explain the residual
divergence:

1. **A modelling difference with `implicitfast` and actuator force limits** (the root cause
   of the early divergence). With implicitfast, the arm joints already differ by 9.0e-4 rad
   after the first 20 ms tick in *every* implicitfast config, float64 included, while with Euler
   they agree to 2.2e-16 rad (float64) or about 1e-6 rad (GPU float32).
   `scripts/contact_suite/mjx_root_cause.py` (float64, peg, seed 30000,
   `results/contact_suite/mjx_agreement/root_cause.json`) isolates it:

   | config | arm max abs(Δq), tick 1 | tick 5 | tick 60 | tick 250 |
   |---|---|---|---|---|
   | implicitfast (nominal) | 9.05e-4 rad | 5.72e-4 | 4.06e-5 | 1.93e-7 |
   | Euler | 1.60e-17 | 1.11e-15 | 9.29e-13 | 9.33e-13 |
   | implicitfast, `actuator_forcelimited = 0` | 1.11e-16 | 3.33e-16 | 4.00e-13 | 3.38e-13 |

   In C MuJoCo two arm servos (actuators 3 and 5) sit on their force limit during the first
   tick (51 of the episode's 2500 steps have a clamped arm actuator). C MuJoCo leaves a
   force-clamped actuator out of the implicit velocity derivative; the MJX (JAX) implicitfast
   path adds every actuator's velocity gain, so the two integrate differently exactly while a
   limit is active. Removing the limits or using Euler removes the gap to round-off.
   This matches the 4.1.0 sources: in C, `implicitfast` builds `qDeriv` (`engine_forward.c`)
   through `mjd_smooth_vel` → `mjd_actuator_vel`, which skips any actuator for which
   `mjd_actuatorDerivSkip` reports `actuator_force` at or beyond its `forcerange`
   (`src/engine/engine_derivative.c`); MJX's `derivative.deriv_smooth_vel`
   (`mujoco/mjx/_src/derivative.py`) adds `actuator_moment.T @ (moment * vel)` for every
   actuator with no clamp check. The probe above shows this difference accounts for the
   whole first-tick gap on this model; other implicitfast differences were not ruled out
   beyond that.
2. **Contact amplifies round-off.** Even float64 Euler, which matches C to within 1e-9 rad (arm) for
   the first second, ends 0.255 mm apart in stacking and 3e-3 rad apart in the drawer arm after
   grasp and release events, with the same outcome. In float32 on JAX CPU a stack episode
   briefly separated by 2.5 mm when the top block was released (t = 9.6 s) and came back to
   0.18 mm. Compare outcomes and task-level state, not bits, across simulators.

## 8. GPU-parallel throughput

`scripts/contact_suite/mjx_throughput.py` (`results/contact_suite/mjx_throughput/throughput_jax.json`):
full scripted episodes, controller included, timed on a second run after compilation; MJX
`impl="jax"` in float32 on the RTX 4050 Laptop GPU with other jobs on it, XLA memory capped at
22 % (1352 MiB); CPU MuJoCo reference = one process, and 6 worker processes over 48 episodes
(rollout time only, process start-up excluded).

![throughput](../results/contact_suite/plots/mjx_throughput.png)

| physics steps/s | peg-in-hole | 3-block stack | drawer |
|---|---|---|---|
| MJX N = 1 | 271 | 178 | 160 |
| MJX N = 64 | 15,012 | 10,839 | 8,334 |
| MJX N = 256 | 36,786 | 37,411 | 36,778 |
| MJX N = 1024 | **62,983** | **51,651** | **97,726** |
| CPU MuJoCo, 1 process | 43,553 | 29,886 | 39,722 |
| CPU MuJoCo, 6 processes | 160,068 | 110,069 | 170,793 |

- MJX throughput grows almost linearly with N up to 256 (the episode wall time stays at
  9–40 s), then flattens: at N = 1024 the peg episode takes 41 s and the stack 115 s.
- **On this hardware MJX never caught up with 6 CPU processes**: the best case (drawer,
  N = 1024) is 0.57× of the CPU pool. It passes a single CPU process at N = 1024 for all
  three tasks (and at N = 256 for stacking). One env on the GPU is 160–250× slower than
  one CPU process: each step pays for kernel launches and for every possible contact slot.
- Compilation plus the first run took 34–165 s per batch size (a new N recompiles).
- The allocator peak stayed at 240–257 MiB, well under the cap; all 1024-env batches
  succeeded 1024/1024.
- These are one measurement per point on a shared GPU (stack N = 1 was slower per episode
  than N = 4), so read the curve's shape rather than single values. Larger N, the Warp
  backend and a dedicated GPU were not tried.

## 9. Symptom → cause → fix

| symptom | measured here | cause | fix |
|---|---|---|---|
| objects pass through a thin wall at moderate speed even at small dt | 4 mm wall, 5 m/s, dt 0.5 ms, timeconst 0.02 s: passed through (21.9 mm penetration) | soft contact too compliant to stop the body before its centre crosses the wall | stiffer solref (0.004 s: bounced up to 10 m/s for dt ≤ 5 ms), thicker collision geometry |
| objects pass through at large dt | dt 20 ms: through at ≥ 2 m/s for both timeconsts | no CCD; travel per step ≥ thickness | smaller dt; thicker geoms; speed limits; margin |
| tasks fail at large dt | dt 20 ms: peg 0/10, stack 0/10, drawer 4/10 (Newton/20) | 1 substep per control tick, contacts clamped to 40 ms by refsafe, 6–33 mm penetration | dt ≤ 10 ms here (≤ 2 ms for margin) |
| penetration grows when only dt changed | stack max 1.98 → 4.17 → 33 mm (0.5 → 10 → 20 ms); tower rest 0.058 → 0.13 mm (≤ 5 → 10 ms) | refsafe raises timeconst to 2·dt | smaller dt, or accept softer contact and retune solimp |
| asked for stiffer solref, nothing changed | timeconst 1–20 ms at dt 10 ms: identical results | same clamp | reduce dt first; check `timeconst ≥ 2·dt` |
| blow-up after disabling refsafe | timeconst/dt ≤ 1: tower exploded at every dt ≤ 5 ms | discrete spring faster than the step | keep refsafe, or keep timeconst ≥ 2·dt |
| energy created with no NaN | Newton/1 iteration at 0.5 ms: +0.79 J; CG/1 at 2 ms: +3e10 J | iteration cap stops the solver far from the solution | ≥ 4 iterations for Newton, 100 for CG at ≥ 5 ms; monitor passive energy |
| tower jitters and creeps | PGS/4: 3.6–6.7 mm/s jitter, 3.2–5.5 mm creep (≤ 2 ms) | PGS not converged | ≥ 20 iterations, or Newton |
| block creeps down a slope it should stick to | pyramidal 1.66 mm/s, elliptic 0.87 mm/s on a 20° ramp, μ 0.8 | soft friction constraint | elliptic cone + impratio 10–100 (0.006–0.17 mm/s) |
| peg jams on the chamfer | μ 0.3: jams with a held offset ≥ 1 mm; μ ≥ 0.6: ≥ 0.5 mm | wedging between chamfer and the controller's lateral stiffness | force-limited, laterally compliant insertion; lower friction; accurate centring |
| peg misses only under randomised servo gain | kp ×1.2: 0/20; full DR 34/50 | gravity compensation with nominal kp over-lifts the arm; integral clamp 1 mm too small | integral clamp 5 mm: kp ×1.2 20/20, full DR 50/50 |
| NaN when closing the gripper on a randomised cube | stack full DR seed 10032 | heavier + rotated cube + longer step together | dt 1 ms fixed it; replay the logged draw to bisect factors |
| handle slides in the fingers, drawer lurches | slip 20–35 mm at frictionloss ≥ 10 N | grip force/friction of the servo fingers below the slide's dry friction | more grip force or friction, or a hook-shaped grasp |
| simulation "resets" silently | refsafe off at dt 10 ms: state reset by MuJoCo after a bad acceleration | MuJoCo resets on `mjWARN_BADQACC` | check `data.warning` counters, not only `isfinite` |
| MJX and CPU disagree from the first step | arm 9.0e-4 rad after one tick with implicitfast, even in float64; 2e-16 with Euler | C excludes force-clamped actuators from the implicit velocity derivative, MJX includes them | Euler or no `forcerange` when comparing; otherwise expect the gap while limits are active |
| same MJX batch gives different bits on a rerun | GPU drawer batch: 6.2e-5 difference | non-deterministic GPU reductions (inferred from the flag's effect; HLO not inspected) | `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (all repeats identical) |
| replaying one MJX env in a different batch size gives different bits | N=1 vs N=8: up to 1.2e-4 on every backend | XLA compiles a different program per batch shape | replay with the same N and flags; compare task state with a tolerance |

## 10. Caveats

- Simulation only, scripted baselines with privileged state. No learned policy, no hardware,
  no sim-to-real claim.
- The arm collision model is menagerie's MJX Panda: links never collide, only the hand capsule
  and fingertip pads. The peg is fixed to the hand, so there is no in-hand slip of the peg.
- Seeds per cell are small (5–10 in sweeps, 20–50 for baselines); treat differences of one or
  two episodes as noise. Controller gains were tuned on seeds 0–7 at nominal settings.
- Wall times were measured on a shared laptop (12 cores, a 6 GB GPU with other jobs on it).
- In every result above DR changes `body_mass` without re-running `mj_setConst`, on CPU and MJX
  alike, and does not scale `body_inertia` with the mass factor (the rotational inertia stays
  nominal). This is `DRConfig(mass_mode="mass_only")`, the default. Derived constants then keep
  their nominal values; in C MuJoCo that includes the inertia of the free blocks and of the
  drawer slide, so a block with 1.5 times the mass falls at 1.5 g. `mass_mode="consistent"`
  corrects this. The affected rows run both ways, and the unstable stacking episodes, are in
  [`gpu_scale.md`](gpu_scale.md#correction-randomized-mass-in-the-published-suite).
- Penetration is sampled at the end of each physics step (`contact.dist`), so very short
  overlaps between samples are not seen.
