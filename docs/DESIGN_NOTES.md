# Design notes

## What it does

`vla-manipulation` is a hierarchical tabletop manipulation system in MuJoCo. A local, pretrained
Qwen2.5-1.5B-Instruct model (few-shot, not fine-tuned) turns a natural-language instruction into a
validated sequence of skill calls, and one language-conditioned ACT policy, trained from scratch
in this repository on 767 scripted demonstrations stored in LeRobot v3.0 format, executes each
skill from two 96x96 camera images on a simulated Franka Panda. Everything is simulation: the
demos, training and evaluation all run in MuJoCo, and no physical robot was used. The scripted
expert reads privileged simulator state and serves as both the demonstrator and the upper
reference.

## How it works

```mermaid
flowchart LR
  I["instruction + scene object list"] --> PL["src/vlam/planner/llm.py<br/>few-shot, grammar-constrained"]
  PL --> VAL["src/vlam/planner/schema.py<br/>schema + scene check"]
  VAL --> SEQ["skill -> canonical instruction"]
  SEQ --> TXT["src/vlam/policy/text_encoder.py<br/>frozen MiniLM"]
  TXT --> ACT["src/vlam/policy/act.py<br/>CVAE transformer, FiLM ResNet-18"]
  CAM["front + wrist RGB, proprio"] --> ACT
  ACT --> RUN["src/vlam/policy/runner.py<br/>temporal ensembling"]
  RUN --> IK["src/vlam/envs/ik.py<br/>damped least squares IK"]
  IK --> ENV["src/vlam/envs/tabletop.py<br/>MuJoCo scene"]
  ENV --> CAM
  EXP["src/vlam/expert/scripted.py<br/>privileged state"] --> DATA["src/vlam/data/lerobot_io.py<br/>LeRobot v3.0"]
  DATA --> ACT
  ENV --> EV["src/vlam/eval/rollout.py<br/>success + failure category"]
```

1. **Scene.** [src/vlam/envs/scene.py](../src/vlam/envs/scene.py) builds the table, three of four
   cubes, bin, drawer and push pad with `MjSpec` around the unmodified menagerie Panda;
   [src/vlam/envs/tabletop.py](../src/vlam/envs/tabletop.py) randomises the layout per episode by
   moving static bodies through `model.body_pos`, renders the two cameras and steps 50 physics
   substeps per 10 Hz action. [src/vlam/envs/tasks.py](../src/vlam/envs/tasks.py) defines the four
   skills and their state-based success checks.
2. **Expert and data.** [src/vlam/expert/scripted.py](../src/vlam/expert/scripted.py) is a
   closed-loop phase machine over TCP waypoints. [scripts/collect_demos.py](../scripts/collect_demos.py)
   with [src/vlam/data/rollout.py](../src/vlam/data/rollout.py) adds DART-style action noise to
   some episodes and pre-conditions others with an earlier skill; successful episodes are written
   with the official LeRobot writer in [src/vlam/data/lerobot_io.py](../src/vlam/data/lerobot_io.py).
3. **Policy.** [src/vlam/policy/act.py](../src/vlam/policy/act.py) implements ACT in PyTorch:
   a truncated ResNet-18 whose feature maps are FiLM-modulated by the frozen sentence embedding
   ([src/vlam/policy/text_encoder.py](../src/vlam/policy/text_encoder.py)), a CVAE encoder over the
   action chunk, and a transformer decoder that outputs 20 x 4 actions (TCP xyz + gripper).
   [src/vlam/policy/data.py](../src/vlam/policy/data.py) builds chunk samples;
   [scripts/train_policy.py](../scripts/train_policy.py) trains from the configs in
   [configs/](../configs/).
4. **Execution.** [src/vlam/policy/runner.py](../src/vlam/policy/runner.py) runs closed loop and
   blends overlapping chunks; [src/vlam/envs/ik.py](../src/vlam/envs/ik.py) turns the TCP target
   into joint position targets with a fixed top-down orientation.
5. **Planner.** [src/vlam/planner/llm.py](../src/vlam/planner/llm.py) prompts the LLM;
   [src/vlam/planner/grammar.py](../src/vlam/planner/grammar.py) restricts decoding to tokens that
   keep the output a valid prefix of the plan grammar;
   [src/vlam/planner/schema.py](../src/vlam/planner/schema.py) validates the plan against the
   scene and refuses infeasible ones; [src/vlam/planner/rule_based.py](../src/vlam/planner/rule_based.py)
   is the keyword baseline.
6. **Evaluation.** [scripts/eval_policy.py](../scripts/eval_policy.py) runs 50 seeded trials per
   skill; [src/vlam/eval/rollout.py](../src/vlam/eval/rollout.py) assigns each failure one
   category; [scripts/eval_planner.py](../scripts/eval_planner.py) scores the 70-instruction
   benchmark; [scripts/run_long_horizon.py](../scripts/run_long_horizon.py) runs oracle/LLM plans
   with expert/policy executors on the same 50 seeds; [scripts/grounding_probe.py](../scripts/grounding_probe.py)
   measures where the gripper first descends for each named cube.

## Key equations

**Damped least-squares IK with null-space posture** ([src/vlam/envs/ik.py](../src/vlam/envs/ik.py),
`solve`). With task error $e$ (position, plus weighted orientation error), Jacobian $J$, damping
$\lambda = 10^{-2}$ and rest posture $q_{rest}$:

$$\Delta q = J^\top (JJ^\top + \lambda^2 I)^{-1} e \;+\; \big(I - J^{\dagger}J\big)\,k_{ns}(q_{rest} - q), \qquad J^{\dagger} = J^\top (JJ^\top + \lambda^2 I)^{-1}$$

iterated up to 30 times and clipped to joint limits; $k_{ns} = 0.05$.

**FiLM conditioning** ([src/vlam/policy/act.py](../src/vlam/policy/act.py), `Backbone.forward`):

$$x' = x \odot (1 + \gamma(t)) + \beta(t), \qquad [\gamma, \beta] = W t + b$$

$x$ is a ResNet feature map, $t$ the frozen MiniLM embedding; $W$ and $b$ are zero-initialised, so
training starts from the unmodulated backbone.

**ACT training loss** ([src/vlam/policy/act.py](../src/vlam/policy/act.py), `ACTPolicy.compute_loss`):

$$\mathcal{L} = \frac{1}{|\text{valid}|}\sum_{k \in \text{valid}} \lVert \hat a_k - a_k \rVert_1 / 4 \;+\; \beta_{KL}\cdot\left(-\tfrac12\sum\big(1 + \log\sigma^2 - \mu^2 - \sigma^2\big)\right)$$

over the 20-step chunk of normalised actions, excluding padded steps; $\beta_{KL} = 10$. The latent
is sampled as $z = \mu + \sigma\epsilon$ during training.

**Temporal ensembling** ([src/vlam/policy/runner.py](../src/vlam/policy/runner.py), `act`):

$$a_t = \frac{\sum_i w_i\,\hat a_t^{(i)}}{\sum_i w_i}, \qquad w_i = e^{-m i},\ m = 0.01$$

over all predicted chunks that cover step $t$, with $i = 0$ the oldest.

**Wilson 95 % interval** ([scripts/eval_policy.py](../scripts/eval_policy.py), `wilson`). With
$\hat p = k/n$ and $z = 1.96$:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

## Design choices

- **Hierarchical planner + policy instead of a single vision-language-action network**, because
  the LLM only needs to output symbolic skill calls and the pixel-to-action part can be a small
  network trained on local data; the README explains why the system is not called a VLA.
- **Absolute TCP position + gripper at 10 Hz instead of joint actions**, because four numbers are
  easy to learn and inspect and the expert, dataset and policy share one interface. Orientation is
  fixed top-down and IK handles redundancy.
- **DART-style noise and pre-conditioned starts instead of clean expert rollouts only**, so the
  data contains recoveries and the states met inside long-horizon instructions (490 noised and
  235 pre-conditioned of 767 episodes).
- **Official LeRobot writer instead of a look-alike layout**, so the dataset is standard v3.0
  (parquet + AV1 video); one corrupt wrist-video frame is filled with the nearest decodable frame
  and recorded in every training summary.
- **Language enters twice (encoder token and FiLM) instead of only as a token**, so the visual
  features depend on which cube is named.
- **Stride-8 backbone (to layer2) instead of stride 16**, after the grounding probe showed v1
  picked the right cube but localised it coarsely; v3 is the reported model.
- **Grammar over the full colour vocabulary followed by a scene check, instead of a grammar
  restricted to scene objects**, because the restricted grammar cannot express "not here" and
  substituted another cube (infeasible accuracy 0.12 vs 1.00).
- **Separate seed ranges** for demos (0+), skill evaluation (100000+) and long-horizon evaluation
  (200000+), and failure categories from the trace instead of a single pass/fail bit.

## Limits and assumptions

- Simulation only, with no domain randomisation of lighting, textures or camera pose.
- The policy reaches 97/200 against the expert's 195/200; stacking is 3/50 and pushing 14/50.
- Long-horizon success compounds per-skill rates; there is no re-planning or retry.
- The demos contain no placement into an already-occupied bin (an expert bug found later and fixed
  after collection), and that case occurs in two-`pick_place` instructions.
- v1, v2 and v3 were all scored on the same 200 evaluation episodes and v3 was chosen as best, with
  one training seed each; the v3 number is slightly optimistic.
- The 70 planner instructions, labels and keyword baseline were written by one person, and prompt
  v2 was written after reading v1's errors on the same set, so both are optimistic.
- Skill evaluation uses the canonical phrasing; language generalisation of the policy is barely
  tested. Only ACT was trained.
- Success detectors read privileged simulator state.
- Planner latencies are single measurements on a shared machine and varied in a re-run.

## Where the numbers come from

| Result | Value | Producing script | Output file |
|---|---|---|---|
| Expert per-skill success | 195/200 | [scripts/eval_policy.py](../scripts/eval_policy.py) `--controller expert` | [results/eval/expert/summary.json](../results/eval/expert/summary.json) |
| ACT v3 per-skill success | 97/200; pick_place 32/50 (0.501-0.759), stack 3/50, push 14/50, drawer 48/50 | [scripts/eval_policy.py](../scripts/eval_policy.py) `--controller policy` | [results/eval/act_v3/summary.json](../results/eval/act_v3/summary.json) |
| Ablations v1 / v2 / n50 | 72 / 58 / 55 of 200 | [scripts/eval_policy.py](../scripts/eval_policy.py) | [results/eval/act_v1/summary.json](../results/eval/act_v1/summary.json), [act_v2](../results/eval/act_v2/summary.json), [act_v1_n50](../results/eval/act_v1_n50/summary.json) |
| Grounding probe v3 | median 2.39 cm to the named cube | [scripts/grounding_probe.py](../scripts/grounding_probe.py) | [results/diagnostics/grounding_act_v3.json](../results/diagnostics/grounding_act_v3.json) |
| ACT v3 training | 30000 steps, 11,435,780 params, 4419.2 s, 1.62 GB peak VRAM | [scripts/train_policy.py](../scripts/train_policy.py) | [results/train/act_v3/train_summary.json](../results/train/act_v3/train_summary.json), [train_log.csv](../results/train/act_v3/train_log.csv) |
| Planner exact match, prompt v2 | 0.80 (free decoding, 2.38 s mean latency) | [scripts/eval_planner.py](../scripts/eval_planner.py) | [results/planner/prompt_v2/planner_metrics.json](../results/planner/prompt_v2/planner_metrics.json) |
| Planner table, all modes and baseline | see table | [scripts/eval_planner.py](../scripts/eval_planner.py) | [results/planner/prompt_v2/planner_table.md](../results/planner/prompt_v2/planner_table.md), [prompt_v1](../results/planner/prompt_v1/planner_table.md) |
| Long horizon, full system | 2/50, goal completion 0.366 | [scripts/run_long_horizon.py](../scripts/run_long_horizon.py) | [results/long_horizon/summary.json](../results/long_horizon/summary.json) |
| Long horizon, oracle+expert / llm+expert | 46/50 / 31/50; planner exact match 0.66 | [scripts/run_long_horizon.py](../scripts/run_long_horizon.py) | [results/long_horizon/summary.json](../results/long_horizon/summary.json) |
| Dataset | 767 episodes, 56737 frames, 77.7 MB | [scripts/collect_demos.py](../scripts/collect_demos.py), [scripts/dataset_card.py](../scripts/dataset_card.py) | [results/data/dataset_card.md](../results/data/dataset_card.md), [results/data/collection_stats.json](../results/data/collection_stats.json) |
