# π0.5 performance reference

All timings below use one GPU. The supervised benchmark measures an optimizer step, the PPO benchmark times environment collection and an update, and the inference benchmark times a single policy call. Each section states its boundary.

## Supervised training

Median milliseconds per complete step, including the forward pass, backward pass, gradient clipping and AdamW. Each cell lists **batch 1 / 4 / 8**. The PyTorch columns use the host’s actual checkpointing setting. LeRobot uses its BF16 training form. Compare openpi JAX with the JAX-form engine, which retains FP32 parameter masters and attention scores.

| GPU | FlashRT-Train | openpi PyTorch, checkpointing on | openpi PyTorch, off | LeRobot BF16 | FlashRT-Train, JAX form | openpi JAX |
|---|---:|---:|---:|---:|---:|---:|
| A800 SXM | 132.7 / 344.6 / 624.0 | 573.8 / 836.6 / 1340.9 | 432.9 / 655.3 / 1070.7 | 346.0 / 614.2 / 995.5 | 162.6 / 373.2 / 649.1 | 292.2 / 675.5 / 1159.1 |
| A100 SXM | 135.3 / 359.7 / 654.4 | 700.7 / 899.1 / 1399.9 | 479.1 / 684.0 / 1104.3 | 399.3 / 629.3 / 1030.3 | 165.1 / 389.0 / 679.3 | 295.7 / 655.6 / 1104.2 |
| H100 PCIe | 105.9 / 245.1 / 434.0 | 796.0 / 816.8 / 1098.5 | 507.1 / 566.7 / 817.3 | 443.1 / 510.5 / 767.6 | 131.5 / 269.6 / 463.8 | 227.8 / 449.2 / 727.0 |
| H100 SXM | 70.3 / 152.3 / 272.4 | 347.1 / 417.5 / 636.8 | 250.0 / 322.2 / 506.1 | 211.1 / 323.7 / 508.4 | 85.7 / 168.7 / 285.0 | 157.6 / 299.1 / 472.7 |
| H200 | 67.4 / 147.5 / 259.2 | 414.1 / 437.1 / 619.5 | 293.8 / 320.9 / 473.5 | 227.0 / 298.8 / 463.5 | 77.3 / 156.7 / 268.1 | 106.8 / 227.8 / 378.7 |

Across the host forms and batches above, the smallest host/engine ratio is 106.8 / 77.3 on H200 (JAX form, batch 1), and the largest is 796.0 / 105.9 on H100 PCIe (PyTorch with checkpointing, batch 1). These give the README range of 1.4–7.5×. The A800 and H100 PCIe entries use the repository’s recorded host comparisons. The H100 PCIe hosts used the faster of two rounds and were CPU-bound at small batches. The A100 and H100 SXM runs were collected on December 1, 2026, and the H200 run on December 2. Each panel compares implementations on one machine. System load, host software and GPU configuration vary across machines. [A800 measurements](../benchmarks/a800/hosts.json) · [H100 PCIe measurements](../benchmarks/h100/hosts.json) · [Method, forms and machine state](BENCHMARKS.md)

## On-policy PPO

One A800, LIBERO-10 tasks 0 and 7, 16 environments × 4 episodes. These are the **second measured iteration** of each run, in seconds. Each implementation sampled its own trajectories. Rollout includes simulation, so it measures policy collection in the environment. The three times within a row have overlapping scopes.

| Implementation | Full iteration | Rollout within iteration | Extra old-policy scoring pass |
|---|---:|---:|---:|
| FlashRT inference + FlashRT-Train | 114.7 s | 108.5 s | 0 s |
| RLinf + PhyAI | 701.0 s | 239.6 s | 88.8 s |
| RLinf + Hugging Face | 720.7 s | 303.7 s | Unreported |

RLinf uses its step timer. FlashRT-Train sums collection, update, weight synchronization and its replay check. The PPO policy still evaluates log-probabilities. **0 s** refers to the extra forward pass for old-policy rescoring. The measured PhyAI rescore is included in its 701.0 s total. Against that run the full-iteration speedup is 701.0 / 114.7 = **6.11×**. Against RLinf + Hugging Face the full-iteration speedup is 720.7 / 114.7 = **6.28×**. Against PhyAI the collection speedup is 239.6 / 108.5 = **2.21×**. The full difference includes both rollout and update execution. These are timings from one measured iteration per run; the per-run simulator trajectories and benchmark logs are not distributed with this repository.

### What the PPO update computes

Both actors trained the action expert and a value head over four PPO epochs (global batch 512, microbatch 128). The measured RLinf configuration set `train_expert_only=True` and froze 477 SigLIP and language-model parameter tensors. Its actor forward builds the visual-language prefix for each update minibatch. In the FlashRT arm, inference hands the frozen prefix to the trainer once per decision. The trainer gathers those records in minibatch order and runs the action expert on them. The value head still trains. This reuse requires the same prefix inputs and unchanged prefix weights and preprocessing. Cross-engine bitwise agreement makes the stored prefix interchangeable with local replay. [RLinf actor forward at the measured revision](https://github.com/RLinf/RLinf/blob/58d1b9abd6c65dd2dce7fdf57afedfdd9273ef9c/rlinf/models/embodiment/openpi/tasks/rl.py#L422) · [FlashRT prefix handoff](RL.md) · [Kept-prefix update](../flashrt_train/rl/ppo.py)

The second PhyAI iteration reported **460.2 s** for `actor_training`, including **88.8 s** of old-policy rescoring. That leaves **371.4 s** for the remaining update phase. FlashRT-Train recorded **5.54 s** in `update_s` (about **67×** for this phase) and reused rollout log-probabilities directly. Its separate replay check took **0.17 s** and weight synchronization **0.48 s**. The 371.4 s and 5.54 s are whole update-phase readings from different implementations. A separate same-engine A800 comparison isolates prefix reuse more closely: at rollout width 32 and update minibatch 32, the update took **57.2 ms** with the prefix retained and **828.6 ms** with it recomputed. [Paired policy timings](POLICY.md)

### Replay at fixed weights

In isomorphic mode the sampler supplies the actions, denoising trace and prefix in the trainer’s layout. With the same weights, observations, prompt and noise, identical log-probabilities give an initial likelihood ratio of exactly one. During PPO optimization the policy weights change and the ratio can move. The H100 cross-engine test recorded zero differences among 12,800 actions, 128,000 states, 128,000 velocities and 80 log-probabilities. A800 validation also checked intermediate tensors and an environment loop. For host-gradient equivalence, use the host’s own numerical variability as the reference. [Numerical acceptance](EQUIVALENCE.md) · [SM80 validation](https://github.com/flashrt-project/FlashRT/pull/274) · [SM90 validation](https://github.com/flashrt-project/FlashRT/pull/273)

### Single native inference call

BF16, batch 1. Each cell gives **deploy / train_isomorphic** p50 in milliseconds, using the default algorithm for each mode. A shape is cameras × action horizon × denoising steps. The timed FlashRT call includes host input handling and action return. Prompt setup, graph capture and LIBERO simulation are outside this timer. A dash indicates a shape without a paired reading in this comparison.

| GPU | 2 × 10 × 5 | 2 × 10 × 10 | 3 × 50 × 10 |
|---|---:|---:|---:|
| A800 SXM | 23.20 / 28.80 | 30.40 / 36.90 | 36.50 / 53.50 |
| A100 SXM | 22.83 / 29.47 | 29.21 / 37.58 | 37.53 / 54.20 |
| H100 PCIe | — | 19.20 / 20.80 | 24.10 / 25.70 |
| H100 SXM | 10.72 / 11.82 | 14.96 / 16.24 | 18.06 / 18.89 |
| H200 | 9.98 / 11.16 | 13.93 / 15.41 | 16.97 / 17.98 |

The batched synthetic measurements later on this page exercise the Train policy schedule and an openpi host. The measured PPO loop above uses the separate FlashRT inference backend. [Policy timing protocol](POLICY.md)

### Run with FlashRT inference

Build FlashRT-Train for your GPU as in the [quick start](../README.md#quick-start). Install the FlashRT PyTorch frontend and native backend exposing batched isomorphic inference and prefix handoff. The SM80 integration at revision 36e3e9b0 is one reference for the A800 configuration. Follow its build and validation instructions for your GPU. Install the training-side Python dependencies with `python -m pip install -e '.[libero]'`. LIBERO and its simulator dependencies run in a separate environment. [SM80 build and validation](https://github.com/flashrt-project/FlashRT/blob/36e3e9b09dd330ab8e95d86d6413c31f2965188a/docs/pi05_sm80.md) · [LIBERO setup](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Sampler adapter](../flashrt_train/rl/flashrt_sampler.py)

Set these paths to your installed inputs before running the commands.

- `LIBERO_CKPT` is the LIBERO policy directory containing `model.safetensors` and `assets/physical-intelligence/libero/norm_stats.json`. The supervised base weights in the quick start serve a different task.
- `TOKENIZER` is the PaliGemma SentencePiece model. `OBS_NPZ` is a fixed observation fixture with paired `img_<i>` and `wrist_<i>` uint8 RGB frames, 224 × 224.
- `LIBERO_ROOT`, `SIM_PYTHON` and `LIBERO_CONFIG` point to the LIBERO checkout, its simulator environment’s Python executable and its configured paths directory.

First check the two engines on fixed observations. Look for `FLASHRT_SAMPLER PASS`. Then run two iterations to exercise collection, replay, update and weight handoff. This example demonstrates the integration; the RLinf comparison also depends on its simulator configuration and timing boundary.

```bash
python tools/pi05/flashrt_sampler_check.py --checkpoint-dir "$LIBERO_CKPT" \
  --observations "$OBS_NPZ" --tokenizer "$TOKENIZER"

python examples/ppo_libero.py --sampler flashrt --checkpoint-dir "$LIBERO_CKPT" \
  --tokenizer "$TOKENIZER" --libero "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" \
  --libero-config "$LIBERO_CONFIG" --suite libero_10 --tasks 0,7 \
  --envs 16 --rollouts 4 --iterations 2 --json ppo.jsonl
```

## Detailed host comparisons

The following measurements retain the host forms, hardware and timing windows of the original benchmark series. [Full benchmark protocol](BENCHMARKS.md) · [Engine policy timings](POLICY.md)

Same GPU, same window, medians over the timed steps. Every host is measured in
its own training form and the engine in the host's precision form where it has
one (the openpi JAX form holds fp32 masters for every parameter); the engine's
gradients are the host's, bitwise or within its one-code noise.

### On an H100

One H100 PCIe 80 GB; the engine in the `cuda_sm90` target, the inference
pipeline's arithmetic above; the hosts' faster of two rounds:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/h100/hosts_step_dark.svg">
  <img alt="π0.5 training step time, openpi PyTorch, openpi JAX and LeRobot hosts vs FlashRT-Train, batch 1/4/8 on one H100" src="assets/h100/hosts_step_light.svg" width="860">
</picture>

Step-time multiples, host over engine, at batch 1 / 4 / 8 (engine: 105.9 /
245.1 / 434.0 ms; 1644.6 ms at batch 32):

| host, in its training form | 1 | 4 | 8 |
|---|---|---|---|
| **openpi PyTorch**, gradient checkpointing (its trainer's form) | **7.5×** | **3.3×** | **2.5×** |
| openpi PyTorch, checkpointing off | 4.8× | 2.3× | 1.9× |
| **openpi JAX**, engine in the JAX form (fp32 masters, fp32 scores) | **1.7×** | **1.7×** | **1.6×** |
| openpi JAX, engine in the PyTorch form | 2.2× | 1.8× | 1.7× |
| **LeRobot**, bf16 | **4.2×** | **2.1×** | **1.8×** |
| LeRobot, bf16 + gradient checkpointing | 7.1× | 3.2× | 2.7× |
| LeRobot, fp32 (its config default, TF32) | 4.4× | 2.9× | out of memory |
| LeRobot, `torch.compile` max-autotune | 2.2× | 1.6× | 1.5× |
| LeRobot, PEFT LoRA (r 8) → engine with the same adapter | **6.2×** | **3.2×** | **2.9×** |
| LeRobot, `train_expert_only` → engine with PaliGemma frozen | 5.8× | 3.1× | 3.0× |
| LeRobot, `freeze_vision_encoder` → engine with the tower frozen | 3.4× | 1.8× | 1.5× |

The hosts' batch-1 steps are CPU-bound on this machine (a container of 15
cores); batch 8 is the closer reading of the two programs on the card. The
milliseconds, both rounds and the machine state: [docs/BENCHMARKS.md](BENCHMARKS.md) § 7.

### On an A800

One A800 80 GB, the `cuda_sm80` target, host and engine interleaved:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hosts_step_dark.svg">
  <img alt="π0.5 training step time, openpi PyTorch, openpi JAX and LeRobot hosts vs FlashRT-Train, batch 1/4/8 on one A800" src="assets/hosts_step_light.svg" width="860">
</picture>

Step-time multiples, host over engine, at batch 1 / 4 / 8:

| host, in its training form | 1 | 4 | 8 |
|---|---|---|---|
| **openpi PyTorch**, gradient checkpointing (its trainer's form) | **4.3×** | **2.4×** | **2.15×** |
| openpi PyTorch, checkpointing off | 3.3× | 1.9× | 1.7× |
| **openpi JAX**, engine in the JAX form (fp32 masters, fp32 scores) | **1.8×** | **1.8×** | **1.78×** |
| openpi JAX, engine in the PyTorch form | 2.2× | 1.9× | 1.86× |
| **LeRobot**, bf16 | **2.6×** | **1.8×** | **1.6×** |
| LeRobot, bf16 + gradient checkpointing | 4.1–4.3× | 2.6× | 2.4× |
| LeRobot, fp32 (its config default, TF32) | 3.4× | 2.6× | out of memory |
| LeRobot, `torch.compile` max-autotune | 2.0× | 1.5× | 1.4× |
| LeRobot, PEFT LoRA (r 8, 0.68 M trainable) → engine with the same adapter | **3.3×** | **2.7×** | **2.6×** |
| LeRobot, `train_expert_only` → engine with PaliGemma frozen | 2.5–3.1× | 2.7× | 2.6× |
| LeRobot, `freeze_vision_encoder` → engine with the tower frozen | 2.2× | 1.6× | 1.45× |

The last three rows are the hosts' partial-parameter forms, which the engine
takes as `frozen` name fragments or a PEFT adapter directory: a frozen
parameter gets no gradient and no optimizer state, and the backward leaves
out every part only frozen parameters would need. With PaliGemma frozen or
under LoRA the whole backward is 8–15 ms at batch 1–8, so the step is the
forward plus a few milliseconds, with the trainable gradients the host's
([docs/EQUIVALENCE.md](EQUIVALENCE.md), partial-parameter forms).

Where the time goes against the openpi PyTorch host, by sub-structure (the
host's time from CUDA events at its module boundaries, the engine's from its
profiled ranges; the host's two checkpointing forms):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/openpi_torch_parts_dark.svg">
  <img alt="π0.5 training step by sub-structure at batch 8: SigLIP, joint transformer, recompute, clip, AdamW" src="assets/openpi_torch_parts_light.svg" width="900">
</picture>

Milliseconds behind every multiple, per-batch breakdowns, every host form
(LeRobot's partial-parameter forms among them), the machine state of every run
and how to read the LeRobot rows (its bf16 form keeps the vision tower in fp32):
[docs/BENCHMARKS.md](BENCHMARKS.md).

A step this fast can be fed slower than it runs: LeRobot datasets store the
cameras as AV1 video and every training sample decodes one frame per camera
on the CPU. `flashrt_train.data` is an opt-in feed for that case: the videos
decoded once into a frame cache on the local disk (bit-identical to what
`LeRobotDataset` returns), augmentation on the GPU, the next batch uploaded
while the step runs. In the host loop it is one swap, `CachedLeRobotDataset`
for `LeRobotDataset`; the engine does not change. When it pays, measured on
the A800 node at batch 8 (end-to-end samples/s, hosts' feed → cache):

| recordings | step | cores per device | hosts' feed → cache | gain |
|---|---|---|---|---|
| 480×640 | LoRA, 212 ms | 4 | 16.9 → 36.9 | **2.2×** |
| 480×640 | LoRA, 212 ms | 8 / 16 | 33.5 → 37.0 / 25.9 → 37.0 | 1.1× / 1.4× |
| 224×224 | LoRA, 212 ms | 4 / 8 | 36.5 → 37.0 | none |
| any | full step, 624 ms | 4–128 | ≈ equal | none |

Rule: the cache pays when the step needs more samples per second than the
hosts' feed delivers on your core budget; `tools/data/bench_data_path.py
--host-feed` under `taskset` measures both in one run. Details in
[docs/BENCHMARKS.md](BENCHMARKS.md) § 6, usage in
[docs/USAGE.md](USAGE.md) § 5.

### Synthetic policy rollout and update

Next to the same loop over openpi's PyTorch model (synthetic observations,
ten sampler steps, the action expert training; [docs/POLICY.md](POLICY.md) § 5).
On one H100, in the inference pipeline's arithmetic:

| rollout width / minibatch | rollout, per sample | update on the kept prefix | update with the prefix recomputed |
|---|---|---|---|
| 8 / 4 | 20.0 ms, **2.4×** | 21.9 ms, **6.3×** | 89.7 ms, 2.7× |
| 32 / 8 | 17.3 ms, **1.8×** | 25.3 ms, **5.4×** | 146.5 ms, 2.1× |
| 32 / 32 | 17.5 ms, **1.8×** | 44.2 ms, **3.1×** | 531.2 ms, 1.5× |
| 64 / 64 | 17.3 ms, **1.8×** | 73.4 ms, **2.3×** | 1085.9 ms, 1.4× |

The engine's update reproduces every rollout (0 of 115 200 to 921 600
velocity elements differ); so does the host's on this card and library. On
one A800, in one process and window:

| rollout width / minibatch | rollout, per sample | update on the kept prefix | elements of a fresh rollout the update's forward does not reproduce |
|---|---|---|---|
| 8 / 4 | 29.8 ms, **1.9×** | 24.7 ms, **3.7×** | engine 0 of 115 200; host 115 198 |
| 32 / 8 | 26.0 ms, **1.6×** | 29.1 ms, **3.3×** | engine 0 of 460 800; host 268 265 |
| 32 / 32 | 26.1 ms, **1.6×** | 57.2 ms, **2.3×** | engine 0; host 0 |
| 64 / 64 | 25.9 ms, **1.6×** | 97.9 ms, **2.3×** | engine 0; host 0 |

× = the host's time ÷ the engine's. On the A800 the host reproduces its
rollout only when the minibatch is the rollout's width; the engine at any
width and order, on both cards.



### H100 PCIe operator and stochastic-sampler checks


On an H100, FlashRT's inference pipeline and FlashRT-Train compute one
arithmetic. A rollout the pipeline serves is the rollout the trainer
recomputes, bit for bit, so an on-policy update starts from a ratio of exactly
1 and the policy is trained on the numbers it is deployed with:

| pipeline (FlashRT, `train_isomorphic`) vs trainer (FlashRT-Train, `cuda_sm90`), one H100 | elements that differ |
|---|---|
| every operation of the forward, given the same inputs: SigLIP, projector, prefix, kept keys and values, time conditioning, action expert, output projection, Euler step | **0** |
| a ten-step rollout of eight observations | **0** of 12 800 |
| the stochastic sampler (flow-SDE and hybrid schedules): actions; every step's state; every step's velocity | **0** of 12 800; **0** of 128 000; **0** of 128 000 |
| the log-probabilities the update computes from the pipeline's trace | **0** of 80 |

The step in this arithmetic is within the openpi PyTorch host's own one-code
perturbation, on two batches, as the host's arithmetic is
([docs/EQUIVALENCE.md](EQUIVALENCE.md), "The aligned arithmetic of
`cuda_sm90`"). It costs neither side its speed: the pipeline serves a call in
25.7 ms (24.1 ms in its deploy arithmetic), and the trainer's step at batch 8
is 434 ms, no slower than the same build with every alignment setting off
(437.5–438.5 ms).
