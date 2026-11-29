# FlashRT-Train

**Native step execution for training embodied models — the training half of
[FlashRT](https://github.com/flashrt-project/FlashRT), the same engine family
that runs them at inference.**

FlashRT-Train takes one model's training step — forward, backward, gradient
path, optimizer — and executes it as a native, statically scheduled pipeline
of kernels for one hardware target, behind a C ABI. The host keeps its model
definition, its data pipeline, its checkpoint format and its training loop;
one call, `loss = step(batch)`, replaces the step. The gain comes from two
places and nothing else: **kernels** (fused, written to the model's shapes and
rounding points) and **execution structure** (one static schedule instead of
thousands of framework-dispatched ops, activation budgets decided by the
engine, optimizer and collectives overlapped with the backward). No
precision is traded for it: a step is accepted only when its loss and
gradients are bit-identical to the host's, or within the host's own
one-code noise ([docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)).

Three things set it apart:

- **Training and inference from one engine.** FlashRT runs the same models
  for inference; FlashRT-Train trains them. The forward kernels are shared by
  construction, and the roadmap closes the loop — one kernel set for the
  training forward and the deployed pipeline, so that what is trained is what
  runs ([docs/ROADMAP.md](docs/ROADMAP.md), M2.5 and M7). On-policy
  improvement runs that way already: a policy's rollouts and its updates on
  one arithmetic (below, and [docs/POLICY.md](docs/POLICY.md)).
- **Framework-independent.** The engine does not know what a framework is: it
  takes device pointers and returns a loss. The same library sits under a
  PyTorch host, a JAX host or a native training loop, with the same numbers
  and the same tests — the receipts below are against openpi's PyTorch and
  JAX trainers and against LeRobot, all from one build.
- **Embodied models, not one policy.** The first pipeline is π0.5 (a 3.6B
  vision-language-action model: SigLIP, PaliGemma, an action expert, a flow
  matching objective). The construction — a per-model contract, a per-target
  kernel bundle, declared precision profiles, gates against the host — is
  what the repository is; VLAs and world-action models follow the same path
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

## Quick start

```bash
git clone https://github.com/LiangSu8899/FlashRT-Train.git && cd FlashRT-Train
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80   # 80: A100/A800, 90: H100/H800
cmake --build build -j 2 && pip install -e .
export FRT_TRAIN_LIB=$PWD/build/libflashrt_train.so
# the public π0.5 base checkpoint (lerobot/pi05_base, safetensors) as $CKPT; the openpi form of the engine:
export FRT_TRAIN_OBJECTIVE=flow_matching FRT_TRAIN_PROFILE=openpi_bf16 FRT_TRAIN_ADAMW=foreach FRT_TRAIN_TEXT_TOKENS=200 FRT_TRAIN_MAX_GRAD_NORM=1
build/tests/step_digest $CKPT 1 2                                 # two training steps, digests of grads / params / moments
build/tests/bench_step $CKPT 8 6 2 --activation-budget-gib auto   # step time at batch 8
```

From Python, one call per step:

```python
from flashrt_train.native import Trainer
trainer = Trainer(ckpt, device=0, profile="openpi_bf16", objective="flow_matching", adamw="foreach", text_tokens=200, max_grad_norm=1.0)
result = trainer.step(images, lang_tokens, lang_masks, actions, noise, lr=lr, time=times)   # loss and clip statistics
```

Building, the three hosts (openpi PyTorch, openpi JAX, LeRobot), the
reference dumps, every test and benchmark command:
**[docs/USAGE.md](docs/USAGE.md)**. How a result
is judged: **[docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)**. The numbers below
with their method and machine state: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.
The two ways the engine is called, a native pipeline per model and a host's
own loop, and what each must show: **[docs/PIPELINES.md](docs/PIPELINES.md)**,
**[docs/HOSTS.md](docs/HOSTS.md)**; what exists for each model, on one card:
[π0.5](docs/PI05.md), [the language-model policy](docs/LM.md).

## Speed

Same GPU, same window, host and engine interleaved, medians over the timed
steps; one A800 80 GB. Every host is measured in its own training form and the
engine in the host's precision form where it has one (the openpi JAX form holds
fp32 masters for every parameter); the engine's gradients are the host's,
bitwise or within its one-code noise.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hosts_step_dark.svg">
  <img alt="π0.5 training step time, openpi PyTorch, openpi JAX and LeRobot hosts vs FlashRT-Train, batch 1/4/8 on one A800" src="docs/assets/hosts_step_light.svg" width="860">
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
([docs/EQUIVALENCE.md](docs/EQUIVALENCE.md), partial-parameter forms).

Where the time goes against the openpi PyTorch host, by sub-structure (the
host's time from CUDA events at its module boundaries, the engine's from its
profiled ranges; the host's two checkpointing forms):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/openpi_torch_parts_dark.svg">
  <img alt="π0.5 training step by sub-structure at batch 8: SigLIP, joint transformer, recompute, clip, AdamW" src="docs/assets/openpi_torch_parts_light.svg" width="900">
</picture>

Milliseconds behind every multiple, per-batch breakdowns, every host form
(LeRobot's partial-parameter forms among them), the machine state of every run
and how to read the LeRobot rows (its bf16 form keeps the vision tower in fp32):
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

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
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) § 6, usage in
[docs/USAGE.md](docs/USAGE.md) § 5.

## On-policy improvement

A policy trained on its own rollouts is computed twice: when it acts, and when
the trainer recomputes what it did. An on-policy update weighs every recorded
transition by the ratio of the two, and before the first update that ratio is 1
only if the trainer's forward is the rollout's arithmetic. The engine runs its
one forward on the inference schedule as well (the prefix once per
observation, its keys and values kept; the action expert per denoising step)
with GEMM algorithms that do not depend on the batch, so the update's forward
returns the rollout's velocity bit for bit, at any batch width and order
([docs/POLICY.md](docs/POLICY.md)).

`flashrt_train.rl` is the host side built on it ([docs/RL.md](docs/RL.md)):
policy gradients for the π0.5 flow policy after πRL (the flow-SDE transition
as the scored step, PPO over action chunks, a critic on the language model's
output), written from the papers, with what the papers leave open stated
choice by choice. Around the algorithm:

- **A replay check every iteration.** Before the first step the update's
  forward re-reads the fresh rollout: the velocity elements that differ and
  the log-ratio as the update forms it. Both are zero; any other reading is a
  defect.
- **Steps that are not rounded away.** fp32 master weights under the update by
  default; the first iteration reports the share of stored values that changed.
- **Addressed randomness.** Every draw is addressed by seed, purpose, episode
  and decision, so an episode does not depend on the batch that served it, and
  a run resumed at an iteration is the run that did not stop, field for field.
- **The prefix computed once.** A transition's prefix is kept as a record and
  the update evaluates the action expert against it, on one device or as a
  data-parallel group whose records never move.
- **No tensor framework under the loop.** The surrogate, its gradient and the
  critic are the engine's, stated operation by operation and held bit for bit
  to a framework's evaluation of the same expressions; the buffers live on the
  device through the C ABI; the rest is numpy.

Next to the same loop over openpi's PyTorch model, in one process and
window on one A800 (synthetic observations, ten sampler steps, the action
expert training; [docs/POLICY.md](docs/POLICY.md) § 5):

| rollout width / minibatch | rollout, per sample | update on the kept prefix | elements of a fresh rollout the update's forward does not reproduce |
|---|---|---|---|
| 8 / 4 | 29.8 ms, **1.9×** | 24.7 ms, **3.7×** | engine 0 of 115 200; host 115 198 |
| 32 / 8 | 26.0 ms, **1.6×** | 29.1 ms, **3.3×** | engine 0 of 460 800; host 268 265 |
| 32 / 32 | 26.1 ms, **1.6×** | 57.2 ms, **2.3×** | engine 0; host 0 |
| 64 / 64 | 25.9 ms, **1.6×** | 97.9 ms, **2.3×** | engine 0; host 0 |

× = the host's time ÷ the engine's. The host reproduces its rollout only
when the minibatch is the rollout's width; the engine at any width and order.

[examples/ppo_libero.py](examples/ppo_libero.py) is the loop on LIBERO;
`tests/rl` holds the formula tests (CPU). Usage in
[docs/USAGE.md](docs/USAGE.md) § 6.

The other family of improvement is there as well: advantage-conditioned
supervision from collected experience, RECAP's algorithm 1 (π\*0.6) with π0.5,
stage by stage ([examples/recap_algorithm1.sh](examples/recap_algorithm1.sh)):
a distributional value function, an improvement mark in the prompt, the whole
policy trained by the engine's supervised step in a data-parallel group.

## Status

Pre-alpha. The native π0.5 training step (`native/`) runs on sm80 and is tested
against the openpi PyTorch host (`tools/hosts/openpi/dump_reference_openpi.py` produces the
reference; `tests/native/` holds the kernel, forward, backward and step tests).
Partial-parameter forms (frozen parameters by name fragment, PEFT LoRA
adapters) are taken by every entry point and gated like the full step.
Four precision profiles are implemented ([native/models/pi05/profiles.h](native/models/pi05/profiles.h)):
the openpi PyTorch profile (bf16 backbone with the host's fp32 parameters),
the openpi JAX profile (the same points, the adaptive-norm dense layers in
bf16, fp32 masters for every parameter), an all-bf16 profile, and an
fp32-master profile trained under bf16 autocast. The policy schedule and the
on-policy loop over it (`flashrt_train.rl`) run on sm80, on one device or a
data-parallel group. On one H100 the `cuda_sm90` target computes FlashRT's
H100 pipeline's arithmetic, so a rollout the pipeline serves is the one the
trainer recomputes, bit for bit ([docs/BENCHMARKS.md](docs/BENCHMARKS.md) § 7);
a group of H100s is not read yet. A run's state is saved and restored by parameter and byte
range (`flashrt_train.train_state`). Nothing here is released
yet; see [docs/ROADMAP.md](docs/ROADMAP.md) for the order of work and
[CONTRIBUTING.md](CONTRIBUTING.md) for the rules every change follows.

## What it is, and is not

| FlashRT-Train is | FlashRT-Train is not |
|---|---|
| A step-execution engine for embodied models: native forward + backward + gradient path + optimizer per `(model, target)` | A trainer or a training framework |
| Framework-independent: the same library under PyTorch, JAX or a native loop, through a C ABI | A replacement for the host's training loop, logging or checkpointing; its data module is a frame cache and a device-side feed under the host's own dataset, not a data framework |
| Shown equivalent to the host on every target, bitwise or against the host's own noise; one kernel set for training and inference on the roadmap | "Faster" without a numerical account; a lower-precision shortcut |
| Built for the training hardware people actually use: NVIDIA A/H-class GPUs, Hygon DCUs, then others | A single-vendor library |

## The engine from a host

The engine is one shared library behind a C ABI
([native/api/flashrt_train.h](native/api/flashrt_train.h)): a trainer loads a
checkpoint under a precision profile and an objective, every step takes the
host's device tensors (images, token ids, actions, noise) plus host-side masks
and times, and returns the loss and the clip statistics; parameters, gradients
and optimizer states stay in the trainer and are read or written per parameter.
[flashrt_train/native.py](flashrt_train/native.py) wraps it with ctypes for
PyTorch tensors (`data_ptr()`) or anything with a CUDA array interface:

`tests/native/pi05/test_c_abi` checks that a step through the library and the same
step through the engine's C++ interface are bit for bit the same.

Activation memory is budgeted automatically: the first step at a batch size
recomputes every layer in the backward and measures the arena's high-water
mark; later steps keep as many layer activations as the arena has room for
above it. Gradients are the same bits whatever is kept, so the batch size is
bounded by the parameters, gradients and optimizer states alone (on an 80 GB
A800, batch 32 per GPU for π0.5 with the fp32-master optimizer sharded over
two GPUs; `activation_budget` sets a fixed budget instead).

Beyond the base inputs a step takes what a host's model variants need, each off
unless the host uses it: per-element loss weights (`loss_mask`, the host's
padding mask: the loss is the weighted sum over the bf16-rounded weight count,
exactly as the host divides it); a soft prompt (`soft_prompt_tokens` learned
tokens of `model.soft_prompt_embeddings[dataset_id]` appended after the text,
`dataset_id` per sample, the parameter joining the training graph only then);
and an image history (`image_frames` frames per camera, oldest to current,
images `[batch, frames, 3, 224, 224]`), where the SigLIP tower follows the
host's space-time form: a sinusoidal temporal embedding added to the stream at
the top of every layer that still sees several frames, a causal attention over
the frames of each token position with the layer's own attention weights every
`mem_attention_every` layers, and from layer `mem_drop_after` on (two thirds of
the depth by default) the current frame alone.

Partial-parameter training is declared, not patched in: `frozen` (name
fragments; a parameter whose name contains one is frozen, e.g. `vision_tower`
or `paligemma.`) and `adapter` (a PEFT LoRA adapter directory, whose pairs
load as fp32 parameters `<linear>.lora_A.weight` / `.lora_B.weight` next to
the linear's weight, every base parameter frozen). A frozen parameter gets no
gradient and no optimizer state, and the backward leaves out what only frozen
parameters would need: a frozen tower is not walked; a frozen PaliGemma leaves
out the VLM half of every joint layer and runs the attention backward over the
action tokens' rows alone. An adapted linear runs as PEFT's,
`y = base(x) + B(A(x_f32)) * alpha/r` in fp32, rounded to the base output's
dtype.

Three choices change only the accumulation order and are judged at the sigma
level ([docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)): the GEMM algorithm
(`gemm_algo`: the heuristic's first choice, or `autotune`, which times the
ranked candidates on each shape's first call), the language model's gate and
up projections as one GEMM (`mlp_gate_up`, fused by default), the attention
rows' key pitch (`key_pitch`, aligned to 8 keys by default) and the joint
attention's score precision (`attention_logits`: `bf16`, the eager host's
rounding point, by default; `fp32`, the fused SDPA kernels' rounding point).
Each is a `Trainer` argument / `frt_trainer_config` field, or the environment
variable of the same name (`FRT_TRAIN_GEMM_ALGO`, `FRT_TRAIN_MLP_GATE_UP`,
`FRT_TRAIN_KEY_PITCH`, `FRT_TRAIN_ATTENTION_LOGITS`) when the field is left
unset.

Several GPUs run data-parallel: one process per GPU, each with the whole model;
rank 0 makes a communicator id (`comm_unique_id()`), the host hands it to every
rank (`Trainer.set_comm`), and the ranks' gradients are averaged the way
DeepSpeed averages them (each divided by the world size, then summed in bf16),
layer by layer as the backward finishes them, so the reduction overlaps the
rest of the backward. By default the optimizer is sharded like ZeRO: every rank
owns one slice of every layer, the layer's gradient is reduce-scattered, each
rank updates its slice (fp32 master and moments for its slice only) and the
updated parameters are all-gathered; `shard_optimizer=False` keeps every rank
updating everything after an all-reduce. With clipping, or a profile with bf16
shadows, the update waits for the whole gradient and the gather follows the
optimizer's step. Under gradient accumulation nothing is reduced behind a
backward: every rank sums its own backwards, as many as it has, and the
optimizer step reduces the sums once, so the ranks of a group can hold unequal
shares of one batch. `tools/pi05/data_parallel_check.py` runs a few steps in each of
these forms on two or more GPUs and checks that every rank ends on the same
parameters.

A run resumes on the same bits from its trained parameters, the optimizer's
state of each and the step count. The optimizer's state is addressed by
parameter and byte, the same for any group: `Trainer.state_range` gives the
bytes a trainer holds (all of a state, or its rank's slice once the optimizer
is sharded), and `read_state` / `write_state`, `read_param_bytes` /
`write_param_bytes` move ranges of them through host memory. The files a
sharded group's ranks write can therefore be restored into a group that shares
the state differently. `flashrt_train.train_state` saves a run this way
(`save_training_state` on every rank into one directory, `load_training_state`
into a trainer that has not stepped); `tools/pi05/resume_check.py` checks a run
stopped and resumed through it against the run that did not stop, on one
device and in a group.

## Layout

```
native/        the engine (C++ / CUDA) behind the C ABI: api/ (the ABI), core/, kernels/, models/<model>/ (the step and
               the policy schedule of each model), rl/ (the critic head), runtime/ (execution without a framework);
               targets/<target>/ and models/<model>/targets/<target>/ = what a card class decides, in one place
apps/          train_pi05: an executable over native/runtime, supervised training from pre-processed batches, no Python
flashrt_train/ the Python side, over the C ABI: native.py = the binding; rl/ = π0.5's on-policy pipeline (numpy and the
               engine); lm/ = the language-model policy's binding and pipeline; data/ = frame cache, GPU augmentation,
               prefetch; hosts/ = what a host's own loop needs; device, batches, train_state = arrays on the device,
               batch sets, a run's state
examples/      entry scripts of the loops (on-policy fine-tuning and evaluation on LIBERO, RECAP's stages)
tests/         tests/native/{kernels,pi05,lm} = kernel-level and model-level tests against the host reference;
               rl/, hosts/ = formula tests on the CPU
tools/         pi05/, lm/ = each pipeline's checks that take a checkpoint; hosts/<host>/ = a host's reference dumps and
               timing; data/ = the frame cache and the data path; sandbox/ = every check that needs no simulator and no
               dataset, in one command; sigma_assess.py = the sigma-level assessment
benchmarks/    native/ = the benchmark and probe programs; <machine>/ = measured data; the figure script
docs/          architecture, equivalence, pipelines and hosts, a page per model, the policy schedule, on-policy improvement, roadmap
```

The tree as it is, where each task starts, and the directory contract it is
being moved to: [docs/LAYOUT.md](docs/LAYOUT.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
