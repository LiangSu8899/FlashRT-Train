# FlashRT-Train

**FlashRT-Train is the training counterpart of [FlashRT](https://github.com/flashrt-project/FlashRT):
a native step-execution engine for Physical AI training.**

FlashRT runs robot policies and world models as model-specific, statically
scheduled native pipelines, one per `(model, hardware)` target, and proves each
pipeline against its reference. FlashRT-Train applies the same construction to
the training step: the forward, the backward, the gradient path and the
optimizer of one model are written as a native pipeline per training target,
driven through a small C ABI, and bound to the host framework as a single
`loss = step(batch)` call. The host keeps its model definition, data pipeline,
checkpoint format and training loop.

Every pipeline ships with its equivalence tests. A step is accepted only when
its loss and parameter gradients are bit-identical to the host's eager step on
the same device, or when it differs from the host no more than the host differs
from itself under a one-code perturbation
(see [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)). Speed is reported only from
same-window, interleaved A/B runs.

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

Building, the two openpi hosts (PyTorch and JAX), the reference dumps, every
test and benchmark command: **[docs/USAGE.md](docs/USAGE.md)**. How a result
is judged: **[docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)**. The numbers below
with their method and machine state: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Speed

Same GPU, same window, host and engine interleaved; medians over the timed
steps. A800 80 GB, one GPU, the openpi PyTorch host in its training form (TF32
on, gradient checkpointing on, foreach AdamW) and without checkpointing; the
engine in the openpi profile with its automatic activation budget.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/openpi_torch_step_dark.svg">
  <img alt="π0.5 training step time, openpi PyTorch host vs FlashRT-Train, batch 1/4/8 on one A800" src="docs/assets/openpi_torch_step_light.svg" width="820">
</picture>

| batch per GPU | host, checkpointing on | host, checkpointing off | engine | engine vs host (on / off) |
|---|---|---|---|---|
| 1 | 574 ms | 433 ms | **133 ms** | **4.3× / 3.3×** |
| 4 | 837 ms | 655 ms | **344 ms** | **2.4× / 1.9×** |
| 8 | 1341 ms | 1071 ms | **624 ms** | **2.15× / 1.7×** |

Against openpi's JAX implementation in its training form (`train_step` under
`jax.jit`, rematerialized blocks, optax AdamW on fp32 parameters), same window:
292 / 668–683 / 1158 ms at batch 1 / 4 / 8. The engine in the PyTorch host's
form above is **2.2× / 1.9× / 1.86×** faster; in the JAX host's own form
(`openpi_jax` profile, fp32 masters for every parameter, fp32 attention
scores: 163 / 373 / 649 ms, the difference being the optimizer's fp32 memory
traffic) it is **1.8× / 1.8× / 1.78×** faster.

Where the time goes, by sub-structure (the host's time from CUDA events at its
module boundaries, the engine's from its profiled ranges):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/openpi_torch_parts_dark.svg">
  <img alt="π0.5 training step by sub-structure at batch 8: SigLIP, joint transformer, recompute, clip, AdamW" src="docs/assets/openpi_torch_parts_light.svg" width="900">
</picture>

The gradients behind these times are the host's: bitwise where the arithmetic
is the same, and within the host's own one-code noise where only the
accumulation order differs ([docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)). The
full tables, the per-batch breakdowns, the JAX host and the machine state of
every run are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Status

Pre-alpha. The native π0.5 training step (`native/`) runs on sm80 and is tested
against the openpi PyTorch host (`tools/dump_reference_openpi.py` produces the
reference; `tests/native/` holds the kernel, forward, backward and step tests).
Four precision profiles are implemented ([native/models/pi05/profiles.h](native/models/pi05/profiles.h)):
the openpi PyTorch profile (bf16 backbone with the host's fp32 parameters),
the openpi JAX profile (the same points, the adaptive-norm dense layers in
bf16, fp32 masters for every parameter), an all-bf16 profile, and an
fp32-master profile trained under bf16 autocast. Nothing here is released
yet; see [docs/ROADMAP.md](docs/ROADMAP.md) for the order of work and
[CONTRIBUTING.md](CONTRIBUTING.md) for the rules every change follows.

## What it is, and is not

| FlashRT-Train is | FlashRT-Train is not |
|---|---|
| A step-execution engine: native forward + backward + gradient path + optimizer per `(model, target)` | A trainer or a training framework |
| Bound to PyTorch (first) and JAX (second) through a C ABI | A replacement for the host's data pipeline, logging or checkpointing |
| Shown equivalent to the host on every target, bitwise or against the host's own noise | "Faster" without a numerical account |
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

`tests/native/test_c_abi` checks that a step through the library and the same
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
updating everything after an all-reduce.

## Layout

```
native/        C++/CUDA engine: shared semantic contract, per-target bundles, C ABI
flashrt_train/ Python package: frontends (torch, jax)
tests/         kernel-level and step-level tests against the host reference
tools/         host reference dumps and the sigma-level assessment
benchmarks/    same-window A/B receipts (data) and the figure script
docs/          architecture, equivalence, roadmap
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
