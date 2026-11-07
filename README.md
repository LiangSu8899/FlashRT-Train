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

## Status

Pre-alpha. The native π0.5 training step (`native/`) runs on sm80 and is tested
against the openpi PyTorch host (`tools/dump_reference_openpi.py` produces the
reference; `tests/native/` holds the kernel, forward, backward and step tests).
Three precision profiles are implemented: the openpi profile (bf16 backbone
with the host's fp32 parameters), an all-bf16 profile, and an fp32-master
profile trained under bf16 autocast. Nothing here is released
yet; see [docs/ROADMAP.md](docs/ROADMAP.md) for the order of work and
[CONTRIBUTING.md](CONTRIBUTING.md) for the rules every change follows.

## What it is, and is not

| FlashRT-Train is | FlashRT-Train is not |
|---|---|
| A step-execution engine: native forward + backward + gradient path + optimizer per `(model, target)` | A trainer or a training framework |
| Bound to PyTorch (first) and JAX (second) through a C ABI | A replacement for the host's data pipeline, logging or checkpointing |
| Shown equivalent to the host on every target, bitwise or against the host's own noise | "Faster" without a numerical account |
| Built for the training hardware people actually use: NVIDIA A/H-class GPUs, Hygon DCUs, then others | A single-vendor library |

## Using the engine from a host

The engine is one shared library behind a C ABI
([native/api/flashrt_train.h](native/api/flashrt_train.h)): a trainer loads a
checkpoint under a precision profile and an objective, every step takes the
host's device tensors (images, token ids, actions, noise) plus host-side masks
and times, and returns the loss and the clip statistics; parameters, gradients
and optimizer states stay in the trainer and are read or written per parameter.
[flashrt_train/native.py](flashrt_train/native.py) wraps it with ctypes for
PyTorch tensors (`data_ptr()`) or anything with a CUDA array interface:

```python
from flashrt_train.native import Trainer  # FRT_TRAIN_LIB=/path/to/libflashrt_train.so
trainer = Trainer("pi05.safetensors", profile="openpi_bf16", objective="flow_matching", text_tokens=200)
result = trainer.step(images, lang_tokens, lang_masks, actions, noise, lr=lr, time=times)
```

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
benchmarks/    same-window A/B timing
docs/          architecture, equivalence, roadmap
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
