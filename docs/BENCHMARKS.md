# Benchmarks

Every number here is a same-window, interleaved A/B: host and engine on the
same GPU within minutes of each other, in the order the logs show, medians over
the timed steps after warm-up. The data files behind the figures are in
[benchmarks/](../benchmarks/) (`benchmarks/plot.py` draws them), the commands in
[USAGE.md](USAGE.md) § 4. Nothing here is a projection; where a number was not
measured it says so.

## 1. Machine and forms

| | |
|---|---|
| GPU | NVIDIA A800-SXM4-80GB, one GPU (the other GPU of the node idle or in use by other tenants; the timed GPU was free) |
| Driver / toolkit | CUDA 12.6 runtime (PyTorch 2.7.1+cu126), nvcc 12.3 for the engine, `-DCMAKE_CUDA_ARCHITECTURES=80` |
| Engine | FlashRT-Train at the commit the receipt names; `openpi_bf16` profile, `flow_matching` objective, foreach AdamW, 200 text tokens, clip 1.0, `--activation-budget-gib auto` |
| Host, PyTorch | openpi `PI0Pytorch` (openpi 215abfb, transformers 4.53.2 with `transformers_replace`), π0.5 config, bf16 weights with openpi's fp32 parameters, TF32 on, foreach AdamW, `clip_grad_norm_(1.0)`; **checkpointing on** = `gradient_checkpointing_enable()` as `scripts/train_pytorch.py` configures it; **checkpointing off** = `gradient_checkpointing_disable()` (openpi still forces the action expert's per-layer checkpointing on in this form, see § 3) |
| Host, JAX | openpi's JAX `Pi0` (same commit), `scripts/train.py`'s `train_step` under `jax.jit`: `compute_loss(train=True)`, `clip_by_global_norm(1.0)`, optax AdamW on fp32 parameters, bf16 compute, rematerialized blocks (openpi's fixed setting) |
| Inputs | synthetic, the host's shapes: three 224×224 cameras, 200 prompt tokens (160 valid on sample 0, 17 fewer per further sample), 50×32 actions; identical generator for both hosts and the engine (`tools/dump_reference_openpi.py`, `tools/openpi_jax.py`) |
| Checkpoint | `lerobot/pi05_base` (`model.safetensors`, fp32), the same file for every arm |
| Weights of the step | forward, backward, gradient clipping, one AdamW step; the loss is the mean flow-matching loss; `lr` from the host's schedule |

What the engine computes in these runs is the host's step: the parameter
gradients match the host's bitwise where the arithmetic is the same and within
the host's own one-code noise elsewhere ([EQUIVALENCE.md](EQUIVALENCE.md));
the digests of the runs are the anchors the tests check.

## 2. The whole step

Receipt S29 (2026-11-08, engine at `62e3fdc`; two rounds, host → engine →
host-without-checkpointing, twice). Medians of 6 timed steps (engine: 6 steps
after 2 warm-up).

| batch | host, checkpointing on | host, checkpointing off | engine | engine vs host (on / off) |
|---|---|---|---|---|
| 1 | 616.5 / 573.8 | 432.1 / 432.9 | 132.5 / 132.7 | 4.3–4.6× / 3.3× |
| 4 | 864.9 / 836.6 | 654.3 / 655.3 | 344.6 / 344.1 | 2.4–2.5× / 1.9× |
| 8 | 1410.7 / 1340.9 | 1071.6 / 1070.7 | 623.7 / 624.1 | 2.15–2.26× / 1.7× |

Both rounds are given (round 1 / round 2); the README quotes round 2, the
cleaner one (another process used the node's CPUs during round 1, which moved
the host's numbers by up to 7% and the engine's by 0.1%). Peak device memory:
host 32.1 GiB at every batch size (checkpointing on or off); engine arena
52.3 GiB (a fixed arena that holds the parameters, gradients, optimizer
states and the activation budget; the budget itself adapts to the batch).

Linear fit over the batch sizes: host (checkpointing on) ≈ 464 + 110·B ms,
host (off) ≈ 340 + 91·B ms, engine ≈ 62 + 70·B ms. The engine's advantage is
larger at small batch (fixed costs: optimizer, clipping, launch overheads) and
settles to the per-sample ratio at large batch.

![step time](assets/openpi_torch_step_light.svg)

## 3. Where the time goes

Receipt S30/S31 (2026-11-08, same engine build, GPU 1 of the same node, host
and engine interleaved). Host times are CUDA-event intervals between module
boundaries on the host's single stream
(`tools/profile_host_openpi.py`: the SigLIP tower from its embeddings to its
final layer norm, joint layer *i* from the language model's `input_layernorm`
to the action expert's `mlp`, the action head, clipping and the optimizer
step timed directly; recomputed forwards are seen as repeated forward hooks in
the backward and reported as *recompute*). Engine times are its profiled
ranges (`FRT_TRAIN_SYNC_PROFILE=1`, which synchronizes the device at every
range boundary and so lengthens the step: 180 ms at batch 1 against 133
unprofiled, 698 against 624 at batch 8); the ranges are scaled by the ratio of
the unprofiled to the profiled step so that they sum to the real step. Host
segments sum to the host's step without scaling (within 0.3%).

### 3.1 Batch 8

| sub-structure | host, checkpointing on | host, checkpointing off | engine | notes |
|---|---|---|---|---|
| SigLIP forward (3 cameras) | 60.2 | 52.4 | 38.0 | |
| SigLIP backward | 97.1 | 96.4 | 84.8 | host: gradient only; its recompute is in the recompute row |
| joint transformer forward (18 layers) | 209.4 | 210.0 | 148.8 | |
| joint transformer backward | 369.3 | 369.8 | 288.7 | gradient only |
| recompute | 471.4 | 211.0 | 0 | host on: outer checkpoint of the whole joint block + per-layer checkpoints + SigLIP; host off: openpi forces the expert's per-layer checkpoint, so every joint layer is still recomputed once; engine: the activation budget keeps every layer at this batch |
| gradient clipping | 31.1 | 31.3 | 3.7 | host: `clip_grad_norm_` over 812 tensors in foreach |
| AdamW | 95.2 | 95.2 | 27.9 | host: foreach AdamW over bf16 and fp32 parameters |
| other (embeddings, head, loss, masks) | 6.2 | 6.0 | 32.3 | |
| **step** | **1340.9** | **1070.7** | **624.1** | |

![sub-structures](assets/openpi_torch_parts_light.svg)

### 3.2 Batch 1 and 4

Host, checkpointing on (round 2 of S30):

| batch | fwd SigLIP | fwd joint | fwd other | bwd SigLIP grad | bwd SigLIP recompute | bwd joint grad | bwd joint recompute | bwd other | clip | AdamW | step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 58.0 | 62.8 | 8.4 | 80.3 | 51.3 | 82.6 | 104.0 | 5.1 | 35.4 | 95.2 | 586.1 |
| 4 | 61.2 | 111.6 | 5.3 | 71.8 | 34.8 | 198.1 | 220.6 | 0.8 | 35.6 | 95.1 | 834.2 |
| 8 | 60.2 | 209.4 | 5.3 | 97.1 | 52.0 | 369.3 | 419.4 | 0.9 | 31.1 | 95.2 | 1341.6 |

Engine (profiled ranges, unscaled, S30 round 2; the unprofiled step in the last column):

| batch | fwd SigLIP | fwd joint | fwd other | bwd SigLIP | bwd joint grad | bwd other | clip | AdamW | profiled sum | unprofiled step |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12.3 | 33.7 | 5.4 | 26.6 | 64.2 | 1.3 | 4.1 | 30.9 | 178.5 | 132.7 |
| 4 | 24.0 | 91.2 | 17.0 | 55.1 | 176.4 | 1.5 | 4.1 | 31.0 | 400.3 | 344.1 |
| 8 | 42.3 | 165.7 | 34.5 | 94.4 | 321.5 | 1.5 | 4.1 | 31.1 | 695.1 | 624.1 |

Three things the breakdown says. The host's SigLIP forward is flat in the
batch (58 → 61 → 60 ms from batch 1 to 8): it is launch-bound, three cameras ×
27 layers of small kernels; the engine's grows with the work (12 → 24 → 42).
The host's optimizer and clipping cost 126–131 ms at every batch size against
the engine's 35, a fixed cost that is most of the difference at batch 1. And
openpi's PyTorch training form recomputes the joint transformer twice (the
outer checkpoint around the whole block plus the per-layer checkpoints):
471 ms of a 1341 ms step at batch 8.

### 3.3 Host without checkpointing

S31 (the tower bounded by its embeddings and final layer norm, so that its
backward is seen in both forms):

| batch | fwd SigLIP | fwd joint | fwd other | bwd SigLIP grad | bwd joint grad | bwd joint recompute (forced) | bwd other | clip | AdamW | step |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40.0 | 61.2 | 7.2 | 65.8 | 82.9 | 52.4 | 7.1 | 35.7 | 95.2 | 447.8 |
| 4 | 41.3 | 111.6 | 4.0 | 62.2 | 198.1 | 110.4 | 1.6 | 31.2 | 95.2 | 655.7 |
| 8 | 52.5 | 209.6 | 4.0 | 96.4 | 369.6 | 210.9 | 2.0 | 31.2 | 95.2 | 1071.5 |

`gradient_checkpointing_disable()` removes the outer checkpoint around the
joint block and the SigLIP checkpoints; openpi's `PaliGemmaWithExpertModel`
then prints "Forcing gradient checkpointing to be enabled for Gemma expert
model" and keeps the per-layer checkpoint, so each joint layer is still
recomputed once (the 52 / 110 / 211 ms column). Without that forced
recompute the host's step would be about 400 / 545 / 860 ms, which is the
nearest a PyTorch eager step of this model gets to the engine's form.

## 4. The JAX host

Receipt S31b (2026-11-08, same engine build and GPU; JAX → engine → JAX →
engine, then JAX without augmentation). The JAX host is openpi's own
implementation in its training form (`scripts/train.py`'s `train_step` under
`jax.jit` with the train state donated; `compute_loss(train=True)`;
`clip_by_global_norm(1.0)`; optax AdamW on the fp32 parameters; bf16 compute;
openpi's rematerialized blocks, which have no off switch). Medians of 6 steps
after 2 warm-up steps (the first of which compiles: 72 / 86 / 95 s at batch
1 / 4 / 8). `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`.

| batch | JAX host, training form | JAX host, no augmentation | engine | engine vs JAX |
|---|---|---|---|---|
| 1 | 292.2 / 292.3 | 291.5 | 132.9 / 132.7 | 2.2× |
| 4 | 683.0 / 668.1 | 677.2 | 344.4 / 345.4 | 1.9–2.0× |
| 8 | 1160.2 / 1158.0 | 1157.4 | 623.9 / 623.9 | 1.86× |

Peak device memory of the JAX host 53.7–54.1 GiB (fp32 parameters, moments
and gradients are 43.5 GB of it). The augmentation costs nothing measurable
(it is fused into the compiled step). The JAX host is faster than the PyTorch
host at every batch size (its step ≈ 160 + 108·B ms against the PyTorch
host's 464 + 110·B with checkpointing and 340 + 91·B without): no eager
dispatch, and its optimizer and clipping are compiled into the step. The
engine's per-sample cost (70 ms) is what remains below it.

### 4.1 The engine against the JAX host's gradients

`tools/dump_reference_openpi_jax.py` writes the JAX host's step in the
PyTorch dump's layout (the PyTorch dump's inputs, so all three see one batch;
f32 matmuls at `highest` precision, the reference arithmetic, under which the
JAX step is bit-reproducible between processes; gradients and updated
parameters in the PyTorch host's dtypes). The engine in the openpi profile
against it (S34–S36, 2026-11-08):

| test | reading |
|---|---|
| m1, forward | masks and positions exact; the action projection's bf16 codes equal the host's RNE codes except 1 of 51200 (an accumulation tie); every boundary within 2σ of its one-code drift; loss 1.95162 vs 1.95185 (rel 1.2e-4 with fp32 attention scores, 1.1e-4 with bf16) |
| m2, gradients | 805 parameters (the 6 the loss does not reach left out, as the PyTorch host leaves them); yardstick = max(engine one-code, host doubled batch): 0 beyond 2σ; well-conditioned median 0.63, p90 1.01; the host's doubled-batch run is itself beyond 1σ of the engine's yardsticks on 725 of 805 (the JAX host's accumulation-order noise is large); 27 `k_proj.bias` noise-dominated, to which the softmax is invariant |
| m3, step | step-1 update median 0.49σ, p99 0.98, 0 of 805 beyond 2σ (host pair: 795 of 805 beyond 1σ of the engine's one-code yardstick); total gradient norm within (engine 6.2805 fp64 vs host 6.2711; the host's doubled batch 6.1637); step-2 loss rel 2.4e-3 against the host pair's 6.1e-3, within; the optimizer-state dtype checks fail by construction (below) |

Two things these readings are not. They are not the full sigma-level
assessment of [EQUIVALENCE.md](EQUIVALENCE.md): that needs the host's own
one-code draws, which the JAX dump does not produce yet (the per-layer
boundaries are inside openpi's scanned blocks); the doubled-batch run is the
host control here, and on this host it is a wide one (its step-1 loss moves
by 7.6e-4 and its gradient norm by 1.7% between the single and the doubled
batch, against 1e-4-level moves for the PyTorch host). And the optimizer is not the same form: the JAX host updates
fp32 masters for every parameter and the engine's openpi profile updates the
bf16 parameters directly (`foreach`, as the PyTorch host does), so after one
step 99.0% of the parameters are identical against 99.998% for the PyTorch
host; the engine's fp32-master implementation currently requires every
parameter in bf16, and extending it to the openpi profile's 122 fp32
parameters, with optax's clipping formula, is what a JAX-form step needs.
The two attention-score roundings read the same against this host within the
noise of one batch.

## 5. Method notes

- Interleaving order and timestamps are in the logs named by each receipt
  (`s29.log`, `s30.log`, `s31.log`; the host JSON lines beside them). A run
  during which another tenant's load reached the GPU is discarded, not
  averaged.
- Host and engine take the same synthetic inputs; the host's data
  augmentation (random crop, rotation, color jitter on the non-wrist cameras)
  is part of its step in both hosts, as in their trainers; the engine takes
  the augmented images as inputs, so its step contains no augmentation. The
  augmentation is a few milliseconds at these sizes (host "other" rows).
- The engine's `bench_step` reports the median of per-step wall times with a
  device synchronization per step; `bench_host_openpi.py` does the same for
  the host. `profile_host_openpi.py` adds CUDA events only (no
  synchronization inside the step) and its step medians agree with
  `bench_host_openpi.py` within 2%.
- Two-GPU data-parallel timings of the public form are not in this document
  yet; the production host's two-GPU receipts are private.
