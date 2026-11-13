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
| Host, LeRobot | LeRobot `PI05Policy` (lerobot 3f797de, transformers 5.16.1, peft 0.21.2, torch 2.7.1+cu126, Python 3.12), one `lerobot_train.py` step without accumulation: `policy.forward` (the mean flow-matching loss), backward, `clip_grad_norm_(1.0)`, the policy's AdamW preset (wd 0.01); its forms in § 5 |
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

| test | reading, engine in the PyTorch host's form (`openpi_bf16`, `foreach`) | reading, engine in the JAX host's form (`openpi_jax`, `fused_fp32_master`, fp32 scores) |
|---|---|---|
| m1, forward | masks and positions exact; the action projection's bf16 codes equal the host's RNE codes except 1 of 51200 (an accumulation tie); every boundary within 2σ of its one-code drift; loss 1.95162 vs 1.95185 (rel 1.2e-4) | the same exact checks; loss 1.95200 vs 1.95185 (rel 7.9e-5) |
| m2, gradients | 805 parameters (the 6 the loss does not reach left out, as the PyTorch host leaves them); yardstick = max(engine one-code, host doubled batch): 0 beyond 2σ; well-conditioned median 0.63, p90 1.01 | 0 beyond 2σ; well-conditioned median 0.62, p90 0.98 (the adaptive-norm dense layers' gradients 3e-3 to 1e-2 from the host's, within its own doubled-batch moves) |
| m3, step | step-1 update median 0.49σ, 0 of 805 beyond 2σ; total gradient norm and step-2 loss within; the optimizer-state dtype checks fail by construction (bf16 moments against the host's fp32) and 99.0% of the parameters are identical after the step | **all checks pass**: states fp32 as the host's and aligned with their gradients, step-1 update median 0.48σ (p99 1.00, max 1.06), 0 beyond 2σ, total norm within, step-2 loss rel 9.9e-4 (host pair 6.1e-3), 99.02% of the parameters identical after the step; the fp32 masters 84.4% identical to the host's and 7.0% beyond one fp32 ulp (two bf16 gradients that differ in their last code move the fp32 update by many ulps; the bf16 parameters they round to are what the next step sees) |

In both columns the host's doubled-batch run is itself beyond 1σ of the
engine's one-code yardstick on 713–725 of 805 gradients and on 793–797 of
805 updates: the JAX host's accumulation-order noise is wide, and the engine
sits inside it.

What these readings are not: the full sigma-level assessment of
[EQUIVALENCE.md](EQUIVALENCE.md), which needs the host's own one-code draws;
the JAX dump does not produce them yet (the per-layer boundaries are inside
openpi's scanned blocks), and the doubled-batch run is the host control here.
On this host it is a wide one: its step-1 loss moves by 7.6e-4 and its
gradient norm by 1.7% between the single and the doubled batch, against
1e-4-level moves for the PyTorch host. Two arithmetic differences remain
inside the JAX form and are documented rather than matched: optax's AdamW
and clipping formulas differ from the fused fp32-master kernel's in the order
of fp32 roundings (bias correction and weight decay placement; the clip
coefficient `max_norm / norm` without the 1e-6), both far below bf16
resolution; and XLA's fusion choices, which move the JAX host's own loss at
the 1e-5 level between two expressions of the same forward.

### 4.2 The engine in the JAX host's form

The JAX host's form is the `openpi_jax` profile (the adaptive-norm dense
layers in bf16), fp32 masters and moments for every parameter
(`fused_fp32_master`) and fp32 attention scores. Same window, interleaved,
two rounds (S41, 2026-11-08), medians of 6 steps; the optimizer column is the
`adamw` range of the engine's own timing:

| batch | A `openpi_bf16` + `foreach` (the PyTorch host's form) | B `openpi_bf16` + `fused_fp32_master` | C `openpi_jax` + `fused_fp32_master` + fp32 scores (the JAX host's form) | optimizer A / B / C |
|---|---|---|---|---|
| 1 | 132.8 / 132.4 | 161.3 / 161.8 | 168.5 / 168.6 → 162.6 | 29.6 / 58.2 / 65.0 → 58.9 |
| 4 | 344.5 / 345.1 | 372.8 / 373.5 | 380.2 / 379.4 → 373.2 | 29.7 / 58.2 / 65.0 → 58.8 |
| 8 | 623.4 / 624.0 | 651.5 / 652.1 | 657.7 / 657.6 → 649.1 | 29.7 / 58.2 / 65.0 → 58.8 |

The whole cost of the fp32-master form is the optimizer's memory traffic:
fp32 masters and two fp32 moments instead of bf16 moments, +29 ms per step at
any batch size (the forward and backward are unchanged to 0.3 ms). The
`openpi_jax` profile adds the refresh of the 74 bf16 copies of the
adaptive-norm dense weights after the step and the fp32 attention scores. In
the first build the refresh cost 7 ms (its cast kernel ran one block per
parameter); with 32 blocks per range (the arrow values, S43, same cast bit
for bit: the profile's anchor unchanged) the JAX form costs the same as the
fp32-master form within 1 ms. The arena shrinks as the optimizer states grow
(52.3 → 28.5 → 25.0 GiB); at batch 8 it still keeps every layer's
activations.

Against the JAX host in its own form, then: **292 / 668–683 / 1158 ms vs
162.6 / 373.2 / 649.1 ms, 1.80× / 1.79–1.83× / 1.78× at batch 1 / 4 / 8**;
the 2.2× / 1.9× / 1.86× of [section 4](#4-the-jax-host) are the engine in
the PyTorch host's form against the JAX host.

## 5. The LeRobot host

[LeRobot](https://github.com/huggingface/lerobot)'s π0.5 (`lerobot.policies.pi05`)
is the third host, for timing: its trainer offers several forms of the same
step and every one of them is measured against the engine in the openpi form
(`openpi_bf16`, foreach AdamW, automatic activation budget). Receipt S46,
2026-11-08, `benchmarks/a800/lerobot.json`; the host tool is
[tools/bench_host_lerobot.py](../tools/bench_host_lerobot.py) (USAGE § 2.3).
Order: engine, bf16, bf16 + checkpointing, the three again, then each other
form once, the engine again at the end (132.7 / 344.3 / 623.2 ms, the same
as at the start). Inputs: three 224×224 cameras, a 32-dim state, a 50×32
action chunk and a task string through the policy's own preprocessor
(tokenization, identity normalization statistics), synthetic, one generator.
The checkpoint is `lerobot/pi05_base`: 812 of 812 tensors placed (the SigLIP
tower's key prefix remapped for transformers 5; the tied embedding read
through `lm_head`), so every timing runs on the trained weights.

### 5.1 Full-parameter forms

| LeRobot form | batch 1 | batch 4 | batch 8 | peak memory, host (GiB) |
|---|---|---|---|---|
| `dtype=bfloat16` | 345.4 / 346.5 → **2.6×** | 615.0 / 613.5 → **1.78×** | 994.3 / 996.7 → **1.60×** | 37.0 / 45.1 / 67.2 |
| `dtype=bfloat16`, `gradient_checkpointing` | 573.7 / 540.6 → 4.1–4.3× | 891.8 / 888.3 → 2.58× | 1507.1 / 1503.8 → 2.41× | 36.9 / 36.9 / 37.0 |
| `dtype=float32` (the config default; TF32 matmuls) | 448.8 → 3.38× | 902.9 → 2.62× | out of memory | 64.0 / 70.6 / — |
| `dtype=float32`, `use_amp` (bf16 autocast) | 420.2 → 3.17× | 704.4 → 2.04× | out of memory | 64.0 / 66.7 / — |
| `dtype=bfloat16`, `compile_model` (max-autotune) | 271.7 → 2.05× | 525.2 → 1.52× | 866.4 → 1.39× | 36.9 / 40.4 / 57.6 |
| **engine**, `openpi_bf16` + `foreach` | **132.8 / 132.4** | **345.1 / 346.1** | **623.8 / 625.0** | |

Two readings per cell where the form was run twice (round 1 / round 2); the
multiple is the host's mean over the engine's. The fp32 forms hold 4.14 B
fp32 parameters, gradients and two moments, 64 GB before any activation, and
batch 8 does not fit the 80 GB device. `torch.compile` compiled 6–7 minutes
per batch size (not timed); a number of its autotune candidates failed at run
time and inductor fell back, which is the form as shipped on this machine.

### 5.2 Partial-parameter forms

| LeRobot form | trainable parameters | batch 1 | batch 4 | batch 8 | peak memory, host (GiB) |
|---|---|---|---|---|---|
| `dtype=bfloat16`, PEFT LoRA (the policy's default targets: the expert's q/v projections and the action and time projections) | 0.68 M of 4144.1 M | 137.6 | 303.5 | 551.8 | 11.8 / 21.4 / 34.0 |
| `dtype=bfloat16`, `train_expert_only` | 693.4 M | 153.3 | 322.4 | 572.3 | 13.9 / 23.5 / 36.1 |
| `dtype=bfloat16`, `freeze_vision_encoder` | 3731.0 M | 248.0 | 473.2 | 778.5 | 30.8 / 36.5 / 53.0 |
| engine, every parameter trained | 4143.4 M | 132.8 | 345.1 | 623.8 | |

The engine's full step, which computes and applies the gradient of every
parameter, is level with LeRobot's LoRA step at batch 1 and 12% behind it at
batch 4 and 8: the host's LoRA backward still carries every activation
gradient through the whole network (the frozen weights' input gradients),
which is why it is not far below its full step. The engine's own partial
forms are § 5.3.

### 5.3 The engine in the partial-parameter forms

The engine takes LeRobot's three forms (USAGE § 2.4): `frozen=vision_tower`
(`freeze_vision_encoder`), `frozen=paligemma.` (`train_expert_only`) and a
PEFT adapter (`--peft`, PEFT's defaults as LeRobot's trainer applied them in
§ 5.2: r 8, alpha 8, scaling 1, dropout 0, 40 adapted linears, 0.68 M
trainable). A frozen parameter gets no gradient and no optimizer state; the
backward leaves out what only frozen parameters would need. What that is
worth per form, on the same batch and in one process (`test_partial_forms`,
receipt S47a, build of this commit), backward alone:

| form | trainable parameters | backward, batch 1 | backward, batch 8 | arena peak, batch 8 |
|---|---|---|---|---|
| full step | 805 (4.14 B) | 66.1 ms | 393.3 ms | 19.2 GiB |
| frozen vision tower | 368 (3.73 B) | 50.6 ms | 312.8 ms | 15.0 GiB |
| frozen PaliGemma (expert only) | 208 (0.43 B in the graph) | **8.1 ms** | **14.5 ms** | 5.2 GiB |
| LoRA r 8 | 80 (0.68 M) | 10.5 ms (bench, batch 4) | 14.1 ms (bench) | |

The forward is the same work in every form (the frozen parameters still
compute), so the step of a frozen-PaliGemma or LoRA form is the forward plus
a few milliseconds. The loss is bit-identical across the forms. The trainable
parameters' gradients against the full step on the same batch: the frozen
tower's 368 are **bit for bit** the full step's; the frozen PaliGemma's 208
differ at the one-code level (median element unchanged, max |Δ| / max |g|
8e-3 ≈ one bf16 code), because the one GEMM that then runs over fewer rows,
the attention backward over the action tokens' 51 query rows instead of all
1019, accumulates in another order, and the one-code difference at the top
layer walks down 18 bf16 layers as any one-code perturbation does. Whether
that is inside the host's own noise is the gates' question.

Against the openpi PyTorch host in the same forms (dumps `--freeze vision_tower`,
`--freeze paligemma.`, `--lora`, each with its doubled-batch pair; receipt
S47b; σ = max of the engine's one-code perturbation, its GEMM-algorithm swap
and the host pair):

| form | m1 | m2: engine vs host / σ over the trainable gradients | m3: step-1 update / σ; parameters after the step |
|---|---|---|---|
| frozen vision tower | OK | 368 parameters: median 0.30, p90 0.45, max 2.16; 2 beyond 2σ (adaptive-norm dense biases), 0 beyond 2σ + 1e-2 | median 0.60, max 1.70, 0 beyond 2σ; 99.23% identical, the clip norm over the trainable gradients within |
| frozen PaliGemma | OK | 208: median 0.28, p90 0.43, max 2.21; 2 beyond 2σ, 0 beyond 2σ + 1e-2 | median 0.65, max 1.73, 0 beyond 2σ; 99.37% identical |
| LoRA r 8 | OK | 80 factors: median 0.13, p90 0.38, max 2.21; 1 beyond 2σ, 0 beyond 2σ + 1e-2 (the A factors' gradients are exactly zero on both sides: B starts at zero) | median 0.00 (A moves by weight decay alone, identically), max 1.71, 0 beyond 2σ; 356,608 elements changed by both, 99.99% identical overall; the factors' Adam moments cos > 0.99997 |

The C ABI reproduces the engine's step bit for bit under each form (9 of 9
checks). The restricted attention backward thus reads as the same class of
difference as a GEMM algorithm swap, and the expert's gradients under a
frozen PaliGemma sit where they sit under the full step.

Same window against LeRobot's forms (receipt S47c; order: engine full, then
per round engine LoRA → LeRobot LoRA → engine frozen PaliGemma → LeRobot
`train_expert_only` → engine frozen tower → LeRobot `freeze_vision_encoder`,
two rounds, engine full again at the end: 132.7 / 344.3 / 623.3 ms, the same
as at the start). Medians, ms, two rounds where two numbers:

| form | batch 1 | batch 4 | batch 8 | engine step split (round 1, batch 1 / 8) |
|---|---|---|---|---|
| LeRobot PEFT LoRA r 8 → engine, the same adapter | 136.6 / 143.6 → **41.4 / 42.9, 3.3×** | 301.8 / 302.5 → **113.4 / 113.5, 2.7×** | 550.7 / 552.3 → **210.6 / 210.7, 2.6×** | fwd 33.6 / 196.5, bwd 7.8 / 14.1, clip + AdamW 0.0 / 0.1 |
| LeRobot `train_expert_only` → engine, `frozen=paligemma.` | 143.6 / 142.1 → 46.7 / 55.8, 2.5–3.1× | 320.7 / 320.4 → 118.2 / 118.7, 2.7× | 570.7 / 571.2 → 216.9 / 215.5, 2.6× | fwd 32.7 / 196.3, bwd 8.2 / 14.8, clip 0.7, AdamW 5.0 |
| LeRobot `freeze_vision_encoder` → engine, `frozen=vision_tower` | 250.1 / 256.9 → 113.1 / 112.8, 2.2× | 474.4 / 474.1 → 298.6 / 298.1, 1.6× | 778.6 / 778.5 → 539.2 / 538.9, 1.45× | fwd 32.8 / 196.7, bwd 50.6 / 312.5, clip 3.6, AdamW 26.1 |

The engine's expert-only step at batch 1 read 46.7 ms in round 1 and 55.8 ms
in round 2 (the forward 32.7 vs 40.1 ms; the backward and optimizer the same):
the slow reading is one of the two, not averaged away; the shared machine was
otherwise idle. The host's LoRA and expert-only steps are within 7 ms of each
other at every batch (both carry the full backward of the activation
gradients through the network); the engine's are within 6 ms of each other
too, and both are the forward plus 8–15 ms. The frozen tower saves the
engine 16 / 46 / 81 ms of backward at batch 1 / 4 / 8 and 3.6 ms of optimizer.

### 5.4 Reading the comparison

- LeRobot's bf16 form keeps the SigLIP tower, the multi-modal projector and
  the language model's RMSNorm weights in fp32 (533.6 M parameters;
  `params_to_keep_float32` in its model) and runs the images through the
  tower in fp32; openpi's PyTorch host and the engine's `openpi_bf16` profile
  keep the tower in bf16. The LeRobot rows therefore
  compare the same model, step, optimizer and clipping at a different
  precision point in the vision tower. A LeRobot precision profile (the tower
  in fp32) is precision work, deferred to the next version with the other
  mixed-precision profiles; the engine's gradients have been gated against the
  two openpi hosts (§ 4.1, EQUIVALENCE.md) and not yet against LeRobot's.
- LeRobot's `dtype=bfloat16` step is faster than openpi's PyTorch step without
  checkpointing (346 vs 433 ms at batch 1). One difference is known: openpi
  forces the expert's per-layer checkpoint in that form (the recompute row of
  § 3.3) and LeRobot checkpoints nothing unless asked; both run eager
  attention. The rest of the gap was not profiled.
- The environment: a Python 3.12 virtualenv with LeRobot's `src/` on
  `PYTHONPATH` (its π0.5 needs transformers ≥ 5.4) and the PaliGemma tokenizer
  in the local Hugging Face cache (`HF_HUB_OFFLINE=1`); the machine was
  otherwise as in § 1.

## 6. The data path

Every step above takes synthetic inputs. A real run feeds the step from a
LeRobot dataset, and there every sample decodes one video frame per camera on
the CPU in a DataLoader worker: LeRobot stores cameras as AV1 video with a
keyframe every two frames, and openpi's PyTorch trainer and LeRobot's both
sample frames at random across episodes. This section measures that feed on
the machine of § 1 (128 cores, two tenants' loads on the box at the time, load
average 8–16) with synthetic LeRobot v3 datasets written by
`tools/make_lerobot_synthetic.py` through LeRobot's own writer (no one's
recordings), and the cache that `flashrt_train.data` puts under it. Commands in
[USAGE.md](USAGE.md) § 5; the logs are `s48.log`, `s49.log`, `s49b.log`, the
JSON beside them is summarized in `benchmarks/a800/data_path.json`.

The engine's step at batch 8 is 624 ms, so one GPU consumes **12.8 samples/s**;
that is the rate the loader has to hold per device.

### 6.1 LeRobotDataset as the hosts use it

`LeRobotDataset` with the hosts' `delta_timestamps` (50-step action window),
three cameras, batch 8, LeRobot's default decoder as installed on this machine
(torchcodec present but unloadable, so its `pyav` fallback with libaom for
AV1), no image transforms unless stated. Samples per second through a
DataLoader, by worker count:

| dataset | single process, one frame | 0 workers | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| AV1, 224×224, GOP 2 (LeRobot's default encoding) | 75 ms | 19.9 | 70.2 | 122.3 | **143.8** | 71.4 |
| the same, with LeRobot's CPU image transforms | 41 ms + 12 ms transforms | 17.0 | — | 104.8 | — | 79.6 |
| H.264, 224×224, GOP 2, crf 23 | 73 ms | 14.7 | 95.1 | — | **250.7** | — |
| AV1, 480×640, GOP 2 | 121 ms | 12.0 | **63.9** | — | 46.7 | — |

Reading:

- The cost is the software decode, not the seek: with a keyframe every two
  frames a random access decodes at most two frames, and a 224×224 AV1 frame
  still costs 55–75 ms in one process (the same decoder runs ~500 frames/s
  sequentially, § 6.2). The single-process figures drift with the other
  tenants' load (75 and 41 ms for the same file on two runs); the sweeps are
  the reading.
- At 224×224 on 128 cores the feed is not the bottleneck: 16 workers hold
  11 A800s at batch 8 on AV1 and 19 on H.264. Past 16 workers the rate falls
  (32 workers: 71 samples/s, worst batch 2.5 s): libaom decodes with its own
  threads and the processes oversubscribe the box.
- At 480×640, the resolution of the common camera recordings, the feed holds
  five GPUs with 4 workers and *fewer* with 16 (worst batch 2.7 s), and the
  per-sample CPU cost scales with the pixels while the step's does not (the
  model resizes to 224×224). This is where the data path gates the step on
  smaller machines, on a node with 8 GPUs and 32–64 cores, or with CPU
  augmentation on (−15% here).

### 6.2 The frame cache

`build_frame_cache` decodes every video once, sequentially, into one flat
uint8 `[total_frames, H, W, 3]` file per camera (150 KB per 224×224 frame),
optionally resizing on the way; `CachedLeRobotDataset` serves the items
`LeRobotDataset` serves, frames read with `pread` from the cache. The cache
lives on the local disk.

| | AV1 224×224 (30 episodes, 6000 frames × 3 cameras) | AV1 480×640 → 224×224 in the cache (15 episodes, 3000 × 3) |
|---|---|---|
| build, 16 workers | 18 000 frames in 3.0 s; 581 frames/s per worker | 9 000 frames in 9.0 s; 82 frames/s per worker (decode at 480×640 plus the resize) |
| size | 2.5 GiB | 1.3 GiB |
| bit check against `LeRobotDataset` | 128 random items, 3 cameras, horizon 50: every value bit-identical (`FRAME_CACHE_CHECK PASS`) | — |

A million frames per camera build in about 30 minutes on 16 cores at this rate
and take 150 GB per camera; the sequential decode is 7–8× cheaper per frame
than the random access the loader pays, and it is paid once.

Samples per second, batch 8, the same items from `LeRobotDataset` and from the
cache:

| workers | AV1 224×224: LeRobotDataset | cached | AV1 480×640: LeRobotDataset | cached (224 cache) |
|---|---|---|---|---|
| 0 | 15.6 | 618.6 (39.6×) | 9.4 | 454.1 (48×) |
| 4 | 72.0 | **1432.5** (19.9×) | 45.2 | **1182.9** (26×) |
| 8 | 136.1 | 986.8 (7.2×) | 87.4 | 979.4 (11×) |

From the cache the loader holds 100 GPUs with four workers; what remains is
the DataLoader's own collation and inter-process copies (more workers than
four cost rate here, not add it). The 480×640 source costs the same as the
224×224 one once the resize is in the cache.

Where the cache lives matters more than how it is read: random 150 KB reads
of the cache file ran at 32 440 frames/s from the node's local disk and at
256 frames/s from the network share the datasets are on (page cache warm,
both); the files are written and read with positional I/O because the first
build, memory-mapped onto that share, sat in FUSE writeback for over an hour
and wrote nothing.

### 6.3 The step fed by the cache

`tools/bench_data_path.py` runs the engine step at batch 8 on synthetic
inputs, then the same step fed by `CachedLeRobotDataset` through a DataLoader
(8 workers), `DevicePrefetcher` (the next batch uploaded on a side stream) and
`GpuImageAugment` (random crop, ±5° rotation, color jitter on the device,
output bf16 in [−1, 1]), in one process, one after the other:

| | step, median of 20 | max |
|---|---|---|
| engine alone, synthetic inputs | 626.2 ms | — |
| engine fed by the cached data path, GPU augmentation on | 632.2 ms | 633.9 ms |

The data path costs **+6.0 ms per step (1%)**, 12.7 samples/s end to end
against the 12.8 of the step alone, with no step waiting on data (the max is
1.7 ms above the median). The six milliseconds are the augmentation and the
host-side bookkeeping of the batch on the compute stream; the upload and the
reads are hidden.

### 6.4 Where the feed decides the training rate

The speedup a faster step buys is paid out only while the feed keeps up, so
the question is at which core budget per device the hosts' feed falls behind
and the cache does not. `tools/bench_data_path.py --host-feed` runs the same
engine step three ways in one process, under `taskset` to a core budget:
alone on a fixed batch; fed the hosts' way (`LeRobotDataset` decoding video in
its workers, LeRobot's CPU image transforms, the resize to 224×224 on the
device as the host model does it); fed from the frame cache with the
augmentation on the GPU. Batch 8, median of 20 steps, the other tenants' load
on the box as in § 6.1 (`s50b.log`):

| source | cores per device (workers) | step alone | fed by LeRobotDataset + CPU transforms | fed by the cache |
|---|---|---|---|---|
| AV1 224×224 | 8 (6) | 625.9 ms | 629.8 ms (+3.9), max 641 | 631.4 ms (+5.5), max 638 |
| AV1 224×224 | 16 (14) | 627.2 ms | 631.8 ms (+4.7), max 646 | 633.7 ms (+6.5), max 636 |
| AV1 480×640 | 8 (6) | 628.5 ms | 640.4 ms (+11.8), max 838 | 634.0 ms (+5.5), max 636 |
| AV1 480×640 | 16 (14) | 628.2 ms | 658.8 ms (+30.5), max 823 | 633.4 ms (+5.2), max 643 |
| AV1 480×640 | 128 (16) | 627.4 ms | 696.3 ms (+68.9), max 895 | 632.8 ms (+5.4), max 650 |

Reading:

- At 224×224 with the full step (624 ms, 12.8 samples/s per device) the
  hosts' feed keeps up on eight cores; the cache buys nothing here, and its
  GPU augmentation is a few milliseconds the CPU transforms are not. The data
  path is not where this step's time goes.
- At 480×640 the hosts' feed costs the step 2–11% and the worst steps run
  200–270 ms long (a batch arriving late); more workers made it worse, not
  better (libaom's own threads and the workers oversubscribe the cores and
  contend with the process that launches the step). The cache holds the step
  at +5 ms whatever the budget.
- The feed decides the rate when the step needs more samples per second
  than the budget's decode delivers: faster forms (the LoRA and
  frozen-PaliGemma steps of § 5.3 need 37–38 samples/s per device at batch 8),
  smaller core budgets, larger frames.

The LoRA form (the adapter of § 5.3, 212 ms per step at batch 8, 37.7
samples/s per device) at small core budgets, 30 steps each (`s50c.log`). The
headline is the end-to-end rate, not the median step: a late batch stalls one
step by a second and leaves the median almost untouched.

| source | cores per device (workers) | step alone | fed by LeRobotDataset + CPU transforms | fed by the cache | end to end, host feed → cache |
|---|---|---|---|---|---|
| AV1 480×640 | 4 (3) | 212.4 ms | 227.8 ms median, max 1118 | 216.3 ms, max 225 | 16.9 → 36.9 samples/s (**2.2×**) |
| AV1 480×640 | 8 (6) | 212.4 ms | 229.5 ms, max 360 | 215.7 ms, max 222 | 33.5 → 37.0 samples/s (1.10×) |
| AV1 480×640 | 16 (14) | 212.4 ms | 302.0 ms, max 415 | 215.9 ms, max 227 | 25.9 → 37.0 samples/s (1.43×) |
| AV1 224×224 | 4 (3) | 212.4 ms | 214.6 ms, max 259 | 215.7 ms, max 225 | 36.5 → 37.0 samples/s (1.01×) |
| AV1 224×224 | 8 (6) | 212.3 ms | 214.4 ms, max 253 | 216.3 ms, max 223 | 36.4 → 37.0 samples/s (1.02×) |
| full step, AV1 480×640 | 4 (3) | 626.7 ms | 640.7 ms, max 696 | 633.2 ms, max 643 | 12.4 → 12.6 samples/s (1.02×) |

Reading:

- With 480×640 recordings and a fast form, the hosts' feed is the training
  rate: on four cores per device it delivers 17 samples/s against the step's
  38, and the cache restores the step's own rate, 2.2× end to end. On eight
  cores the feed almost keeps up (1.10×); on sixteen it falls behind again
  (1.43×) because fourteen workers' libaom threads oversubscribe the budget,
  so the host's remedy, more workers, is not one here. An eight-GPU node with
  32–64 cores is the four-to-eight-cores-per-device row.
- At 224×224 the hosts' feed holds even the LoRA step on four cores; the
  cache's value there is only the CPU it frees (the decode is 95% of the
  worker's time) and the stall-free maximum.
- The cache's own cost is 3–6 ms per step everywhere: the GPU augmentation
  and the batch's bookkeeping on the compute stream; the reads and the upload
  are hidden behind the step.

## 7. H100

Receipt H1 (2026-11-12, engine at `ebf99b9`, built for `cuda_sm90` with its
wgmma kernels: `-DFRT_TRAIN_CUTLASS_DIR`, CUTLASS v4.4.2). One H100 80GB HBM3
(SXM, 700 W cap); no other process on the timed GPU before or after the
window. Three rounds with the arms interleaved
in alternating order (`benchmarks/ab_openpi_torch.py`), 6 timed steps after
2 warm-up per arm and round; the table gives, per arm and batch, the median
over the timed steps of all three rounds. The forms and inputs are those of § 1; the engine uses driver
590.48.01, nvcc 12.8 and the system cuBLASLt 12.8, the host torch
2.7.1+cu126. Data: [benchmarks/h100/openpi_torch.json](../benchmarks/h100/openpi_torch.json).

On this device the engine is judged at the sigma tier: the host's GEMMs are
torch's cuBLAS 12.6 against the engine's cuBLASLt 12.8, and the host's SigLIP
attention runs SDPA kernels. The engine's gradients are within the host's own
one-code noise, with no recurring lead, on three batches with checkpointing
and two without, two host draws each ([EQUIVALENCE.md](EQUIVALENCE.md)).

### 7.1 The whole step

| batch | host, checkpointing on | host, checkpointing off | engine | engine vs host (on / off) | engine per sample |
|---|---|---|---|---|---|
| 1 | 492.7 | 364.2 | 62.8 | 7.85× / 5.80× | 62.8 |
| 2 | 490.6 | 363.6 | 86.8 | 5.65× / 4.19× | 43.4 |
| 4 | 496.4 | 375.8 | 137.1 | 3.62× / 2.74× | 34.3 |
| 8 | 684.2 | 525.2 | 244.3 | 2.80× / 2.15× | 30.5 |
| 16 | 1130.8 | 888.4 | 464.0 | 2.44× / 1.91× | 29.0 |
| 32 | 2094.2 | 1646.3 | 921.7 | 2.27× / 1.79× | 28.8 |
| 48 | 3075.4 | out of memory | 1480.8 | 2.08× / – | 30.8 |
| 64 | 4088.4 | – | 1983.8 | 2.06× / – | 31.0 |
| 96 | 6021.6 | – | 3031.9 | 1.99× / – | 31.6 |
| 128 | out of memory | – | 4100.4 | – | 32.0 |
| 160 | – | – | 5164.2 | – | 32.3 |
| 192 | – | – | 6243.5 | – | 32.5 |
| 224 | – | – | 7343.6 | – | 32.8 |
| 256 | – | – | out of memory | – | – |

Batch 32 is the batch per device of openpi's single-GPU π0.5 configs. The
host runs out of device memory at batch 128 with checkpointing and at 48
without. The engine runs out of its arena at 256 (54.1 GiB needed, 51.8 GiB
available), so 224 is its largest batch on this card.

The engine's per-sample time is lowest near batch 32 and rises slowly after
it: at larger batches the activation budget keeps fewer layers and the step
recomputes more. The multiple is large at small batch because the host's
fixed per-step costs dominate there (optimizer, clipping and the launch-bound
SigLIP forward, as on the A800 in § 3); past batch 32 it settles near 2×.

The board sits at its 700 W software power cap under load (clock-event
reason 0x4 in every busy arm, no thermal or hardware slowdown), so every arm
ran in that regime. A reference arm in the same window, an earlier engine of
this branch (`bb2bfed`), was 1.09× / 1.17× / 1.22× / 1.23× slower than the
receipt's engine at batch 1 / 8 / 32 / 128.

![step time](assets/h100/openpi_torch_step_light.svg)

### 7.2 Where the time goes

Engine only: kernel time per step at batch 32 (`nsys` CUDA trace, 3 steps
after 2 warm-up, `bench_step` at the auto activation budget; span 933.1 ms).
The host's breakdown by sub-structure (§ 3) has not been taken on this
device.

| kernels | ms per step | of span |
|---|---|---|
| dense GEMMs (cuBLASLt Hopper kernels) | 658.4 | 70.6% |
| GeGLU / GELU | 67.4 | 7.2% |
| joint attention softmax | 43.7 | 4.7% |
| SigLIP attention | 39.1 | 4.2% |
| copies, adds, RoPE | 27.3 | 2.9% |
| bias and column sums | 19.1 | 2.0% |
| row reductions | 18.3 | 2.0% |
| norms | 18.2 | 2.0% |
| AdamW | 17.6 | 1.9% |
| other kernels (clipping, small GEMMs) | 12.2 | 1.3% |
| idle gaps | 11.9 | 1.3% |

At an earlier commit of this branch with the same GEMM calls, the dense GEMMs
ran at 0.96–0.97 of the sustained bf16 GEMM rate measured on this board under its
power cap (671–688 TFLOPS); the GeGLU kernels run at HBM bandwidth. The
GeGLU, joint softmax and SigLIP attention rows are where the remaining
non-GEMM time is; each needs a fused or Hopper-specific kernel that is not in
this receipt.

## 8. RTX 6000 Ada Generation (`cuda_sm89`), one GPU

Receipt A (2026-11-13). Target `cuda_sm89`, added by this campaign: `-DFRT_TRAIN_TARGETS=cuda_sm89`,
`arch=compute_89,code=sm_89`, and every run's own header prints `cc=sm_89 sass=sm_89 ptx=89 native=true`.
Ada has no wgmma and no TMA, so this target builds the shared kernels only - no CUTLASS, and nothing taken
from `cuda_sm90`'s bundle, including its `vision_fp32_scores` default, which starts here at the eager
rounding points and is priced on this device rather than inherited. Eight cards of 46068 MiB (44.42 GiB
usable), driver 610.57.04, CUDA 12.9.86, cuBLASLt 12.09.02, system NCCL, compute mode `Exclusive_Process`.

The card is at its **300 W software power cap in every window and every ceiling segment measured here**:
SM 780-990 MHz under load against a boost clock above 2200 MHz. Absolute milliseconds therefore move with
how warm the machine is, and only same-window ratios travel. The ceiling was measured on this device, three
segments of 40 s, wall clock and CUDA events on the same loop, telemetry sampled during each: **bf16 97.4
TFLOP/s** (spread 97.3-99.6), fp16 105.7, fp32 with TF32 59.0, fp32 without TF32 26.3; memory bandwidth
0.63 TB/s copy, 0.70 read-reduce, 0.62 triad. The A800 and H100 ceilings are not used anywhere in this
section.

Data and forms are the ones § 1 defines, from one generator, on the public `lerobot/pi05_base` checkpoint
(revision `22c30e5b`, fp32 safetensors). The host is judged against dumps taken **here**: the reference step
run twice in two processes is bitwise equal at batch 1 and batch 4, and the checkpointing and
no-checkpointing forms are bitwise equal to each other, so the environment is deterministic and comparisons
made in it are verdicts.

### 8.1 The whole step

`benchmarks/ab_openpi_torch.py`, three rounds with the arms alternating position, 6 timed steps after 2
warm-up per arm and round, nothing else on the device before or after any arm
([`benchmarks/ada6000/openpi_torch.json`](../benchmarks/ada6000/openpi_torch.json)).

| batch | openpi PyTorch, checkpointing | openpi PyTorch, no checkpointing | engine | engine vs checkpointing | vs no-checkpointing |
|---|---|---|---|---|---|
| 1 | 548.5 ms | 463.5 ms | **238.1 ms** | **2.30×** | 1.95× |
| 4 | 1317.1 ms | 1074.7 ms | **659.2 ms** | 2.00× | 1.63× |
| 8 | 2464.9 ms | 1993.2 ms | **1305.9 ms** | 1.89× | 1.53× |

The numbers above are the rerun on the build under delivery (`" + BUILD + `); the first pass at the same
window, on `32fcbcad2a4d`, gave 547.7 / 1316.2 / 2466.2 and 239.9 / 662.1 / 1310.7 - within 0.6% - and the
engine code has not changed between those builds, which the rerun is there to demonstrate rather than assume.
The advantage narrows with the batch, as it does on the published devices, because the host's fixed dispatch
overhead is what the engine's ratio is partly made of; per sample, the host falls from 548.5 to 308 ms and
the engine from 238.1 to 163 ms by batch 8. Engine and host in this table are the same arithmetic: `openpi_bf16`,
`foreach` AdamW, clip 1.0, TF32 as the host's constructor sets it.

![step time](assets/ada6000/openpi_torch_step_light.svg)

### 8.2 The batch envelope, and where each arm stops fitting

One round of 4 timed steps per batch, the whole envelope in the same window discipline; the arms report
their own out-of-memory batch rather than having the row dropped.

| batch | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| host, checkpointing | 549.6 | 781.4 | 1319.1 | 2454.7 | 3723.6 | 5005.6 | 7459.1 | 9875.9 |
| host, no checkpointing | 465.5 | 657.8 | 1079.8 | 1983.5 | 2974.1 | 3969.6 | out of memory | not attempted |
| engine | 244.1 | 375.4 | 662.3 | 1305.0 | 2044.8 | 2878.6 | 4504.5 | 6020.8 |

`first_oom_batch`: 24 for the host without checkpointing; the host with checkpointing and the engine were
still fitting at 32. On a 44.42 GiB device the envelope truncates well before the 80 GB receipts' 128 and
256 - that is the device, not the step.

### 8.3 The LeRobot host in its forms

[`benchmarks/ada6000/lerobot.json`](../benchmarks/ada6000/lerobot.json). The envelope is one fresh
process per arm and batch (neither host bench catches an out-of-memory, so one process walking the envelope
could not tell "does not fit" from "crashed"); the windows are two interleaved rounds at the batches the
envelope showed to fit.

| LeRobot form | batch 1 | batch 2 | batch 4 | batch 8 | peak GiB (1/2/4/8) |
|---|---|---|---|---|---|
| `dtype=bfloat16` | 459.9 (1.97×) | 615.8 (1.68×) | out of memory | — | 37.0 / 37.0 / — / — |
| `dtype=bfloat16`, checkpointing | 583.9 (2.50×) | 840.3 (2.30×) | 1378.7 | 2581.9 | 37.0 flat at every batch |
| `dtype=float32` | out of memory | — | — | — | 44.3 reached at batch 1 |
| PEFT LoRA | 119.8 (2.26×) | — | 434.6 (2.30×) | fits | 11.8 / 15.1 / 21.4 / 33.9 |
| `train_expert_only` | 150.0 (2.32×) | — | 461.0 (2.29×) | fits | 13.9 / 17.1 / 23.5 / 36.1 |
| `freeze_vision_encoder` | 336.9 (1.68×) | — | 756.7 (1.34×) | out of memory | 30.8 / 30.8 / 36.5 / — |

The multiples are the host's median over the engine's in the same window. The peaks reproduce § 5's published
A800 numbers to about a tenth of a GiB - 36.95 against 37.0, `train_expert_only` 13.93/23.49/36.10 against
13.9/23.5/36.1, LoRA 11.79/21.38/33.92 against 11.8/21.4/34.0 - which is the evidence that these are the same
forms measured on a smaller card, not different ones measured on this one. What does not fit here is what the
published peaks say cannot fit in 44.42 GiB: fp32 (64.0 GiB at batch 1 there), `freeze_vision_encoder` at
batch 8 (53.0), bf16 without checkpointing at batch 4 (45.1). Those are boundaries of the device and each was
found by running it.

Every timed row in this section comes from the same pass on the build under delivery: the envelope's per-arm
medians and both windows are `receipts/timing_final/`, measured on `1e564bbacc57` and reproduced on the branch tip
within 1.2% (§ 9's step-17 note). The envelope rows for checkpointing at batches 4 and 8 are from the envelope pass
itself, which is the only pass that reached those batches.

The engine in the three partial forms, timed and gated on this device:

| engine form | in-graph parameters | batch 1 | against the engine's own full step | against the host's dump of that form |
|---|---|---|---|---|
| `frozen=vision_tower` | 368 | 202.5 ms | identical loss, 0 of 2.83 B gradient elements differing | 0 failures of 368; population median 0.274 σ against 1.024 σ for a host draw |
| `frozen=paligemma.` | 208 | 64.5 ms | loss identical (2.968581278); **the expert's gradients are not** — 269,167,555 of 427,932,672 elements differ from the full step, max \|diff\| 1.01e-02 of max \|g\| | 0 failures of 208; median 0.271 σ against 0.923 σ |
| PEFT adapter | 80 | 52.4 ms | — (judged against the host, as an adapter form is) | 0 failures of 80; median 0.136 σ against 0.324 σ |

One row in that table contradicts the documentation it was measured under, and it is worth stating plainly
because § 2.4 of USAGE claims it as a bit-for-bit property. With `frozen=vision_tower` it holds exactly: 0 of
2.83 billion trainable gradient elements differ from the full step. With `frozen=paligemma.` it does not: the
expert's gradients differ from the full step's on 63% of elements, with the largest gap about 1% of the largest
gradient. The partial form's *backward* is a different graph - leaving out the VLM half of every joint layer
changes which GEMMs run and at what extent, and on this SKU narrow-row bf16 products are the case where the
library switches reduction (see the arithmetic floor in § 1 of this campaign's notes). The gate's own criteria
still pass, and against the host's dump of the same form the reading is 0 failures of 208 parameters and 0.271 σ
against the host's own 0.923 σ - so this is a difference from the engine's *own* full step, on this device, in a
path whose shapes changed; it is not a failure to reproduce the host, which is what the parity claim rests on.
What it does mean is that "the gradients of the trainable parameters are the full step's" is a property of the
vision-tower freezing, verified bit for bit here, and not a property of freezing PaliGemma on this architecture.

### 8.4 The JAX host: a boundary, measured, and not carried over

The JAX host was run here rather than assumed away, in one fresh process at batch 1 and again through the
envelope driver. It fails **inside the jitted initialization**, before any step is timed: XLA reports that
the compiled initialization needs 37.48 GiB and its allocator dies 288 MiB short of its grant, then
`RESOURCE_EXHAUSTED`. Its step peaks at 53.7-54.1 GiB on an 80 GB device (§ 4), which is above this card
before any activation is counted - the fp32 parameters, gradients and moments of 4.14 B parameters are 43.5
GB on their own. `first_oom_batch = 1`.

The **engine in the JAX host's own form** - fp32 masters and two fp32 moments, `openpi_jax` +
`fused_fp32_master`, the shape that form has - does not fit here either: `first_oom_batch = 1`. The engine in
the openpi form does, at 241 ms and 43.7 GiB in use.

So this cell has no ratio on this device, and none is borrowed from the A800's row. Two consequences follow
and are stated rather than smoothed: `tools/dump_reference_openpi_jax.py` cannot produce a reference dump of
that form here, so the engine's `openpi_jax` profile has no host to be gated against on this target and its
parity against the JAX host is not claimed; and the same limit applies per device to the eight-device matrix,
because that form replicates the optimizer state across ranks.

### 8.5 Where the time goes, and what the ceiling is at these shapes

Engine only, `nsys` CUDA trace of `bench_step` at batch 8 with the automatic activation budget, 6 steps
([`benchmarks/ada6000/openpi_torch.json`](../benchmarks/ada6000/openpi_torch.json)): 1276.6 ms of kernel
time against a 1305.9 ms step, so 29.3 ms is gaps and launch overhead.

| kernels | ms per step | of kernel time |
|---|---|---|
| dense GEMMs (cuBLASLt) | 1018.4 | 79.8% |
| AdamW | 70.1 | 5.5% |
| GeGLU / GELU | 66.9 | 5.2% |
| other kernels | 43.1 | 3.4% |
| SigLIP attention | 25.3 | 2.0% |
| joint attention softmax | 25.3 | 2.0% |
| copies, adds, RoPE, casts | 15.9 | 1.2% |
| row reductions | 9.7 | 0.8% |
| norms | 1.8 | 0.1% |

The GEMM share here (79.8%) is larger than the H100's 70.6% and the A800's, which is what a bandwidth-poor,
power-capped consumer-architecture card does to a ranking: the non-GEMM work is not slower, it is just a
smaller part of a step whose GEMMs sit closer to the machine's limit. Reading that limit properly needs the
ceiling **at the step's shapes**, not at a square matrix: summing the arithmetic from the engine's own GEMM
range labels gives 108.4 TFLOP per batch-8 step through 1018.4 ms of kernel time, so **106.5 TFLOP/s** -
which is above the 97.4 TFLOP/s sustained 8192³ ceiling, and that is not a contradiction but the point:
measured alone at the shapes this step issues, the same capped card sustains **90.0 to 120.9 TFLOP/s** (median
102.1, every arm at the cap, two segments each), because a power-limited device's rate is a property of the
arithmetic intensity of the call, not a single number on a datasheet. Against that shape-matched ceiling the
step's GEMMs run at 104.7% of the median and below the fastest single shape - which is the honest way to say
the GEMMs are at this machine's rate: there is no large gap to close there, and the claim is now backed by the
arms rather than by an inference from a square matrix.

The door that claim leaves open is algorithm choice, so it was measured rather than assumed: with cuBLASLt's
autotune enabled the same batch-8 step runs **1242.5 ms against 1282.7 ms** on the heuristic's first choice -
3.1% faster, with 32 of the step's GEMM families landing on a non-first-ranked algorithm. It is not free. The
same run's *step digest changes*, forward loss included, which is what `gemm_algo` being documented as a Tier-2
choice means in practice: a different reduction tree is a different arithmetic order, and adopting it would
re-open every parity reading in § 8.6 and require re-anchoring against the host's dumps. A measured price on an
open obligation, then, and not a delivered change - this campaign's product is the two matrices, and under
`host_precision_only` a schedule change still owes its own gated assessment before it can ship.

The rest of the headroom is in the 20% that is not GEMM: the optimizer at 70.1 ms (33.1 GB of parameter,
gradient and moment traffic, which is 76% of this card's measured copy bandwidth), GeGLU at 66.9, the two
attention rows at 50.7, the clip's sum-of-squares at 24.8 - 44% of that bandwidth, the worst efficiency of any
kernel above 1% here - and the copies at 15.9. Each is an obligation with a disposition and a price at this
commit in the campaign state, and none of them is reachable by moving a precision point.

### 8.6 Equivalence on this device, and what it is read against

Every gate below was taken against dumps produced on **this** device - no anchor, digest, reference dump or
ceiling was carried from the A800 or the H100, because a GEMM library chooses another reduction tree on another
architecture and the host's own attention backend changes with it.

| what | reading here |
|---|---|
| the host, twice, in two processes | bitwise equal at batch 1 and at batch 4; the checkpointing and no-checkpointing forms bitwise equal to each other |
| exact checks | mask exact (0 of 1,036,324), position ids exact, step-0 learning rate exact, in-graph parameters 805 on both sides with the 7 outside named, C ABI bitwise (loss, the 6.74 GB gradient buffer, the total norm, the updated parameters) |
| M1 forward | OK, 0 readings beyond 2σ (4 of 51,200 bf16 codes one code apart in the action projection) |
| M2 gradients | OK, 0 failures of 805, 0 listed beyond 2σ, against the host's own doubled batch |
| M3 step | OK; nothing beyond 8σ that is also off by more than half its own size |
| the population, batch 1 | gradients median **0.526 σ** where a host one-code draw sits **0.964 σ** from the host; step-1 update 0.675 σ against 1.075 σ |
| the population, batch 4 | gradients 0.624 σ against 0.918 σ; step-1 update 0.710 σ against 0.970 σ |
| the partial forms | above, in § 8.3: bit-for-bit against the engine's own full step, and inside the same-form host draws |
| the shared-kernel manifest | `kernels=0 verified=0`: this branch declares no kernels copied from the inference repository, so the provenance gate is genuinely empty rather than borrowed |

Two things this table does not say. It does not say bitwise-equal-to-the-other-targets: the arithmetic floor of
this SKU is different (§ 8.7), and a bitwise claim across targets would be false. And it does not rest on any
threshold: the scale in every σ figure is the host's own measured move, taken twice.

Because this target records platform faults, each gate arm was run **three times in separate processes** and
judged by bitwise majority rather than once: forward, gradients and step at batch 1, gradients and step at batch
4, the reduction order, the activation policy, and both kernel suites.

### 8.7 Two properties of this card that change how its numbers must be read

**Narrow-row bf16 matrix products are less accurate than the analytic bound, in both implementations.** The
load gate compares a bf16 linear against the exactly-rounded sum with a bound of "fp32 accumulation plus one bf16
half-ulp". On the action expert's q_proj (1024 terms, 37 rows) the engine lands at **4.815×** that bound with
39% of the output codes differing. Asking the host the same question with its own library, at the same shape,
gives **5.9-7.0×** - worse than ours - while at 2048 rows both fall inside it (0.902×), and the same test in fp32
is clean (0.123×, so no TF32 is sneaking in). Restricting cuBLASLt's workspace lowers the exceedance to ~3× but
not below 1: on this architecture the library splits the sum into partials for narrow shapes. The consequence is
procedural, not rhetorical - on this device the analytic bound is not attainable by anybody for those shapes, so
those readings are judged against the host's own distribution, and no cross-target bitwise claim is made.

**The fused joint attention cannot launch here at all, and the training step never calls it.** The prototype
asks 102,400 bytes of shared memory per block at its narrow (64-row) width and 136,192 at its wide one; an Ada
device grants at most 101,376. Its own gate therefore reported a boundary rather than dying:
`verifier gate_skipped: kernel=fused_attention_forward_bf16 reason="...needs 102400 bytes... grants at most
101376"`. What that costs is answered by the call graph and not by the failure: the only caller of
`fused_attention_forward_bf16` in the tree is that gate, the step completes at batches 1, 4 and 8 without
reaching it, and the gate's own header records the prototype at 0.6× of the GEMM + softmax + GEMM path it would
replace. The attention the step does use is covered by the kernel gates and by the forward reference above.

### 8.8 The three hosts in one window

[`benchmarks/ada6000/hosts.json`](../benchmarks/ada6000/hosts.json). The receipts above are three windows:
every ratio in them is same-window, but the windows are adjacent rather than shared, and on this card that
matters - the engine's batch-1 median read 235.25 ms in the LeRobot window and 238.1 ms in the openpi one,
so a ratio built across two windows would be a number the machine never produced. This subsection is one
window: both torch hosts and the engine interleave inside the same alternating rounds (the driver takes
`--host` as a list for exactly this), and every bar divides by the same engine column.

| arm | batch 1 | batch 4 | batch 8 | host ÷ engine |
|---|---|---|---|---|
| engine (`openpi_bf16`, foreach AdamW, auto activation budget) | **238.9** | **658.9** | **1303.5** | — |
| openpi PyTorch, gradient checkpointing | 544.0 | 1305.1 | 2453.8 | 2.28× / 1.98× / 1.88× |
| LeRobot, bf16 + gradient checkpointing | 585.5 | 1408.0 | 2677.9 | 2.45× / 2.14× / 2.05× |
| openpi JAX | out of memory at batch 1 | — | — | — |

![step time, three hosts](assets/ada6000/hosts_step_light.svg)

Build `19fbf07` (`dirty=0`, `cc=sm_89 sass=sm_89 native=true`), two rounds with the arm order alternating,
medians over 12 timed steps per arm and batch, the device at its 300 W cap in every arm (SM 1080 MHz median,
`throttled=true`). The engine column agrees with the two published windows inside the 1.2% cross-window
drift § 8 documents. The JAX row is the boundary of § 8.4 drawn into the figure as a labelled gap: its first
step needs more than the 44.4 GiB this card reports, at any batch, and the engine in the JAX host's own form
stops there too. LeRobot's plain bf16 is the other boundary behind the checkpointed form chosen here: it fits
through batch 2 and stops at 4 (§ 8.3). The ratios sit a hair under the published ones (2.30/2.00/1.89 and
2.47/2.10/1.98); the arms moved in both directions between the windows (this engine column is slower than the
LeRobot window's and this openpi host is faster than its own window's), which is window drift, not a trend -
and it is exactly the effect size § 8 documents as the reason to publish this figure as one window.

## 9. Eight devices (`cuda_sm89`, data parallel)

Receipt B1 (2026-11-13, engine `1e564bbacc57`, ABI 9, `dirty=0`, `cc=sm_89 sass=sm_89 native=true`).
[`benchmarks/ada6000/dp8.json`](../benchmarks/ada6000/dp8.json).

The multi-GPU code has been in this repository since its first data-parallel commit and has never been
driven: there was no rank launcher anywhere in it, and no published number from a multi-rank run on any
device. Driving it found two defects, both silent, both in paths that could not have been reached without
launching ranks.

1. **The sharded arm could not run at all.** Every rank died with NCCL's `ncclGroupEnd: not in a group
   call`: `gather_all_units()` closed a group that nothing had ever opened (`Comm::group_begin` is declared,
   defined, and called nowhere). This is not an exotic configuration - the path is taken whenever the
   optimizer is sharded and early updates are off, and early updates are off whenever the step **clips**,
   which is what both hosts do.
2. **A step taken in two calls could not finish, and said nothing.** After the first fix, the eight ranks
   agreed on the reduced gradients (7 of 7 identical to rank 0) and on **none** of the updated parameters
   (0 of 7). With the optimizer sharded, a rank updates only the byte ranges it owns; the gather that hands
   out the rest lived in `frt_trainer_step` and not in `frt_trainer_optimizer_step`, so a caller that splits
   the step - which is exactly what a gate must do to read gradients before the clip scales them - got a
   silently half-finished step. The completion is now an ABI entry (`frt_trainer_gather_updates`, version
   8 → 9) and the launcher calls it; both arms then show 7 of 7 on gradients **and** on parameters.

### 9.1 The gate: eight ranks against one device, same samples

The reference is the same launcher, the same samples, one rank, no group - and that reference is bitwise
reproducible between processes (805 of 805 gradients and 805 of 805 updated parameters identical when the
control is run twice), so whatever the eight-rank run differs by belongs to the reduction. The yardstick is
the engine's own accumulation noise measured at this batch on this device: the `self_rel_l2` (one-code
perturbation of the forward) and `algo_rel_l2` (a different GEMM algorithm) columns of the M2 gate over the
control dump. No fixed threshold appears anywhere in this.

| global batch 8, 8 ranks | states replicated | states sharded |
|---|---|---|
| gradients bitwise equal to the one-device step | 1 of 805 | 1 of 805 |
| median relative distance | 2.20e-2 | 2.20e-2 |
| in sigma of the engine's own noise | median 0.44, p90 0.66, p99 1.01, max 1.42 | median 0.44, p99 1.00, max 1.39 |
| well-conditioned parameters beyond 2σ + 1e-2 | 0 | 0 |
| the engine's own backward gate over the dump | OK, 0 failures of 805, 0 beyond 2σ | OK, 0 failures of 805, 0 beyond 2σ |

**Sigma, not bitwise, and inside the noise.** Each rank's bf16 gradient is divided by the world and the
ranks' results are summed in bf16 (DeepSpeed's order): that is a different accumulation order from one device
summing the batch, so one tensor in 805 agreeing bit for bit is the expected shape of this result rather than
a failure to reproduce it. The M2 row in `docs/ROADMAP.md` asks for bitwise "where the contract allows"; on
this path the contract does not allow it, and the reading above is the alternative it prescribes.

Two limits of this reading, stated because they bound what was measured: the C ABI returns a step's **mean**
loss and not its per-element losses, so a dump written by ranks cannot carry a second step's per-sample
losses and `test_step_reference` is unreachable for it - the step-level comparison is made directly on the
reduced gradients and updated parameters instead. And the ABI has no read for optimizer-state bytes, so the
sharding is judged on what a step leaves visible, not on the state bytes themselves.

Because this target records platform faults, the contract asks a faulty-prone gate for a vote count, and one
run per setting is a reading rather than a vote. The whole chain - fresh eight-rank dumps (new processes, new
NCCL reductions, the engine drawing its own optimizer moments), the engine's own gate over each dump against
the measured yardstick - was therefore run **three times** at build `23fa3b2`, after re-recording the control
and checking it bitwise reproducible between processes (805 of 805 gradients and 805 of 805 updated
parameters identical across two processes):

| arm | bitwise of 805 | σ median | σ p99 | σ max | beyond 2σ + 1e-2 | ranks agreeing |
|---|---|---|---|---|---|---|
| vote 1, replicated | 1 | 0.442 | 1.01 | 1.42 | 0 | 7 of 7 |
| vote 1, sharded | 1 | 0.443 | 1.00 | 1.39 | 0 | 7 of 7 |
| vote 2, replicated | 1 | 0.442 | 1.01 | 1.42 | 0 | 7 of 7 |
| vote 2, sharded | 1 | 0.443 | 1.00 | 1.39 | 0 | 7 of 7 |
| vote 3, replicated | 1 | 0.442 | 1.01 | 1.42 | 0 | 7 of 7 |
| vote 3, sharded | 1 | 0.443 | 1.00 | 1.39 | 0 | 7 of 7 |

Three votes, six arms, unanimous: exactly one gradient tensor in 805 lands bitwise in every arm, the same
distribution sits inside the engine's own noise, nothing crosses 2σ, and the engine's gate over every dump
reported OK, 0 failures of 805. The votes reproduce the delivered single run to the third decimal - which is what a deterministic
reduction over a fixed batch should do even on a power-capped card, since the noise here is arithmetic, not
thermal. [`benchmarks/ada6000/dp8.json`](../benchmarks/ada6000/dp8.json) `equivalence_m2.votes`;
logs, per-arm yardstick CSVs and the comparison under `receipts/dp_vote/`.

### 9.2 What eight devices buy, and what they cost

One process per rank, one device per rank (`Exclusive_Process` compute mode), `NCCL_P2P_LEVEL=SYS` as this
target's platform fault requires, 6 timed steps after 2 warm-up.

| ranks | samples per rank | global batch | ms per rank | samples/s | against one device on the same global batch |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 230.0 | 4.35 | — |
| 2 | 1 | 2 | 821.0 | 2.44 | **0.56× — slower than one device** |
| 4 | 1 | 4 | 1116.2 | 3.58 | 0.82× |
| 8 | 1 | 8 | 1253.3 | 6.38 | 1.05× (one device on batch 8 measures 1310.7 ms in § 8.1) |
| 8 | 4 | 32 | 1627.6 | 19.66 | 3.73× (one device on batch 32: 6058.5 ms) |
| 8, sharded | 1 | 8 | 1698.9 | 4.71 | +35% against the replicated arm at the same shape |

Every row is the median over the ranks of the rerun at `1e564bbacc57`. The first pass at these arms was built
from an uncommitted tree; its numbers are gone from this document rather than kept because they were close.

![DP throughput](assets/ada6000/dp8_step_light.svg)

The batch envelope at eight devices, which that table probed only at one and four samples per rank, was then
walked to per-rank 8 - global batch 64 - at build `23fa3b2`, two timed steps per arm, existence rather than
timing, both optimizer shapes at every size. Everything fit; the sharded arm pays its known toll at every
size, and rank agreement stays 7 of 7 throughout:

| samples per rank | global batch | replicated ms/rank | sharded ms/rank | sharded toll |
|---|---|---|---|---|
| 2 | 16 | 1364.0 | 1810.2 | +33% |
| 4 | 32 | 1616.6 | 2056.2 | +27% |
| 6 | 48 | 1960.6 | 2403.4 | +23% |
| 8 | 64 | 2322.5 | 2740.2 | +18% |

![eight-device envelope, replicated against sharded](assets/ada6000/dp8_parts_light.svg)

At global batch 64 the replicated arm runs 27.6 samples/s against the single device's 5.3 samples/s at batch
32 (§ 8.2) - the exchange is a fixed ~1030 ms, so the toll per sample keeps shrinking as the batch grows, and
the sharding toll shrinks with it: the gather of sharded updates is the same 6.7 GB of bytes whatever the
batch, spread over more compute. [`benchmarks/ada6000/dp8.json`](../benchmarks/ada6000/dp8.json)
`scale.batch_envelope_at_eight`; logs under `receipts/dp8_envelope/`.

The partial-parameter arms of the engine, measured on the same eight devices in the same shape, are the clearest
evidence in this section that the step's eight-device cost is bytes rather than arithmetic - the trainable set
shrinks, the exchange shrinks with it, and the step follows:

| engine form on 8 ranks | trainable parameters | ms per rank | the same form on one device |
|---|---|---|---|
| full (openpi) | 805 | 1253.3 | 239.9 (§ 8.1) |
| `frozen=vision_tower` | 368 | 1111.0 | 202.5 (§ 8.3) |
| `frozen=paligemma.` | 208 | 228.0 | 64.5 (§ 8.3) |
| PEFT adapter | 80 | 51.5 | 52.4 (§ 8.3) |

The LoRA row is the one that makes the argument: with 80 trainable parameters the eight-device step costs
51.5 ms, which is the **same** as the single-device step in that form, because there is nothing left to exchange
that the arithmetic did not already dwarf. Between it and the full row sits exactly the gradient volume the
fabric measurement prices at 11.4 GB/s.

The reason is on the wire, not in the step. The gradient set every step must exchange is 6,736,578,240 bytes
of bf16 - the number the engine's own C ABI reports - and measuring that all-reduce across these eight cards
with **no engine in the loop** gives 1027.5 ms, a bus bandwidth of 11.4 GB/s, the same 11.4 GB/s at 1.7 GB and
at 0.2 GB: there is no NVLink on these cards, the transport is PCIe, and the size does not matter.

So the step is compute **plus** exchange, and the exchange does not shrink when the per-rank batch does: at
one sample per rank, 229 ms + 1027 ms = 1256 ms against 1250 ms measured (about 6 ms of the reduction hidden);
at four samples per rank, 665 + 1027 = 1692 against 1623 measured (about 69 ms hidden). Roughly 4-6% of the
reduction overlaps the backward here even though the engine issues it per layer on its own stream. Two ranks
are therefore *slower* than one, eight ranks at one sample each reach parity with one device doing the whole
batch, and it is only when each rank has real work to do - four samples, global batch 32 - that the devices
pay for themselves, at 3.73× the single device.

The sharded optimizer costs a further 35% at one sample per rank because it exchanges the updated parameters
(7.47 GB) on top of the gradients. And the diagnostic that tests the other hypothesis - turning clipping off,
which is what enables the engine's early reduce-update-gather path - changes nothing measurable at one sample
per rank - 1249.9 ms with clipping off against 1253.3 ms with it, 0.3% apart: where in the step the reduction is
issued is not the limit on this box; the bytes on the wire are.

### 9.3 The host at eight devices, and why the margin narrows

The same window, with the host's own trainer under `DistributedDataParallel` (its production form: TF32 as its
constructor sets it, clip 1.0, foreach AdamW, the same synthetic batch sliced contiguously per rank), two
rounds with the arms alternating position, 8 of 8 ranks reporting in every arm, `problems: []`.

| global batch | host, checkpointing | host, no checkpointing | engine | engine vs host |
|---|---|---|---|---|
| 8 | 1666.7 ms | 1609.5 ms | **1253.3 ms** | 1.33× / 1.29× |
| 16 | 1878.5 ms | 1778.5 ms | **1393.3 ms** | 1.35× / 1.28× |

Medians of two rounds; the engine's batch-16 arm is the one row with a spread worth naming (1363.8 to
1422.8 ms across the rounds, 4%), which is why the batch-8 pair is the headline and the batch-16 ratios are
given to two decimals rather than one.

Against the single-device matrix the engine's margin **shrinks**: 1.88× at batch 8 on one GPU becomes 1.33× on
eight. That is not a regression in the engine and it is not a coincidence; it is the toll. Both implementations
now pay the same ~1027 ms of gradient exchange per step, which does not depend on how the batch is split:

| | per-rank compute at one sample | + exchange (measured) | step measured |
|---|---|---|---|
| host, checkpointing | 547.7 ms | 1575.2 ms predicted | **1666.7 ms** (5.8% off) |
| engine | 230.0 ms | 1257.5 ms predicted | **1253.3 ms** (0.3% off) |

The added term is the same for both arms, so a ratio of 2466.2 to 1310.7 on one device becomes 1666.7 to 1253.3
on eight. A fixed cost shared by both
arms shrinks any ratio it touches — which is the honest reading of what eight of these cards do to this
comparison, and it is why the single-device matrix is the one that should be compared with the published A800
and H100 rows.

The same paired window at two and four devices - the missing middle of that sentence, measured at build
`2116125` - shows the narrowing is continuous rather than a cliff at eight:

| world, global batch 8 | host, ms per step | engine, ms per step | host ÷ engine |
|---|---|---|---|
| 1 GPU (the combined window of § 8.8, at `19fbf07`) | 2453.8 | 1303.5 | **1.88×** |
| 2 GPUs | 1890.6 | 1212.6 | **1.56×** |
| 4 GPUs | 1735.2 | 1244.8 | **1.39×** |
| 8 GPUs | 1671.0 | 1253.7 | **1.33×** |

![margin curve](assets/ada6000/dp8_margin_light.svg)

Read the two columns separately: the engine's step **flattens** against the exchange floor (1304 / 1213 /
1245 / 1254 ms - the ring all-reduce of the 6.70 GB gradient set costs ~590 ms across two ranks, ~880 across
four, 1027.5 measured across eight), because its per-rank compute is already small; the host's step keeps
**falling** as ranks slice a much larger compute (2454 / 1891 / 1735 / 1671 ms). A ratio whose denominator
stops falling narrows - it is the fabric, not a regression. The world-8 pair repeats the delivered
`1e564bb` numbers (1666.7 against 1252.3, 1.331×) inside window drift, which is what four separate
interleaved windows should produce. Each pair is same-window; the pairs share no window with each other, so
the curve is read as a curve of ratios, not as one machine's timeline
([`benchmarks/ada6000/dp8.json`](../benchmarks/ada6000/dp8.json) `host_cells.margin_curve`; logs under
`receipts/dp_margin/`).

LeRobot's own eight-device windows, measured the same way. The partial forms are paired **form against form** —
the host's LoRA/expert-only/freeze-vision step against an engine arm in *that* form (`--frozen`, `--adapter`),
not against the engine's full-parameter step; an earlier pass made that comparison and it measures the
difference between two forms rather than between two implementations, so those rows were rerun.

| LeRobot form on 8 ranks | host, ms per rank | engine in the same form | ratio | rounds |
|---|---|---|---|---|
| bf16 | 1889.6 | 1248.7 (full form) | 1.51× | 2 |
| bf16 + checkpointing | 2035.6 | 1248.5 (full form) | 1.63× | 2 |
| PEFT LoRA | 120.8 | **51.5** | 2.35× | 2 |
| `train_expert_only` | 401.3 | **228.0** | 1.76× | 2 |
| `freeze_vision_encoder` | 1539.9 | **1111.0** | 1.39× | 2 |

8 of 8 ranks reporting in every arm, `problems: []`, engine `1e564bbacc57`. Each row is the median over its two
rounds (bf16 1908.3 and 1870.9; checkpointing 2083.8 and 1987.4; LoRA 119.9 and 121.7; expert-only 401.5 and
401.1; freeze-vision 1539.2 and 1540.6). The first two rows are labelled as full-form comparisons because that
is what their window measured. The LeRobot fp32 form is not on this list: it
does not fit one device of this box (measured), and data parallelism replicates its fp32 parameters, gradients
and two fp32 moments on every rank, so eight devices do not make it fit — that cell is a boundary, and it is
stated as one rather than left as an empty row. Both boundary cells were re-probed at build `23fa3b2` on the
eight-rank path: the fp32 window died on all eight ranks with `torch.OutOfMemoryError` at 62.75 MiB free per
card (the engine's matched fp32 arm in the same window ran, 1584.5 ms per rank), and the openpi JAX single-
device probe failed in the same place and the same way - rematerialization floor, then RESOURCE_EXHAUSTED at
the same 288 MiB request. The boundaries are properties of the device, not of the day
they were first measured (`receipts/boundary_confirm/`).

### 9.4 The same-batch control, which separates two questions

Whether **splitting a batch** across ranks changes the answer and whether **the group is wired correctly** are
different questions, and the eight-sample experiment cannot answer the first if it cannot answer the second. So
every rank was handed the *same* sample - the group's answer must then be the one-device answer, exactly - at
two, four and eight ranks, against the same launcher's own one-rank run of that sample.

| ranks, identical inputs | gradients bitwise equal to the one-device step | relative distance | in σ of the engine's own noise |
|---|---|---|---|
| 2 | **805 of 805** | 0 | 0 |
| 4 | **805 of 805** | 0 | 0 |
| 8 | 2 of 805 | median 3.8e-3 | median **0.035 σ**, max 0.32 σ, 0 beyond 2σ |

The reduction is therefore **bitwise at two and four ranks and one bf16 code off at eight** — about thirty times
*below* the engine's own accumulation noise, with all eight ranks agreeing with rank 0 on both the gradients and
the updated parameters, in both optimizer shapes. That locates the eight-rank difference in the eight-way
reduction's partial sums rather than in the launcher, the communicator, or the idea of reducing at all. In the
real case (distinct samples per rank, § 9.1) the same effect sits at median 0.44 σ, which is the number the
contract's M2 row expects when bitwise is not on offer.

These control arms were deliberately run as one cold step each (`--steps 1 --warmup 0`) because the digest is
what they measure: their per-rank milliseconds include cuBLASLt plan creation and the activation-budget
measurement of a first step, so they are *not* step times and are not comparable with the scaling table above.

## 10. Method notes

- Interleaving order and timestamps are in the logs named by each receipt
  (`s29.log`, `s30.log`, `s31.log`, `s46.log`, `s47a.log`–`s47c.log`, `s48.log`, `s49.log`, `s49b.log`, `s50b.log`, `s50c.log`; the host JSON lines beside them). A run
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
- On the H100 (§ 7) the A/B is `benchmarks/ab_openpi_torch.py`: it lists the
  device's compute processes before and after the window and samples clocks,
  power and throttle reasons during every arm; the receipt's lines say which
  build, path and device ran.
- Two-GPU data-parallel timings of the public form are not in this document
  yet; the production host's two-GPU receipts are private.
