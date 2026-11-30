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
| Inputs | synthetic, the host's shapes: three 224×224 cameras, 200 prompt tokens (160 valid on sample 0, 17 fewer per further sample), 50×32 actions; identical generator for both hosts and the engine (`tools/hosts/openpi/dump_reference_openpi.py`, `tools/hosts/openpi/openpi_jax.py`) |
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

Read again on 2026-11-28 at `2cf615b` (receipt S236: the same commands and
order, two rounds, each arm started once the machine's load had settled; the
engine's medians over 6 timed steps):

| batch | host, checkpointing on | host, checkpointing off | engine | engine vs host (on / off) |
|---|---|---|---|---|
| 1 | 613.7 / 587.4 | 459.4 / 445.0 | 132.9 / 133.0 | 4.4–4.6× / 3.3–3.5× |
| 4 | 854.4 / 847.1 | 660.7 / 665.6 | 354.1 / 351.1 | 2.4× / 1.9× |
| 8 | 1363.1 / 1363.6 | 1084.6 / 1085.1 | 635.2 / 635.4 | 2.15× / 1.7× |

Both sides read up to 3% above S29's times at batch 4 and 8 in this window
and the ratios are S29's: the changes since (the policy schedule, the
on-policy update) left the supervised step as it was. The JAX and LeRobot
hosts of sections 4 and 5 were not read again.

![step time](assets/openpi_torch_step_light.svg)

## 3. Where the time goes

Receipt S30/S31 (2026-11-08, same engine build, GPU 1 of the same node, host
and engine interleaved). Host times are CUDA-event intervals between module
boundaries on the host's single stream
(`tools/hosts/openpi/profile_host_openpi.py`: the SigLIP tower from its embeddings to its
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

`tools/hosts/openpi/dump_reference_openpi_jax.py` writes the JAX host's step in the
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
[tools/hosts/lerobot/bench_host_lerobot.py](../tools/hosts/lerobot/bench_host_lerobot.py) (USAGE § 2.3).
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
`tools/hosts/lerobot/make_lerobot_synthetic.py` through LeRobot's own writer (no one's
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

`tools/data/bench_data_path.py` runs the engine step at batch 8 on synthetic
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
and the cache does not. `tools/data/bench_data_path.py --host-feed` runs the same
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

## 7. H100 (`cuda_sm90`)

One H100 PCIe 80 GB (114 multiprocessors, 310 W power limit), driver
595.112, CUDA toolkit 13.2 (cuBLAS 13.3), g++ 13.3; the engine at `e57af06` built for the `cuda_sm90` target ([LAYOUT.md](LAYOUT.md), Targets); the
hosts as in § 1 (openpi `215abfb`, PyTorch 2.7.1+cu126). The hosts were read on
2026-11-29 in one window, interleaved with the engine of that day, two rounds;
the engine's columns are its build of `e57af06` (2026-11-30, one round), medians of 4
steps, the hosts' columns as read then. Data:
[benchmarks/h100/](../benchmarks/h100/) (`openpi_torch.json`, `openpi_jax.json`, `lerobot.json`, `data_path.json`, `policy.json`; `hosts.json` for the figure below).

The machine is a container of about 15 cores on a shared 128-core host whose
load average ran from 8 to 27 during the readings. The hosts' small-batch
steps are CPU-bound and follow that load (their two rounds differ by up to
15%); the engine's steps do not (0.4% between rounds). This board measures
478 TFLOPS on an 8192-cubed BF16 GEMM, well under an SXM board's, so the
absolute times are this board's. The native pipeline's arithmetic costs the
step 8.6 ms at batch 1 against `cuda_sm80`'s on the same build and nothing at batch 4 and 8 (below).

### 7.1 The whole step

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/h100/hosts_step_dark.svg">
  <img alt="π0.5 training step time on one H100, the three hosts in their training forms vs FlashRT-Train, batch 1/4/8" src="assets/h100/hosts_step_light.svg" width="860">
</picture>

| batch | openpi PyTorch, checkpointing on | checkpointing off | engine | engine vs host (on / off) |
|---|---|---|---|---|
| 1 | 796.0 / 807.6 | 592.6 / 507.1 | **105.9** | 7.5–7.6× / 4.8–5.6× |
| 4 | 816.8 / 832.9 | 607.9 / 566.7 | **245.1** | 3.3–3.4× / 2.3–2.5× |
| 8 | 1098.5 / 1106.2 | 835.8 / 817.3 | **434.0** | 2.53–2.55× / 1.88–1.93× |

The engine's step at batch 8 is forward 122.2, backward 280.5, clip 3.7, AdamW 28.0 ms; at batch 32 it is 1644.6 ms. The multiple at
batch 1 is larger than on the A800 (§ 2) because the host's fixed per-step
cost is CPU time and this machine's cores are slower; batch 8 is the closer
reading of the two programs on the card.

What the target computes is the native inference pipeline's arithmetic
([EQUIVALENCE.md](EQUIVALENCE.md), "The aligned arithmetic of `cuda_sm90`"):
the step is within the openpi host's own perturbation there, and a rollout is
the pipeline's to the bit. Its speed settings beyond `cuda_sm80`'s values:
the column reductions' partials combined by a block per 32 columns, the norms' elementwise halves 8 elements a thread, the cooperative row reductions a lane per chunk, a row norm's statistics and apply in two launches, the tree-ordered row sums a warp a row, the ordered linears by the engine's tiled schedules (several in one launch), a norm's backward writing the residual stream's gradient in its pass, the rounded biases added by the pass that reads the product next, the GeGLU backward's product and gradients in one pass, SigLIP's GELU output and gradient in one backward pass, the joint layer's RoPE rows read and written in place, the joint layers handing their streams over as kept inputs, the stated attention's recompute keeping its probabilities for the backward, the rollout's prefix as a device graph (each the same bits on and off). The joint attention backward's products over keys padded to the pitch change the gradients' bits and stay within the host's perturbation ([EQUIVALENCE.md](EQUIVALENCE.md)). With every arithmetic setting off and the backward's keys exact (`cuda_sm80`'s
arithmetic on this card) the step reads 96.5–97.3 / 244.1–244.2 / 437.5–438.5 ms at batch 1 / 4 / 8, interleaved with the default's 105.5 / 244.1 / 433.6.

### 7.2 The JAX host

The JAX host as in § 4 (JAX 0.5.3, its training form), JAX → engine → JAX →
engine, then JAX without augmentation; the first step compiles in 177–208 s
here. The engine's three forms are those of § 4.2. Data:
[benchmarks/h100/openpi_jax.json](../benchmarks/h100/openpi_jax.json).

| batch | JAX host, training form | no augmentation | engine, A (the PyTorch host's form) | B `fused_fp32_master` | C (the JAX host's form) | A vs JAX | C vs JAX |
|---|---|---|---|---|---|---|---|
| 1 | 227.8 / 228.5 | 227.2 | **105.9** | 129.7 | **131.5** | 2.15–2.16× | 1.73–1.74× |
| 4 | 449.2 / 453.5 | 451.9 | **245.1** | 268.4 | **269.6** | 1.83–1.85× | 1.67–1.68× |
| 8 | 730.1 / 727.0 | 720.9 | **434.0** | 459.7 | **463.8** | 1.68× | 1.57× |

The fp32-master optimizer costs 25 ms per step at any batch size here (AdamW
27.5–28.2 ms as `foreach`, 52.7–53.6 ms with fp32 masters); the JAX form costs
the same within 1 ms. Under `openpi_jax` the time path is the library's (that
profile keeps the adaptive norms' dense layers in bf16, [EQUIVALENCE.md](EQUIVALENCE.md)). Peak device memory of the JAX host is 53.7–54.1 GiB, as on the
A800.

### 7.3 The LeRobot host

LeRobot's forms as in § 5 (LeRobot `3f797de`, transformers 5.16.1, PEFT
0.21.2, PyTorch 2.7.1+cu128), each against the engine in the openpi form and,
for the partial forms, against the engine in the same form; two rounds where
two numbers; the engine's columns are one reading of `e57af06`. Data:
[benchmarks/h100/lerobot.json](../benchmarks/h100/lerobot.json).

| LeRobot form | batch 1 | batch 4 | batch 8 | peak memory, host (GiB) |
|---|---|---|---|---|
| `dtype=bfloat16` | 460.3 / 443.1 → **4.3×** | 516.8 / 510.5 → **2.10×** | 767.8 / 767.6 → **1.77×** | 37.0 / 45.1 / 67.2 |
| `dtype=bfloat16`, `gradient_checkpointing` | 774.7 / 750.4 → 7.2× | 818.7 / 792.6 → 3.3× | 1162.5 / 1155.8 → 2.67× | 37.0 / 37.0 / 37.0 |
| `dtype=float32` (the config default; TF32 matmuls) | 461.0 → 4.4× | 722.9 → 2.95× | out of memory | 64.0 / 70.6 / — |
| `dtype=float32`, `use_amp` (bf16 autocast) | 479.6 → 4.5× | 577.3 → 2.36× | out of memory | 64.1 / 66.8 / — |
| `dtype=bfloat16`, `compile_model` (max-autotune) | 229.4 → 2.17× | 397.2 → 1.62× | 630.3 → 1.45× | 36.9 / 40.4 / 57.5 |
| **engine**, `openpi_bf16` + `foreach` | **105.9** | **245.1** | **434.0** | |

| form | batch 1 | batch 4 | batch 8 |
|---|---|---|---|
| LeRobot PEFT LoRA r 8 → engine, the same adapter | 227.8 / 220.0 → **35.2, 6.4×** | 251.3 / 250.8 → **78.8, 3.2×** | 414.1 / 412.6 → **140.9, 2.93×** |
| LeRobot `train_expert_only` → engine, `frozen=paligemma.` | 233.2 / 232.8 → 40.0, 5.8× | 262.1 / 260.7 → 83.4, 3.1× | 426.8 / 426.3 → 142.4, 3.0× |
| LeRobot `freeze_vision_encoder` → engine, `frozen=vision_tower` | 312.4 / 306.4 → 90.6, 3.4× | 375.3 / 374.8 → 209.2, 1.79× | 578.0 / 577.6 → 382.6, 1.51× |

The host's batch-1 steps carry this machine's CPU time, as in § 7.1; batch 8
is the closer reading. `torch.compile` took over 20 minutes per batch size on
this machine's 15 cores (not timed); its batch 4 and 8 were read in a second
run of that form alone. The engine's LoRA and expert-only steps are the forward plus
7 to 17 ms of backward (batch 1 / 8: forward 28.2 / 124.5, backward 6.9 /
16.7 ms for LoRA).

### 7.4 The data path

The feed of § 6 on this machine's 15 cores: a synthetic LeRobot v3 dataset
(30 episodes, 6000 frames, three 224×224 cameras, AV1 with a keyframe every
two frames), LeRobot's default decoder as installed here (`pyav`), batch 8.
These readings are of the engine of that day, whose step at batch 8 was
410 ms (19.5 samples/s); at `e57af06` it is 434 ms, **18.4 samples/s**, which
the hosts' feed and the cache hold as well. Data:
[benchmarks/h100/data_path.json](../benchmarks/h100/data_path.json).

| DataLoader workers | 0 | 4 | 8 |
|---|---|---|---|
| `LeRobotDataset`, samples/s | 6.1 | 23.8 | 24.8 |
| `CachedLeRobotDataset`, samples/s | 150.2 | 679.4 | 752.8 |

The cache was built in 9 s with 4 workers (542 frames/s per worker, 2.5 GiB)
and serves `LeRobotDataset`'s items bit for bit (`check_frame_cache.py`, 64
items). The hosts' feed tops out at 25 samples/s in this container, 1.4 times
what the full step consumes; the cache holds 750.

| batch 8 | step, median of 20 | max | samples/s end to end |
|---|---|---|---|
| engine alone, synthetic inputs | 408.8 ms | — | 19.6 |
| fed by the cached data path, GPU augmentation on, 8 workers | 413.2 ms | 424.3 ms | 19.3 |
| at 8 cores, 6 workers: alone | 410.3 ms | — | 19.5 |
| at 8 cores: fed by `LeRobotDataset` + LeRobot's CPU transforms | 415.8 ms | 429.2 ms | 19.2 |
| at 8 cores: fed by the cache | 418.6 ms | 428.5 ms | 19.1 |

The data path costs the full step 4 to 8 ms (1–2%) either way here: at 410 ms
per step the hosts' decode still keeps up. The partial forms' steps (140 ms
at batch 8, § 7.3) ask for 57 samples/s, more than the hosts' feed delivers in
this container; that combination was not read.

## 8. Method notes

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
- Rollouts and on-policy updates (the policy schedule: the same forward on
  the inference schedule, its width-invariance gates, and the loop next to
  the same loop over the host's model) are read in [POLICY.md](POLICY.md);
  logs `s235`, `s236` (2026-11-28; the first readings `s51`–`s68`), data
  `benchmarks/a800/policy.json`.
- Two-GPU data-parallel timings of the public form are not in this document
  yet; the production host's two-GPU receipts are private.
