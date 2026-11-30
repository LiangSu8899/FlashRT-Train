# Equivalence

"Correct" has exactly two meanings in this repository. Everything that claims
to be an optimization is accepted through one of them. The first is a check
with a yes or no answer. The second is an assessment against noise the
reference has itself, and it is read, not thresholded: the reasons, the method
and what counts as a defect are in [Tier 2](#tier-2-sigma-level).

## Tier 1: bitwise

Same device, same checkpoint, same batch, same noise: the loss and every
parameter gradient produced by the engine are identical, bit for bit, to the
host's eager step. This is the default for anything that only changes how the
same arithmetic is scheduled: fusion that keeps each rounding point, graph
capture, a rewritten gradient path, a different activation-saving plan,
skipping computation whose result is never read.

## Tier 2: sigma-level

Some optimizations change the accumulation order and nothing else: a GEMM over
a different number of rows, several cameras batched into one encoder pass, a
different attention kernel over the same scores. These cannot be bitwise. They
are accepted when the engine differs from the host no more than the host
differs from itself under a change that is numerically meaningless. Both sides
of that sentence are measured on the same batch:

- **Yardstick (1 sigma).** Perturb every nonzero element of the model's bf16
  inputs to the joint layers (prefix and suffix embeddings) by ±1 bf16 code
  (the smallest representable change, a random sign per element), and every
  joint layer's output by one code per channel with the same sign for every
  token; run the step and record the relative L2 change of the parameter
  gradients. This is the gradient change caused by a perturbation that is
  numerically meaningless. The layer outputs matter, and their perturbation
  is coherent across tokens for a reason: the residual stream of these models
  carries massive-activation channels (values in the hundreds, where one bf16
  code is 0.4%) whose per-layer increment is nearly the same for every token,
  so anything that rounds that increment differently (a kernel with another
  rounding point, an accumulation order that lands on the other side of a tie)
  shifts the whole channel at once, and the RMS normalizations that follow are
  dominated by those channels. A perturbation of the inputs alone is
  attenuated below their ulp before it reaches them, and a per-element random
  perturbation averages out of every sum over the sequence; both understate
  that sensitivity by an order of magnitude.
- **Host noise.** The reference run a second time with another accumulation
  order and nothing else changed: the same batch with every sample doubled
  (every parameter gradient and the mean loss are identical in exact
  arithmetic; the GEMM shapes, and so the kernels and reduction orders, are
  not). The gradient difference between the two reference runs is the host's
  own implementation noise, and sigma is the larger of it and the one-code
  sensitivity. Massive-activation channels make this measurement necessary:
  where their bf16 rounding differs between two implementations, sums that
  cancel (the gradient of the adaptive-norm condition is a sum of 37 terms ten
  times its own size) amplify a per-term difference of a tenth of a percent
  into a percent, and only another implementation of the same arithmetic shows
  that the host does the same.
  The step test uses the same yardstick for the step-1 update shape
  g / (|g| + eps) when `test_step_reference` is given the doubled-batch dump
  as its third argument. Biases of the late SigLIP layers need it: most of
  their gradient elements are noise around zero, and the sign flips between
  the two host runs exceed what the one-code perturbation moves; the engine's
  difference from the host sits inside the host's own.
- **The host one code away from itself.** The reference dump applies the same
  one-code perturbation to the host's own forward (`--perturb-seed N`, one dump
  per seed). Such a run is the reference implementation under a perturbation
  that is not an error by construction, so what it does against the
  unperturbed reference is the control for every number below: the host's
  sensitivity measured on the host, independent of the engine, with as many
  independent draws as wanted. That the two implementations are equally
  sensitive (a one-code perturbation moves the host's gradients about as far
  as the engine's) is itself one of the readings below, and it is what makes
  the host's draws a fair scale for the engine.
- **Why there is no threshold.** One sigma is a noise magnitude, not a bound,
  and neither is any multiple of one measured draw. The distance between two
  runs of a bf16 backward is itself a draw from a heavy-tailed distribution,
  and a step has about 800 parameters, so a rule of the form "every parameter
  within c sigma" asks the largest of 800 ratios of two draws to stay below c.
  The reference does not pass that rule against itself, and this can be
  checked on any host: take a one-code draw of it, and count, with sigma as
  the tests measure it and c = 2 (plus 1e-2), the well-conditioned parameters
  beyond the bound against the unperturbed reference. Where we have measured
  it, the count is nonzero on most batches and usually larger than the
  engine's on the same batch. More draws in the yardstick lower the count
  without making it a bound: a held-out draw still lands beyond it now and
  then. A fixed threshold therefore reports the bf16 arithmetic of training
  itself as an error, and making it tighter or looser only changes how often.
  The tests print the 2-sigma counts because they are a useful scale; they do
  not fail on them.
- **Reading a comparison.** `test_backward_reference` (gradients) and
  `test_step_reference` (step-1 update, total norm, step-2 loss) measure: per
  parameter, the engine-vs-host distance next to the engine's own yardsticks
  (`FRT_TRAIN_GATE_CSV=<path>` writes every row), and a sigma report over all
  parameters with no exemption. `tools/sigma_assess.py` puts the host's dumps
  next to them (the reference, its doubled-batch run, its one-code draws) and
  prints four readings:
  1. *Population.* The distribution of distance / sigma over all parameters,
     for the engine and for each host draw (a draw is read with the yardsticks
     that leave it out, and the engine is counted again under the same ones).
     The engine's median is expected to be no larger than a host draw's. An
     engine population beyond the host's own is not accumulation-order noise.
  2. *Tail.* How many well-conditioned parameters (yardstick below 0.5) lie
     beyond 2 sigma + 1e-2, for the engine and for each host draw. The engine
     is expected to leave no more than the host leaves against itself.
  3. *Leads.* The engine's parameters beyond 2 sigma + 1e-2 under all
     yardsticks, each with the largest ratio the host's own draws reach at the
     same parameter. A lead is a place to look, not an error. What to look at:
     whether it comes back on other batches (noise does not return to the same
     parameter; `--summary` lists the ones that do), which side is nearer the
     fp32 gradient (the whole module run in fp32 is what both bf16
     implementations approximate; `FRT_TRAIN_SAVE_GRADS=<dir>` writes the
     engine's gradients for that comparison), and whether it survives an
     identical upstream (`FRT_TRAIN_INJECT_HOST_GRADS=<prefix>` gives the
     engine the host's activation gradients at a boundary, so that what is
     left is the arithmetic below it).
  4. *Scale.* The engine-vs-host distance in units of the host's own one-code
     move, and the gradient norms per parameter group next to the host
     draws': a systematic difference shows as a norm ratio that leans one way
     on every batch.
- **What is inherent and what is a defect.** These belong to bf16 training
  and are present between two runs of the host: parameters whose gradient is
  noise around zero (attention key biases, to which the softmax is invariant;
  listed as noise-dominated); the step-1 update g / (|g| + eps), which is
  close to a sign function and moves by order one wherever a gradient element
  is noise; batches on which the gradient reaching the vision tower is mostly
  noise in both implementations (a one-code perturbation moves it by a large
  fraction of its size there, host and engine alike); scalars such as the total norm or the
  step-2 loss, where one draw of a yardstick lands near zero as often as
  anywhere; parameters where the host is itself far from the fp32 gradient,
  so that an engine nearer to it shows as a difference. These are signatures
  of a defect and are what an assessment looks for: an engine population
  beyond the host's own draws; the same parameter or parameter group beyond
  on batch after batch; a cosine that collapses on a well-conditioned
  parameter; a gradient norm that leans the same way everywhere; a difference
  that stays when the upstream is made identical; an engine further from the
  fp32 gradient than the host on every batch.
- **What the tests fail on.** A mask, position, learning rate, dtype, size or
  optimizer state that differs, or a parameter missing from the graph: these
  are exact. And a few tripwires, placed beyond where the reference's own
  one-code draws have been seen to land: the median distance over all
  parameters beyond 4 sigma; a well-conditioned gradient beyond
  8 sigma + 1e-2 and off by more than half its own size, on a batch where at
  least half of the parameters are well-conditioned (on a noise-dominated
  batch the test prints a note instead: there one host draw can move a single
  gradient by several times its size); the same for the update of a parameter
  of at least 1024 elements (the update is close to a sign vector, and a few
  flipped signs of near-zero elements move a small bias by its own size
  between two host runs); a forward boundary or the per-element loss beyond
  8 sigma; a scalar (total norm, mean loss) off by its own size. Everything
  noise-relative below that is printed as a reading, `[within]` or `[beyond]`
  2 sigma, and counted in the last line; a nonzero count means "read these
  against the host's draws", not "failed". A tripwire is not a definition of
  correct either. One that fires is read the same way as any lead. One that
  stays silent proves little: an error of half a gradient's size can sit a
  few sigma out, inside the host's own draws, and no single run stops on it.
  The constants are not universal either: before relying on them for another
  host, model or checkpoint, put that host's own draws through the same
  conditions. A zero exit code is not the assessment.
- **More than one batch.** A single batch is never an assessment: the
  recurrence of a lead is one of the readings, and the noise of one batch
  says little about the next (the sensitivity of the vision tower's gradients
  can differ by an order of magnitude between batches of one checkpoint). Use
  several batches, real ones where they exist, and at least two host draws
  per batch.
- **The forward's sanity floor.** The forward test also asks every boundary
  for a cosine of at least 0.995 against the host. On a real batch the deep
  prefix stream of a trained checkpoint can be so ill-conditioned that the
  host's own two runs differ there by a cosine under that floor, while the
  engine's rel-L2 at the same boundaries stays below the network's own
  one-code sensitivity. The floor is therefore a sanity check, not a verdict:
  a boundary under it fails only when it is beyond 8 sigma too (or when no
  perturbation run exists to measure one).
- The yardstick is measured again for every model, checkpoint and batch. It is
  not a constant.
- **Image history.** The space-time tower's temporal attention runs the same
  kernels as the spatial one (bf16 scores, the scaled bf16 score rounded as the
  host rounds it, fp32 softmax rounded to bf16, bf16 mixing) over sequences of
  `frames` keys per token position and head, batched through the same GEMM as
  the spatial attention's, so it is Tier 2 by the same yardstick; the temporal
  embedding is computed in fp32 exactly as the host computes it and added to
  the bf16 stream at the same point; the frames the host slices off after the
  drop layer contribute a zero gradient there, as in the host.

## Precision profiles

A host's step is not "bf16" or "fp32": it is a declared set of precision
points, and the engine reproduces that set, not an approximation of it. The
profile of a host names, for every parameter, the dtype it is held and updated
in; for every operation, the dtype of its inputs, its accumulation and its
output; and every cast between them. Two hosts of the same model can differ
only in their profiles (one keeps its norm weights and its adaptive-norm dense
layers in fp32 and runs the patch embedding on fp32 pixels before one cast to
bf16; another trains every parameter in bf16 under autocast), and each is a
separate profile the engine implements and gates separately. The optimizer
belongs to the profile too: `torch.optim.AdamW` rounds differently in its
fused and in its default (foreach) implementation, and a clip over
mixed-dtype gradients computes its total norm in fp32 while an all-bf16 clip
computes it in bf16.

The engine implements four profiles of the pi05 step
(`native/models/pi05/profiles.h`), selected by `Config::profile`
(`FRT_TRAIN_PROFILE` in the tests and benchmarks):

| profile | parameters | linears and the patch convolution | residual streams | gradients, optimizer |
|---|---|---|---|---|
| `openpi_bf16` | bf16 backbone; norm weights, adaptive-norm dense layers, patch and position embeddings and the policy-level projections fp32 | in the weight's dtype | bf16 | in the parameter's dtype; mixed-dtype clip in fp32 |
| `all_bf16` | every parameter bf16 | bf16 | bf16 | bf16; clip in bf16 |
| `openpi_jax` | as `openpi_bf16` (openpi's JAX trainer holds every parameter in fp32 and casts the backbone to bf16 at use; what it computes in fp32 is what the PyTorch host keeps in fp32) | in the weight's dtype, except the adaptive-norm dense layers, which compute in bf16 from bf16 copies of their weights and a bf16 cast of the condition (`nn.Dense(dtype=bfloat16)`) | bf16 | the host form pairs it with `fused_fp32_master` (fp32 masters and moments for every parameter) and fp32 attention scores (`attention_logits=fp32`) |
| `f32_autocast` | every parameter fp32 (an fp32 master trained under bf16 autocast) | bf16, from bf16 copies of the weights (shadows the optimizer refreshes after each step) and bf16 casts of the inputs | fp32 where the host's are (the vision tower and the language model: their embeddings are fp32 and norms and residual adds are not autocast); bf16 for the action expert (explicit casts) | fp32; a linear's weight gradient is the bf16 gradient of its copy, widened; clip and AdamW in fp32 |

The optimizer is declared separately (`AdamWConfig::impl`, `FRT_TRAIN_ADAMW`),
because a host can pair any of the above with a different update arithmetic:

| implementation | host | parameters and states |
|---|---|---|
| `foreach` | `torch.optim.AdamW` default (foreach) | in the parameter's dtype, every list op rounding to it |
| `fused_bf16` | `torch.optim.AdamW(fused=True)` on bf16 parameters | bf16 parameters and moments, one fp32 pass per element |
| `fused_fp32_master` | DeepSpeed ZeRO (stages 1 and 2) over a bf16 module with `fused=True` AdamW; openpi's JAX trainer (optax AdamW on fp32 parameters, bf16 compute) | bf16 parameters, fp32 master copies and fp32 moments; the bf16 gradient is widened, the fused fp32 math runs on the master, the parameter is the master rounded to bf16. Under a mixed profile (`openpi_bf16`) the fp32 parameters are their own masters, updated in place with the same math |

Clipping belongs to the host too: `max_grad_norm <= 0` declares a host that
does not clip (DeepSpeed clips only when its config says so; a host that calls
Accelerate's `clip_grad_norm_` under DeepSpeed gets a no-op), and the total norm
is still computed and reported.

The three switches below (`gemm_algo`, `mlp_gate_up`, `key_pitch`) are fields
of `frt_trainer_config` / arguments of the Python `Trainer`; left unset, the
environment variable of the same name decides, else the default.

The GEMM algorithm is a switch of the same kind. By default every GEMM runs the
first algorithm cuBLASLt's heuristic ranks for its shape, which is what fixes
the engine's bitwise anchors. `FRT_TRAIN_GEMM_ALGO=autotune` (`Blas::set_autotune`)
makes the first call of each shape time the heuristic's ranked candidates (up
to eight, three launches each, on the call's own operands) and keep the
fastest. Different algorithms compute the same product with another fp32
accumulation order, exactly the perturbation the sigma yardstick's
algorithm-swap arm measures, so the result is Tier 2: the digests change and
the step is assessed at the sigma level. The choice is fixed for the
process once made (the same shape
always runs the same algorithm) but can differ between processes, since it
rests on timing. On an A800 at batch 8 the production-form step is 1.5–2%
faster with it; `FRT_TRAIN_GEMM_ALGO_LOG=1` prints every choice.

The language model's MLP runs its gate and up projections as one GEMM
(`FRT_TRAIN_MLP_GATE_UP=fused`, the default): the two weights are adjacent in
the parameter and gradient layouts, so they form one [2F, D] matrix. The
forward products are the same; the weight gradient is one GEMM over both; the
input gradient is one fp32 accumulation over 2F instead of two GEMMs
accumulated through a bf16 rounding, which the host's autograd also does its
own way (two matmuls and a bf16 add). Tier 2 by that last point: the digests
change and the step is assessed at the sigma level.
`FRT_TRAIN_MLP_GATE_UP=split` restores the two GEMMs and the earlier digests.
On an A800 the step is 1–1.5% faster fused.

The attention logits, probabilities and masks keep their rows on a pitch
rounded up to 8 keys (`FRT_TRAIN_KEY_PITCH=aligned`, the default; 1202 keys
become 1208). Nothing about the arithmetic of a row changes; cuBLASLt picks its
16-byte-aligned kernels for the backward's transposed reads of the
probabilities and their gradient (0.42 to 0.26 ms per GEMM at batch 8 on an
A800, 0.42 to 0.13 at batch 4), another accumulation order, so this too is
Tier 2: the digests change and the step is assessed at the sigma level.
`FRT_TRAIN_KEY_PITCH=packed` restores the packed
rows and their digests. The step is about 2% faster at batch 4 per GPU.
With one action block the forward's key extent stays the exact key count (the
padding keys of a sample cannot be read in place), and the backward's four
products of the language model's rows (dO V^T, P^T dO, dS K, dS^T Q) then run
cuBLASLt's unaligned kernels. `FRT_TRAIN_BACKWARD_KEYS=padded` (the cuda_sm90
default) copies a sample's keys and values into rows of the pitch with zero rows
behind and takes the four products over the pitch, dK and dV copied back: the
padding rows multiply exact zeros, but the products' algorithms are other ones,
so the gradients' bits change and the forward's do not (Tier 2: on an H100 within
the host's own perturbation, "The aligned arithmetic of `cuda_sm90`" below). `exact` restores the forward's extent and the earlier digests. On
an H100 at batch 8 P^T dO and dS^T Q go from 891 to 122 us each and dO V^T with
dS K from 658 to 271 us together: the step 470.4 -> 449.4 ms (1745.0 -> 1681.1 ms
at batch 32).

The joint attention's scores have two rounding points to choose from
(`FRT_TRAIN_ATTENTION_LOGITS`, `attention_logits`). `bf16`, the default, is
the host's eager attention: Q K^T stored in bf16, scaled in bf16, softmax in
fp32, probabilities in bf16; the engine is bitwise against that host. `fp32`
is the rounding point of the host's fused attention kernels
(`scaled_dot_product_attention`, flash or memory-efficient), which keep the
scores in fp32 up to the softmax and round only the probabilities: Q K^T is
stored unrounded (cuBLASLt with bf16 operands and an fp32 output, the same
kernels and accumulation) and scaled in fp32, the softmax reads it, and the
probabilities, their gradient and the score gradient stay bf16 as before.
Against an eager host it is Tier 2 (another realisation of the same scores);
against a host that runs SDPA it removes the one named rounding-point
difference between the two, which the fp32 adjudication of the method above
("Reading a comparison") can tell apart from realisation noise on several
batches. The digests change; a kept score matrix is twice the bytes, which the
activation plan accounts for. The kernels, including the softmax and its
backward, are shared with the bf16 path and instantiated on the score type.

Under `f32_autocast` an input gradient that reaches a cast returns through it:
the bf16 input gradient of a linear whose input was cast from an fp32 stream is
widened and summed in fp32, as autograd does, and the fp32 stream's norm
backward runs in fp32.

Two things a profile does not include:

- **Hardware approximations the host opts into.** TF32 (fp32 matmuls with
  10-bit mantissas on Ampere and later) is a per-product error of 2^-11 that
  depends on the kernel chosen; it cannot be reproduced bitwise by anyone,
  including the host on a different GPU. Reference dumps are taken with TF32
  off (`torch.set_float32_matmul_precision("highest")`, cuDNN TF32 off, after
  the model is built, because some hosts switch it on in their constructor),
  and the engine runs fp32 operations in true fp32. A host that trains with
  TF32 on sees the engine as more precise than itself, by about that much.
- **Accumulation order** inside a GEMM or a reduction, which the sigma
  yardstick above accounts for.

## The arithmetic of a native inference pipeline

A native inference pipeline owns its arithmetic ([POLICY.md](POLICY.md) § 6):
the same model, lowered with other rounding points and other formulas. For
the trainer to compute a rollout that such a pipeline served, operation by
operation and bit for bit, the step takes the pipeline's form of an operation
as a setting. Each is an arithmetic setting of the target's bundle
(`native/models/pi05/targets/<target>/bundle.h`), off by default: with every
one off the step is the host's, and its digests are unchanged. With one on,
the step is no longer bitwise against the host in that operation; the
engine's own gates (width invariance, rollout against the training forward,
the sampler graph) hold as before, and the kernels behind a setting are
checked against a host evaluation of the stated arithmetic
(`tests/native/kernels/test_inference_forms`).

- **Rotary tables** (`FRT_TRAIN_ROPE_TABLES=f64`; `bf16_freq`, the default,
  is the host's: frequencies rounded to bf16, the angle in fp32). The
  frequency and the angle are float64, the cosine and the sine are taken in
  float64 and rounded to bf16 once.
- **GeGLU** (`FRT_TRAIN_GEGLU=logistic`; `tanh`, the default, is the host's:
  the activation rounded to bf16, then the product). The activation is the
  tanh approximation written as a logistic, `x / (1 + exp(-2β x (1 + κ x²)))`,
  evaluated in fp32 with flush-to-zero and the device's approximate division,
  and the product with the up projection is rounded once
  (`kernels::geglu_logistic_bf16`). The backward differentiates that formula
  (`geglu_logistic_backward_bf16`), in the language model and the action
  expert alike. The approximate division is the pipeline's: a host does not
  reproduce that quotient bit for bit, so the kernel's test bounds it by a
  code and checks the cases a host does reproduce.
- **The action expert's gated residual** (`FRT_TRAIN_GATED_RESIDUAL=one`;
  `two`, the default, is the host's: the product `y * gate` rounded to bf16,
  then the sum). The product enters the sum unrounded and `x + y * gate` is
  rounded once (`kernels::gated_residual_fma_bf16`, and the same sum inside
  the policy schedule's fused boundary). The backward is unchanged: the
  derivative does not depend on where the forward rounds.
- **SigLIP's and the projector's biases** (`FRT_TRAIN_LINEAR_BIAS=rounded`;
  `epilogue`, the default, is the host's: the bias inside the product's fp32
  accumulation, one rounding, and a residual as `h + that`). The product is
  rounded to bf16 without its bias; a query, key or value projection, the
  MLP's first linear and the projector then add the bias and round again,
  and the two linears that close a residual add it as `(h + product) + bias`
  with one rounding (`kernels::add_rows_bias_bf16`). The MLP's
  pre-activation the backward reads is the biased one, as before, and the
  backward is unchanged (a bias's gradient is the sum of its output's). The
  setting covers the tower's spatial layers on bf16 streams; the frame
  attention of an image history keeps the epilogue.
- **The action projection** (`FRT_TRAIN_ACTION_IN=rounded`; `epilogue`, the
  default, is the host's: the bias inside the product's accumulation and one
  rounding into the expert's bf16 stream). The product of the actions and
  the weight is rounded to bf16, the bias is added in fp32 and the sum is
  rounded to bf16 again, in the layer's own dtype (fp32 under the openpi
  profiles). In an fp32 layer the product's operand is the state rounded to
  bf16 (the denoising state itself stays fp32), and the product is one fma
  chain over the fp32 weights in the columns' order
  (`kernels::linear_ordered_f32`, one lane), the same bits whatever the row
  count. The backward is unchanged in form; its weight gradient reads the
  rounded operand.
- **The normalizations**, a setting each: SigLIP's LayerNorm
  (`FRT_TRAIN_LAYER_NORM=tree`), the language model's RMS norm
  (`FRT_TRAIN_RMS_NORM=tree`) and the action expert's adaptive RMS norm
  (`FRT_TRAIN_ADA_NORM=tree`); `chunks`, the default, is the engine's own
  order (sums over fixed chunks combined in chunk order, a division and a
  square root rounded to nearest). In the tree form a row's sums are those
  of 256 lanes combined as a tree (`kernels::row_inv_rms_tree`,
  `row_mean_inv_std_tree`), the mean and the inverse deviation come from the
  device's approximate reciprocal and reciprocal square root with eps fused
  into the root's argument, and the applies are written as the fmas they
  are (`fma(inv * (x - mean), w, b)`, `fma(x * inv, 1 + scale, shift)`; the
  RMS norm's `x * inv * (1 + w)` is the same product in both forms, with
  `1 + w` in fp32). The epsilon stays the model's (1e-6). The adaptive norm
  that follows the action projection takes its lanes' elements four at a
  time, every other norm two at a time, as the pipeline's kernels do. The
  statistics the backward reads (mean, inverse deviation, inverse rms) are
  the forward's, and a row's result depends on its row alone. A host does
  not reproduce the two approximate instructions bit for bit: the kernels'
  test checks the sums' order and the applies bit for bit and bounds the two
  instructions. With the adaptive norm in this form the policy schedule's
  evaluations run call by call (the fused boundary computes the chunk
  order).
- **The time path** (`FRT_TRAIN_TIME_PATH=ordered`; `library`, the default,
  is the library's fp32 product, whose algorithm splits the inner dimension
  by the row count for these one-row-per-sample shapes). The time MLP's two
  linears and the adaptive norms' dense layers are sums of a stated order
  (`kernels::linear_ordered_f32`, the source in
  `native/kernels/shared_arith/linear.cuh`): 32 lanes, lane c the chain
  `p = fma(x[k], w[k], p)` from +0 over the columns `c, c + 32, ...`, the
  lanes added pairwise in index order (five levels), then the bias. A host
  evaluates it bit for bit and a row does not depend on its batch. The
  sinusoid is unchanged (a float64 phase rounded once to fp32), SiLU is
  unchanged (`x / (1 + exp(-x))` in fp32 with the device's exponential), and
  the modulation stays fp32 into the adaptive norm. The backward is
  unchanged: it reads the linears' inputs.
- **The action head** (`FRT_TRAIN_ACTION_TAIL=ordered`; `library`, the
  default, is the library's fp32 product with the bias in its epilogue). The
  fp32 projection of the final norm's bf16 rows to the velocity is that
  ordered sum over the unscaled fp32 weights. The Euler step
  `x + dt * v` (the product rounded, then the sum, in fp32) is the same
  instructions in both forms. The backward is unchanged.
- **The joint attention** (`FRT_TRAIN_JOINT_ATTENTION=stated`; `products`,
  the default, is the library's products around the masked softmax kernel).
  The language model's and the action expert's attention run on one kernel
  whose arithmetic is stated operation by operation
  (`native/kernels/shared_arith/attention.cuh`,
  `kernels::attention_stated_bf16`), so that a row's result depends on that
  row and on its sample's valid keys and values alone: not on the batch, the
  launch grid or what lies behind the valid keys. A sample's keys are
  compact: its valid prefix rows (present cameras, valid text) gathered in
  their order, then the action rows right behind them; the prefix rows see
  the first, the action rows both (`kernels::compact_keys_u8` takes the
  valid columns from the mask, `gather_rows_index` the rows;
  `tests/native/kernels/test_compact_keys.cpp`). Every query
  row is computed in its own row, so a sample with an absent camera gives,
  for every valid row, the bits of the same sample with that camera's
  tokens left out of the layout (`tests/native/pi05/test_absent_camera`,
  under one GEMM reference for both layouts). Per query row: the
  fp32 dot products with the keys by tensor-core products over the head
  dimension in ascending steps of 16 columns; `t = s * c` with
  `c = scale * log2 e`; `n` = `t` rounded to the nearest integer, `f = t - n`;
  `M` the maximum of `n` over the valid keys (exact); the weight
  `e = 2^f * 2^(n - M)` with `2^f` a stated fma chain (0 when `M - n > 64`);
  `w = bf16(e)`. The sums over the keys fall into segments of 128 keys (a
  constant of the definition): a segment's weight sum `l_j` is its chunks of
  32 keys in ascending order (a chunk's sum `(a0 + a1) + (a2 + a3)` over its
  four lanes), its products `A_j = sum(w v)` are tensor-core products over
  its ascending steps of 16 keys from +0, and `l` and `A` are the segments'
  `l_j` and `A_j` added in ascending order of the segment from +0; the
  output is `bf16(A / l)`, one division per output element. A launch can
  so spread a row's keys over the blocks of a cluster (each block a segment;
  the blocks exchange their maxima, then add the segments' partial results
  in the stated order through distributed shared memory) without changing a
  bit; which blocks take which segments is the launch's choice. Every fp32
  operation other than the tensor-core products is an IEEE instruction, so a
  host evaluates everything between the scores and the weights, the `l_j`
  and `l`, and the output from the kernel's `A_j`, bit for bit; the scores
  and the products it bounds (`tests/native/kernels/test_stated_attention.cpp`).
  Two changes
  against the form "probabilities rounded after normalizing": the weights are
  not divided by `l` before the products with the values (a third walk over
  the keys otherwise), and the exponential is the stated power of two, not
  the device library's. The backward is unchanged in form and reads the
  forward's probabilities: the kernel's `w` and `l` give `p = w / l` in fp32
  and its bf16 rounding in the step's key layout
  (`kernels::attention_probs_by_rank`: a prefix column holds the compact key
  of its rank, an absent camera's columns are zero), which
  `masked_softmax_backward_from_probs_bf16` and the products with the keys,
  queries and values take as before; the kernel's output is the same bits
  with and without that output. The backward's products run over the step's
  layout, so its gradients against the layout without the camera are an
  accumulation-order difference (Tier 2). SigLIP's attention is unchanged
  (the fused vision kernels).
- **The patch embedding** (`FRT_TRAIN_PATCH_EMBED=bf16`; `f32`, the default,
  is the host's: the product with its bias and the position in fp32, one
  rounding). The product runs in bf16 over the pixels and the fp32 weight
  rounded to bf16, a patch's elements with the channel last, and is rounded;
  then `(product + position) + bias` with the fp32 position and bias rounded
  to bf16, one rounding. The parameters stay the fp32 ones (the bf16
  operands are cast from their current values in every forward), and the
  backward is the host form's. The form's pixels are bf16: fp32 images (a
  host's training form) are rounded to bf16, to nearest even, before the
  product.

### The aligned arithmetic of `cuda_sm90`

`cuda_sm90`'s bundle turns every setting above on: on that class the
training step, the policy schedule and the sampler are the native inference
pipeline's arithmetic (its `train_isomorphic` mode), so a rollout served by
the pipeline is the one the trainer recomputes, and the step is trained on
the arithmetic it is served on. `cuda_sm80` keeps them off.

On an H100, given the same checkpoint, observation, prompt, noise and
schedule, every operation of the forward (SigLIP, the projector, the prefix,
the kept keys and values, the time conditioning, the action expert, the
output projection and the step) is the pipeline's to the bit, and so are a
ten-step rollout of eight observations, the stochastic sampler's actions and
its trace (every step's input and velocity), and the log-probabilities the
on-policy update computes from that trace.

Against the openpi PyTorch host (`tools/sigma_assess.py`, two batches, the
host's own one-code draws beside the engine; sigma as defined above):

| batch | gradients, engine median / p99 / max | host draws, median | step-1 update, engine median | host draws, median | leads |
|---|---|---|---|---|---|
| seed 1234, every setting off | 0.47 / 0.89 / 1.30 | 0.95 | 0.63 | 1.01 | 0 |
| seed 1234, the aligned arithmetic | 0.54 / 0.91 / 1.19 | 0.70 | 0.80 | 0.99 | 0 |
| seed 1234, the `cuda_sm90` default (the aligned arithmetic, the backward's keys padded) | 0.54 / 0.90 / 1.39 | 0.70 | 0.81 | 0.99 | 0 |
| seed 2025, every setting off | 0.46 / 0.84 / 1.50 | 0.93 | 0.74 | 1.01 | 0 |
| seed 2025, the aligned arithmetic | 0.35 / 0.83 / 1.23 | 0.68 | 0.79 | 0.99 | 0 |
| seed 2025, the `cuda_sm90` default (the aligned arithmetic, the backward's keys padded) | 0.35 / 0.80 / 1.17 | 0.69 | 0.79 | 0.99 | 0 |

The aligned arithmetic sits within the host's own perturbation, as the
host's arithmetic does: a step-level difference of the same class. The
backward's padded keys (`FRT_TRAIN_BACKWARD_KEYS`, above) change the
gradients' bits and not the forward's, so the rollout stays the pipeline's;
with them the step reads the same against the host.

The `openpi_jax` precision profile (the JAX host's arithmetic) keeps the
adaptive norms' dense layers in bf16; the ordered time path is defined over
fp32 parameters, so under that profile the bundle's default yields and the
time path is the library's (a line on stderr says so), and
`FRT_TRAIN_TIME_PATH=ordered` with it is refused. No inference pipeline
computes that profile, so there is no rollout to align it with.

## Partial-parameter forms

A host that freezes parameters (`requires_grad=False`) or trains a PEFT LoRA
adapter changes which gradients exist, not how the existing ones are formed:
the gradient of a trainable parameter is the same function of the batch
whether or not another parameter is frozen. The engine therefore reproduces a
frozen form by leaving work out, never by changing arithmetic: a frozen
parameter's gradient is not formed (it stays `None` in the host), and a region
whose parameters and inputs are all frozen is not walked. Two checks apply:

- **Against the full step (Tier 1).** The trainable parameters' gradients of
  the frozen form against the engine's own full step on the same batch, bit
  for bit (`test_partial_forms`). The one place where the frozen form runs a
  GEMM over fewer rows is the attention backward of a joint layer whose VLM
  half is frozen (the action tokens' query rows alone); a difference there is
  an accumulation-order difference, read at one code.
- **Against the host (Tier 1 / 2 as for the full step).** The host's dump of
  the same form (`tools/hosts/openpi/dump_reference_openpi.py --freeze ... | --lora`): m1,
  m2 over the trainable parameters, m3 with the clip norm over the trainable
  gradients only (as `clip_grad_norm_` skips `None`), and the LoRA factors
  under their own names (`<linear>.lora_A.weight`, `.lora_B.weight`, fp32,
  the PEFT arithmetic in fp32 with the sum rounded to the base output's dtype).

## Width invariance and the policy schedule

A rollout and an on-policy update compute the same function of the same
weights: the velocity of a sample at some (x, t). The update divides the
probability it recomputes for a rolled-out transition by the probability the
rollout sampled it with, so the two must be the same number, and they are the
same number only if a sample's result does not depend on the batch it is
computed in. cuBLASLt's own first choice of algorithm changes with a GEMM's
row count (tile, split-K), and with it the fp32 accumulation order of every
row: a sample alone and the same sample in a batch of eight differ in every
element, in the host and in the engine alike
(`tools/hosts/openpi/rollout_mismatch_openpi.py`, `tests/native/pi05/test_width_invariance
--heuristic`). Three statements replace that, all Tier 1:

- **Width (Tier 1).** With `gemm_algo = "invariant"` every row-wise product
  (a linear, a product whose first operand is not transposed) runs one
  algorithm per operator, whatever the call's own row count and batch: the
  one the heuristic picks at a reference (a linear's rows per sample times
  `gemm_reference_width` samples, 8 by default; one fixed layout for the
  attention products). A call the reference algorithm cannot run is an
  error, never a fallback. Any reference gives width-invariant bits; two
  references are two sets of algorithms and so two arithmetics, and a
  rollout and its trainer must share one. One algorithm computes a row the
  same way in any GEMM (`probe_row_invariance`: every linear and attention
  shape of the step, 1 to 32 samples, first and last position). The other
  kernels of the forward reduce in a fixed order per row. So a sample's
  prefix embeddings, residual streams and velocity are the same bits alone
  and in batches of other sizes and orders (`test_width_invariance`,
  `test_policy_rollout` "width"). The backward's sums over rows (weight
  gradients) are a batch's by nature and keep the per-shape choice.
- **Schedule (Tier 1).** The policy schedule (`Step::policy_prefix`,
  `policy_velocity`) is the training forward split along its rows: the
  language model's half of every joint layer over the prefix rows once per
  observation, the keys and values kept; the action expert's half over the
  action rows per evaluation against them. Each half issues the calls
  `joint_layer` issues for its rows on the same operand layouts, so its
  velocity is the action head's output of the training forward at the same x
  and t, bit for bit (`test_policy_rollout` "schedule").
- **Replay and update (Tier 1).** A rollout's transitions recomputed in
  shuffled minibatches of another size, through the policy schedule or
  through the training forward, give the rollout's velocities bit for bit
  ("replay"): the ratio of a transition's probability before any update is
  exactly 1. The update's backward against a kept prefix (a taped evaluation
  laid out as the training forward's state, then the step's own backward on
  its frozen-prefix path) gives the gradients of the training step's backward,
  bit for bit ("update"), through a prefix record exported at another width
  and order.

Against the host the policy schedule is read like the training forward (Tier
2): the engine's velocity at a host rollout's (x, t) next to the host's own
difference between two batch widths and between its two schedules
(`tools/hosts/openpi/rollout_mismatch_openpi.py --engine`).

The statements hold for one device model and one cuBLAS release (the
reference algorithm is the heuristic's deterministic answer for a fixed
shape), for the plain tower without a soft prompt, bf16 streams and the full
text layout (cutting padded text columns changes the key extent of the
attention products, another accumulation order). Their cost is that a small
batch runs an algorithm chosen for a wider one. The numbers are in
[POLICY.md](POLICY.md).

## Voting

On hardware known to return occasional wrong results from otherwise
deterministic kernels, a single comparison can blame the engine for a platform
fault. Such targets declare a vote count. Each arm of a gate runs that many
times; the result most runs agree on bit for bit is the arm's result. If no
majority exists, the gate reports "no majority" and fails; it does not pick a
run.

## Determinism gate

Before any comparison, the reference itself runs twice on the same batch and
must be bitwise identical. If it is not, the environment is not deterministic
and no comparison made in it is a verdict.

## Cross-device profile gate

Training and deployment usually run on different hardware, and a deployment
target may use a different precision profile (FP16 activations, FP8 or FP4
GEMMs). Bitwise identity across devices is not possible and is not claimed.
The cross-device gate runs the same checkpoint and batch through the training
step's forward on the training device and through the deployment pipeline on
the deployment device, under the same declared precision profile, and reports
the per-operation difference in sigma units and the end-to-end action error.
This gate is the certificate that ships with a checkpoint for a target.

## Timing

Speed is measured only from same-window, interleaved A/B runs: A, B, A, B on
the same device within minutes, discarding warm-up steps, reporting the median
per arm and the ratio. Absolute step times from different windows are never
compared. On shared machines the gate records what else was on the device.

The repository also reports **execution efficiency**: the fraction of a step's
device time spent in GEMM and attention kernels, from a profiler trace. The
remainder is elementwise work, launch gaps, host synchronization and
communication; the engine's goal is to drive it towards zero.

## Tools

The reference tests are in `tests/native/` (`test_forward_reference`,
`test_backward_reference`, `test_step_reference`), the host side in `tools/`:
`dump_reference_openpi.py` writes the reference of a host step, its
doubled-batch run (`--duplicate-batch`) and its one-code draws
(`--perturb-seed N`); `sigma_assess.py` reads a test's rows against them.
All run from the command line, so that any claim about this engine, or about
another training accelerator, can be checked with the same instrument.

`dump_reference_openpi_jax.py` writes the same layout for openpi's JAX
implementation of the model (the same checkpoint; the PyTorch dump's inputs
with `--inputs`; the doubled batch with `--duplicate-batch`), so the three
tests read a JAX reference unchanged. Its conventions: f32 matmuls at
`highest` precision (the reference arithmetic, under which the JAX step is
bit-reproducible); gradients and updated parameters in the PyTorch host's
dtypes, the fp32 values the JAX host actually holds in `master_step1`; the
parameters the loss does not reach left out, as PyTorch leaves their `.grad`
None. What that host's readings mean, and what is not yet assessed against it
(its one-code draws; its fp32-master optimizer against the openpi profile's
direct bf16 update), is in [BENCHMARKS.md](BENCHMARKS.md) § 4.1.

An assessment of one batch on the public path, with openpi installed and the
public π0.5 base checkpoint converted to safetensors (see the header of
`tools/hosts/openpi/dump_reference_openpi.py`):

```bash
# the host: reference, doubled batch, one-code draws
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint pi05_base/model.safetensors --out ref --batch 1
python tools/hosts/openpi/dump_reference_openpi.py --checkpoint pi05_base/model.safetensors --out ref_dup --batch 1 --duplicate-batch
for s in 1 2; do
  python tools/hosts/openpi/dump_reference_openpi.py --checkpoint pi05_base/model.safetensors --out ref_hp$s --batch 1 --perturb-seed $s
done

# the engine: the measurements, every row written out
build/tests/test_forward_reference pi05_base/model.safetensors ref
FRT_TRAIN_GATE_CSV=m2.csv build/tests/test_backward_reference pi05_base/model.safetensors ref ref_dup
FRT_TRAIN_GATE_CSV=m3.csv build/tests/test_step_reference pi05_base/model.safetensors ref ref_dup

# the reading
python tools/sigma_assess.py --reference ref --host-pair ref_dup --host-draw ref_hp1 --host-draw ref_hp2 \
  --gradients-csv m2.csv --update-csv m3.csv --label "seed 1234" --json seed1234.json --cache cache
python tools/sigma_assess.py --summary seed1234.json seed4321.json
```

`--seed N` selects another synthetic batch. A dump holds every parameter
after the step, so it is as large as a few copies of the checkpoint.

Following a lead: for the fp32 adjudication, run the host module in fp32 on
the dumped inputs and compare its gradients with the reference dump's and
with the engine's (`FRT_TRAIN_SAVE_GRADS=<dir>` writes them); for an identical
upstream, set `FRT_TRAIN_INJECT_HOST_GRADS=<prefix>` to the name prefix of the
activation gradients in the reference dump (`grad.image_features`).

Reference measurements for the public path are not part of this document;
they will be published separately.
