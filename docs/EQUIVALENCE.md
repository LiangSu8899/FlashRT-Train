# Equivalence contract

"Correct" has exactly two meanings in this repository. Everything that claims
to be an optimization is accepted through one of them.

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
are accepted when the gradient difference is below a noise yardstick measured
on the same batch:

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
  The step gate uses the same yardstick for the step-1 update shape
  g / (|g| + eps) when `test_step_reference` is given the doubled-batch dump
  as its third argument. Biases of the late SigLIP layers need it: most of
  their gradient elements are noise around zero, and the sign flips between
  the two host runs (update rel-L2 0.32 for layer 24's fc1 bias) exceed what
  the one-code perturbation moves (0.13); the engine's difference from the
  host (0.29) sits inside the host's own.
- **Acceptance.** One sigma is a noise magnitude, not a bound: two runs of
  the reference on the same batch, which differ in accumulation order and
  nothing else, already leave about one parameter in a hundred beyond it, so
  a threshold of 1 sigma on every parameter would reject the reference's own
  second run. The gates (`test_backward_reference` for the gradients,
  `test_step_reference` for the step-1 update) hold every well-conditioned
  parameter (yardstick below 0.5) to a rel-L2 of at most 2 sigma + 1e-2
  against the reference; a parameter whose yardstick is 0.5 or more is
  noise-dominated (its gradient is noise around zero), listed and not gated.
  Beside the verdict they print a sigma report over every parameter, with no
  exemption: the distribution of the engine-vs-reference difference in sigma
  units, how many parameters lie beyond 1 sigma, beyond 2 sigma and beyond
  2 sigma + 1e-2, and as the control how many lie beyond 1 sigma between the
  reference's own two runs (`FRT_TRAIN_GATE_CSV=<path>` writes every
  parameter's row). The reading: nothing beyond 2 sigma, and for the gradients
  a count beyond 1 sigma that is not above the control's. More than one batch
  is required; a single batch is never a verdict. A reference report closes
  this document.
- **The forward's sanity floor.** The forward gate also asks every boundary
  for a cosine of at least 0.995 against the host. On a real batch the deep
  prefix stream of a trained checkpoint is so ill-conditioned that the host's
  own two runs differ there by a cosine of 0.994 at the last layer, and the
  engine's boundary at the layer before sits at 0.9949 while its rel-L2 (0.10)
  is below the network's own one-code sensitivity (0.16). The floor is
  therefore a sanity check, not a verdict: a boundary under it fails only when
  its sigma gate fails too (or when no perturbation run exists to measure one).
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

The engine implements three profiles of the pi05 step, selected by
`Config::profile` (`FRT_TRAIN_PROFILE` in the tests and benchmarks):

| profile | parameters | linears and the patch convolution | residual streams | gradients, optimizer |
|---|---|---|---|---|
| `openpi_bf16` | bf16 backbone; norm weights, adaptive-norm dense layers, patch and position embeddings and the policy-level projections fp32 | in the weight's dtype | bf16 | in the parameter's dtype; mixed-dtype clip in fp32 |
| `all_bf16` | every parameter bf16 | bf16 | bf16 | bf16; clip in bf16 |
| `f32_autocast` | every parameter fp32 (an fp32 master trained under bf16 autocast) | bf16, from bf16 copies of the weights (shadows the optimizer refreshes after each step) and bf16 casts of the inputs | fp32 where the host's are (the vision tower and the language model: their embeddings are fp32 and norms and residual adds are not autocast); bf16 for the action expert (explicit casts) | fp32; a linear's weight gradient is the bf16 gradient of its copy, widened; clip and AdamW in fp32 |

The optimizer is declared separately (`AdamWConfig::impl`, `FRT_TRAIN_ADAMW`),
because a host can pair any of the above with a different update arithmetic:

| implementation | host | parameters and states |
|---|---|---|
| `foreach` | `torch.optim.AdamW` default (foreach) | in the parameter's dtype, every list op rounding to it |
| `fused_bf16` | `torch.optim.AdamW(fused=True)` on bf16 parameters | bf16 parameters and moments, one fp32 pass per element |
| `fused_fp32_master` | DeepSpeed ZeRO (stages 1 and 2) over a bf16 module with `fused=True` AdamW | bf16 parameters, fp32 master copies and fp32 moments; the bf16 gradient is widened, the fused fp32 math runs on the master, the parameter is the master rounded to bf16 |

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
algorithm-swap arm measures, so the result is Tier 2: the digests change, the
gates hold (production form, DeepSpeed dump: the backward gate 0 failures of
804, well-conditioned engine/noise ratio median 0.58, p90 0.74, against 0.52
and 0.80 with the heuristic; the step gate's bf16 parameters identical to the
host's in 99.9985% of elements against 99.9989%). The choice is fixed for the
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
change, the gates hold (production form: backward gate 0 failures of 804,
well-conditioned ratio median 0.52, p90 0.79; step gate bf16 parameters
identical in 99.9989% of elements, the same fraction as with the two GEMMs).
`FRT_TRAIN_MLP_GATE_UP=split` restores the two GEMMs and the earlier digests.
On an A800 the step is 1–1.5% faster fused.

The attention logits, probabilities and masks keep their rows on a pitch
rounded up to 8 keys (`FRT_TRAIN_KEY_PITCH=aligned`, the default; 1202 keys
become 1208). Nothing about the arithmetic of a row changes; cuBLASLt picks its
16-byte-aligned kernels for the backward's transposed reads of the
probabilities and their gradient (0.42 to 0.26 ms per GEMM at batch 8 on an
A800, 0.42 to 0.13 at batch 4), another accumulation order, so this too is
Tier 2: the digests change, the gates hold with the same margins (backward 0
failures of 804, well-conditioned ratio median 0.52; step parameters identical
in 99.9989% of elements). `FRT_TRAIN_KEY_PITCH=packed` restores the packed
rows and their digests. The step is about 2% faster at batch 4 per GPU.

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

The gates live in `flashrt_train/gates/` and are runnable from the command
line, so that any claim about this engine, or about another training
accelerator, can be checked with the same instrument.

## Reference: a sigma report

What the gates print for one step, as a scale for reading other reports. A
fine-tuned checkpoint in a production training form (bf16 module, fp32 master
copies, fused AdamW, no clipping), 804 parameters, the engine against the
host's step; sigma is the largest of the one-code perturbation, the GEMM
algorithm swap and the host's own two runs of the batch (the step-1 update has
no algorithm-swap arm).

| | real batch | synthetic batch |
|---|---|---|
| Gradients, engine-vs-host / sigma: median, p99, max | 0.53, 0.95, 1.64 | 0.41, 0.88, 1.61 |
| beyond 2 sigma | 0 of 804 | 0 of 804 |
| beyond 1 sigma | 6 of 804 | 5 of 804 |
| control, the host's two runs beyond 1 sigma | 8 of 804 | 5 of 804 |
| engine-vs-host over host-vs-host, median | 1.12 | 1.28 |
| Step-1 update, engine-vs-host / sigma: median, p99, max | 0.77, 1.05, 1.26 | 0.74, 1.02, 1.29 |
| beyond 2 sigma | 0 of 804 | 0 of 804 |
| beyond 1 sigma | 25 of 804 | 14 of 804 |
| control, the host's two runs beyond 1 sigma | 9 of 804 | 13 of 804 |

Every parameter is within 2 sigma. For the gradients the count beyond 1 sigma
is not above the host's own, and the engine differs from the host by 1.1 to
1.3 times what the host's two runs differ by at the median: the size of an
accumulation-order change. The step-1 update g / (|g| + eps) is close to a
sign function, so gradient elements that are noise around zero move it by
order one; its distribution sits nearer to one sigma, and on the real batch
more parameters cross it than between the host's two runs (25 against 9), all
of them below 1.3 sigma. The host's two runs differ by one change of
accumulation order, the engine differs from the host in every kernel. The
1-sigma counts are reported, not gated.
