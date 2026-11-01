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

- **Yardstick (1 sigma).** Perturb every nonzero element of the prefix
  embeddings by ±1 bf16 code (the smallest representable change), run the
  reference step, and record the relative L2 change of the parameter
  gradients. This is the gradient change caused by a perturbation that is
  numerically meaningless.
- **Acceptance.** Gradient rel-L2 between the engine and the reference
  ≤ 1 sigma on every batch tested. More than one batch is required; a single
  batch is never a verdict.
- The yardstick is measured again for every model, checkpoint and batch. It is
  not a constant.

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
