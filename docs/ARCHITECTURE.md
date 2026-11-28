# Architecture

FlashRT-Train mirrors FlashRT. FlashRT executes a model's inference as a
native, statically scheduled pipeline per `(model, hardware)` target and proves
it against the reference. FlashRT-Train does the same for the training step.

## The problem it solves

Training code for robot policies and world models is research code run as
production. Measured on a production π0.5 training step, more than half of the
wall time is structural waste rather than slow kernels: host synchronization
inside the step, padding computed and attended over, the same encoder run once
per camera, dead computation in the last prefix layer, elementwise kernels
round-tripping memory between every GEMM, and a serial gradient path. Framework
level tooling (sharding strategies, graph compilers, per-operator fused kernels)
does not remove this class of waste because it does not know the model's
structure. A per-model native pipeline does.

The training step differs from inference in four ways, and the design accounts
for each: the engine owns gradients and optimizer state as well as weights;
multi-GPU reduction is part of the step; checkpoints must remain in the host's
format; and the backward needs the forward's intermediates, so what to keep and
what to recompute is an explicit plan.

## Layers

```
host framework      PyTorch · JAX · none                     model definition, data, loop, checkpoint
───────────────────────────────────────────────────────────────────────────────────────────────────
hosts               flashrt_train/hosts/<host>/              adapters and the production-form probe
native pipelines    flashrt_train/rl/ · flashrt_train/lm/rl/ the repository's own loops, over the bindings
runtime · apps      native/runtime/ · apps/train_<model>/    framework-free execution of the same step
───────────────────────────────────────────────────────────────────────────────────────────────────
C ABI               native/api/                              create · step · parameters in / out
───────────────────────────────────────────────────────────────────────────────────────────────────
semantic contract   native/models/<model>/                   operation sequence, values, aliasing,
                                                             saved-tensor plan, objective interface
precision profiles  native/models/<model>/profiles.h         dtype per parameter, cast points, optimizer
target bundle       native/models/<model>/targets/<target>/  what a card class decides for the model
target              native/targets/<target>/                 what the shared machinery takes from the class
core                native/core/                             arena, streams, graph capture, BLAS,
                                                             collectives, optimizer, safetensors
kernels             native/kernels/                          forward, backward, optimizer, collectives
```

The layers are roles. Where each sits in the tree, what a directory may and
may not hold and which test accepts it, is [LAYOUT.md](LAYOUT.md); the layers
that have no directory of their own yet are rows of [ROADMAP.md](ROADMAP.md).

### Semantic contract

One per model. It enumerates the operations of a training step, the values
flowing between them, which outputs alias which inputs, which tensors the
backward needs, and the objective interface (how the loss and its gradient at
the model output are formed). The contract is target-independent and carries
the reference implementation the gates compare against.

Shapes that vary between hosts of the same model (text length, action
dimension, number of cameras, number of flow-matching samples per step) are
parameters of the contract, read from the checkpoint and the host configuration.
So is the host's precision profile (see
[EQUIVALENCE.md](EQUIVALENCE.md#precision-profiles)): which parameters it
holds in fp32 inside a bf16 model, where it casts, and which optimizer
implementation it runs. The contract carries each supported profile as data
(a dtype per parameter name, the cast points); the step dispatches on the
dtype each parameter was loaded in.

### Target bundles

One per `(model, training hardware)`. A bundle states what that hardware
decides for the model: which fused form of a computation runs, the shapes its
products are called at, the reference its pinned GEMM algorithms are picked
at. Bundles are free to differ: an sm80 bundle and an sm90 bundle may pick
different forms and different GEMM algorithms. What a bundle may not do is
change the contract's numerics beyond accumulation order, and every bundle
passes the same checks. Today a bundle is a header of defaults
(`native/models/<model>/targets/<target>/bundle.h`), each marked as
arithmetic or as speed only, read by the model's sources; binding operations
to target-specialized kernels joins it with the first kernel written for one
class.

### Core

Model-agnostic machinery: the device arena and its marks, pinned staging,
CUDA/HIP graph capture of a step, BLAS handles with pinned algorithms,
collectives for the gradient path, the optimizer kernels, safetensors I/O.

### Targets

A target is a training hardware class. Its directory holds what the
model-agnostic machinery takes from the class: today the reference shapes of
the pinned GEMM algorithms, and the list of kernels whose launch reads the
device (their block shapes follow its multiprocessor count and shared
memory). The conventions a platform's own framework imposes (how it reduces,
how it rounds, a vote count where its kernels are known to return occasional
wrong results) belong here as well when a target needs them. Bundles build on
it; shared code reads its values and never branches on its name.

### Same-source kernels with FlashRT

The design has the forward kernels as the same source files as FlashRT's
inference kernels, imported by commit and checked by hash. This is not code
reuse for its own sake: it is what makes the training step's forward bitwise
with the inference pipeline on the same target, so that a checkpoint trained
here and deployed there has one arithmetic, and the cross-device gate in
[EQUIVALENCE.md](EQUIVALENCE.md) measures only the declared precision
difference between training and deployment profiles. The backward kernels,
the optimizer and the collectives are training-only. It is not built: the
kernels in `native/kernels/` are this repository's own, and the import with
its manifest is a row of [ROADMAP.md](ROADMAP.md) (M2.5, M7). What holds today
is the policy schedule: a rollout and its update on one arithmetic inside
this engine ([POLICY.md](POLICY.md)).

### Training and inference on one architecture

A training target and a deployment target on the same hardware class (an
H100 training step and an H100 inference pipeline, say) share the bundle's
kernel sources and differ only in the precision profile. The training step
can emulate the deployment profile (FP8 or NVFP4 GEMMs, the deployed
attention rounding point) and the cross-device gate certifies the pair. The
reverse direction, on-policy fine-tuning inside the inference engine, uses
the same contract and the same kernels.

The first instance is on the training target itself. The step's forward runs
on two schedules: the training schedule (prefix and action tokens through the
joint layers in one pass, activations kept for the backward) and the policy
schedule (the prefix once per observation with its keys and values kept, the
action expert per evaluation), which is the same calls on a subset of the
rows. With width-invariant GEMM algorithms the two are bit-identical for every
sample at every batch width, so a rollout, its replay in a trainer's
minibatch and the update's forward are one number, and the update's backward
runs on the rollout's kept prefix. [POLICY.md](POLICY.md) describes it;
[EQUIVALENCE.md](EQUIVALENCE.md) states the gates.

### Frontends and hosts

A frontend hands the engine a batch and receives the loss; it loads weights
from the host's checkpoint into the engine and exports them back in the host's
format. The PyTorch frontend comes first, JAX (GPU) second: dlpack zero-copy
first, the FFI custom call after. Frontends adapt to hosts; they do not patch
them.

A host adapter under `flashrt_train/hosts/<host>/` carries what is specific to
one training stack (openpi, LeRobot, a DeepSpeed launcher): the mapping of its
batch to the step's inputs, and the production-form probe that reads the
launcher's real configuration (parallel backend, mixed precision, optimizer
implementation, clipping, batch per device, sequence length, feature flags)
and verifies the form the engine is asked to reproduce. The form is read, not
assumed: a DeepSpeed backend makes autocast a no-op, unset clipping means
none, and the launcher's sequence length overrides the checkpoint's.

### Runtime and apps

`native/runtime/` executes the same step without any framework: a batch
reader for pre-processed batches, checkpoint write-back in the host format,
the schedule, logging. `apps/train_<model>` is one executable per model. It
is the fastest form of the engine and the reference arm the frontends are
measured against; it is not a trainer framework and owns no data pipeline.

## Tiers of binding

The engine is exposed at three granularities. They share one implementation.

| Tier | Unit | Use |
|---|---|---|
| T1 kernels | one fused forward+backward operator | drop-in autograd ops for hosts that keep their own step |
| T2 regions | one stable block (decoder layer, vision tower, action expert) with its backward | hosts that change heads, losses or add modules around a fixed backbone |
| T3 step | the whole training step | maximum performance; the host's loop becomes `loss = step(batch)` |

T3 is the first deliverable because it is the construction FlashRT already
proved for inference. T1 and T2 follow from it.

## What the engine does not own

The host keeps the model definition, the dataset and loader, the training loop,
logging, the learning-rate schedule (hyperparameters are passed in each step)
and the checkpoint format. The engine exports weights and optimizer state in
the host's layout, and a round-trip test guards that.

## Equivalence

Every bundle is accepted only through the gates in
[EQUIVALENCE.md](EQUIVALENCE.md): bitwise against the host's eager step on the
same device where the contract allows it, sigma-level otherwise, with majority
voting on platforms whose hardware is known to return occasional wrong results.
