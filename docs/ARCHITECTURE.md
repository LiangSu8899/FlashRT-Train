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
host framework      PyTorch · JAX                            model definition, data, loop, checkpoint
───────────────────────────────────────────────────────────────────────────────────────────────────
frontends           flashrt_train/frontends/<framework>/     loss = step(batch); weights in / out
───────────────────────────────────────────────────────────────────────────────────────────────────
C ABI               native/include/flashrt_train/*.h         open · prepare · step · export · gates
───────────────────────────────────────────────────────────────────────────────────────────────────
semantic contract   native/models/<model>/contract           operation sequence, values, aliasing,
                                                             saved-tensor plan, objective interface
target bundles      native/models/<model>/targets/<target>/  physical bindings: kernels, formats, fusion
core                native/core/                             arena, streams, graph capture, BLAS,
                                                             collectives, optimizer, safetensors
kernels             native/kernels/                          forward + backward kernels, per target
```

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

One per `(model, training hardware)`. A bundle binds every operation of the
contract to kernels, formats and fusion decisions for that hardware. Bundles
are free to differ: a Hygon bundle may store a weight transposed to avoid a
platform defect; an sm80 bundle and an sm90 bundle may pick different GEMM
algorithms. What a bundle may not do is change the contract's numerics beyond
accumulation order, and every bundle passes the same gate.

### Core

Model-agnostic machinery: the device arena and its marks, pinned staging,
CUDA/HIP graph capture of a step, BLAS handles with pinned algorithms,
collectives for the gradient path, the optimizer kernels, safetensors I/O.

### Frontends

A frontend hands the engine a batch and receives the loss; it loads weights
from the host's checkpoint into the engine and exports them back in the host's
format. The PyTorch frontend comes first, JAX (GPU) second through the FFI.
Frontends adapt to hosts; they do not patch them.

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
