# Direction: one native system, a custom pipeline per model

A statement of scope for the years ahead, not a design. It says what the
FlashRT projects are building toward, what is theirs and what is a host's,
which of the two engines owns which workload, and the order of work for the
first language-model policy. Milestones are in [ROADMAP.md](ROADMAP.md).

## Position

A policy's life has three computations: the update step, the rollout in
simulation, and inference on the robot. FlashRT gives a model **one custom
native pipeline for all three**, specialized to the end on each hardware
class, under one arithmetic and one definition of equivalence.

- **FlashRT** is the deployment engine: latency, small batch, deployment
  precision, deployment hardware.
- **FlashRT-Train** is the training cluster's engine: the update step and the
  rollout that feeds it. Throughput, training precision, training hardware.

Hosts can be attached to, and the first version of anything is measured
against them. The system does not depend on one.

## Why not a spliced stack

Reinforcement learning with a language-model policy is run today on a trainer
framework, a general serving engine, a host-level cache tier, an orchestration
layer and simulators, each from a different project, with private kernels
patched into the serving engine. Working inside such a stack showed:

1. **The serving engine is general, the workload is not.** A rollout is a few
   sessions per device with contexts that only grow. A hashed block cache, a
   scheduler for arbitrary requests and a model zoo are machinery the workload
   does not use and still pays for, in start-up time, in memory and in defects.
2. **The seams are nobody's.** A cache that recomputes a large share of its
   turns, a sampler that keeps the wrong nucleus on a peaked row: correct
   tokens, no error, found only by accounting from outside the layer.
3. **Patches follow the host.** Kernels hooked into a serving engine's
   internals are rewritten when it moves, and it moves often.
4. **The same model gets a pipeline per stage and per device**, each written
   and validated separately.

Kernels are no longer scarce; any team can have one written in days. What
stays expensive is a pipeline that is trusted, kept, and the same across the
stages. That is the thing to own.

## What "our own" means

A pipeline here is written for one model family, in the style FlashRT uses
for inference: the step is a fixed program, captured, with every choice the
model allows made ahead of time. For a rollout that means:

| A spliced stack has | Here |
|---|---|
| a general serving engine | prefill, decode and verify steps of this model as step programs |
| a hashed prefix cache, a host-level cache tier | a session owns its state; a turn computes its new tokens and nothing else; idle state can leave the device and return |
| kernels patched into the engine | a target bundle per hardware class |
| a sampler and a drafter of the engine | the model's sampler and draft head, with the randomness addressed and the records the update needs |
| the trainer's forward, another implementation | the training step of the same engine |
| objectives, data, simulators, cluster scheduling | the host's, or a thin loop; not this project's |

**Designs are taken where they are good.** Another project's published
design for a kernel or a step is adopted with credit in `NOTICE`; what enters
is accepted by this repository's gates, not by where it came from.

**Hosts stay attachable.** `flashrt_train/hosts/<host>/` holds thin adapters:
the call a trainer framework makes to its serving engine, the checkpoint and
configuration formats. An adapter holds no arithmetic. Hooks into a host
engine's internals are kept only as a reference to measure against.

## Which engine owns what

A workload goes to the engine whose precision and hardware it shares, not by
whether it is called inference.

| | FlashRT | FlashRT-Train |
|---|---|---|
| Workload | inference on the robot or the desk | the update step; rollout during training |
| Optimized for | latency at small batch | throughput over sessions |
| Precision | the deployment profile | the training profile |
| Hardware | deployment classes | training classes |
| Weights | fixed after load | replaced every update |

What the two share: **forward kernels have one source**, FlashRT's library,
listed here with their provenance ([LAYOUT.md](LAYOUT.md)); **one definition
of equivalence** ([EQUIVALENCE.md](EQUIVALENCE.md)); and **the hand-over**: a
policy trained here is deployed there, under a precision profile that is
declared, emulated in training and certified across devices.

## Per hardware class

A model has one contract and one bundle per target. The contract fixes the
arithmetic; a bundle chooses kernels, formats and fusion for one hardware
class and may change accumulation order only. A new class is a new bundle,
never a branch in shared code. Targets are taken in the order the hardware is
at hand: a pipeline is brought up where it can be measured every day, and
moved to a larger class when its structure and gates are settled.

## What rollout-training agreement is for

Stated carefully, because it is easy to overclaim.

- **It is an invariant that can be checked.** When the rollout's recorded
  log-probabilities are the trainer's forward, bit for bit or to a stated
  noise floor, any departure is a defect with an address.
- **It defines "lossless".** An optimization of the rollout is accepted
  against the distribution the trainer sees, not against another engine.
- **It is not a claim about learning.** Hosts train successfully with
  rollout and trainer implementations that differ numerically. Whether
  closing that difference changes what is learned needs training
  experiments, and this project does not assert an answer.

The flow-matching policy already has this form here: rollout and update in
one engine, the replay check zero in every iteration ([POLICY.md](POLICY.md),
[RL.md](RL.md)). The language-model policy is the same idea on a second
model family.

## Order of work: a language-model policy

| | Stage | Accepted by |
|---|---|---|
| L0 | the oracle and the replay set: the trainer's forward on recorded trajectories (tokens, positions, images, the sampler's recorded log-probabilities) | the oracle against itself: the noise floor |
| L1 | one session, native prefill and decode, one target | every position of the replay set against the oracle, at the noise floor |
| L2 | sessions that own their state; the sampler with its records; speculative decoding with sampled drafts | a session alone equals the session among others; verify equals decode; the output distribution equals the target's; computed prefill equals the new tokens of each turn |
| L3 | behind the call a trainer framework makes to its engine; real episodes | the same episodes on the host engine at matched state: rate, outcomes |
| L4 | a loop of our own around the rollout, the image tower native | the same episodes' trajectories scored again with the run's tower: the records' bits |
| L5 | the update step in this engine: the rollout's own forward, the backward layer by layer, the tower's backward, the optimizer, the weights handed back | the gradients against a host's on small models; the optimizer against torch's; a saved step loaded as a new rollout; the scores of a run's trajectories against its records, bits |
| L6 | the update joined to the loop on the first target, a scaled-down recipe | a step's change of the loss against its first-order prediction; the next rollout on the new weights |
| L7 | the recipe's scale on the first target: long trajectories' memory and the attention backward's cost | the same gates at the recipe's lengths; the step's time by part |
| L8 | the next hardware class | the same gates on a new bundle |

The pipeline as built: [LM.md](LM.md). Later, in no fixed order: idle session
state off the device; several trajectories through a layer together.

A stage that does not hold against the host engine at matched state is
reported as that, and the plan is read again before the next stage starts.

## Open

- **How a model is laid over a target's devices.** A decode step reads every
  weight once for a few rows: its time is the weights' bytes over a device's
  read rate, almost whatever the row count. A replica per device therefore
  serves many sessions at the cost of one, and leaves the other devices' read
  rate unused when the sessions are few. The language-model pipeline can be
  cut in shares, one per device, that read their slices at once and cross
  devices once per sublayer; the cut is part of the arithmetic and the devices
  are not, so one device running the shares in turn is the reference for
  several. Shares per replica and sessions per device are a target's choice,
  made by measurement. More than two shares, and a host thread per share, are
  not built.
- **How much of FlashRT's pipeline for the family carries over** to the
  training precision and hardware classes: the recurrent-layer kernels did;
  the projections, the sampler and the vision tower were written here.
- **The update over the recipe's lengths.** A trajectory that runs out of its
  budget is the longest of its group and is in every group with a reward that
  varies. Its stream does not fit a device at the stride a short one takes, nor
  host memory beside the optimizer's gradients: the stride follows the length,
  the kept boundaries can go to a local disk, and the rollout's attention
  caches give their memory to the update for its time. The attention half's
  backward grows with the square of the length; it runs as fused kernels that
  keep no [heads, rows, keys] array, and its cost is still the square.
- **The cost of owning the runtime.** The class of defect found in a host's
  cache becomes this project's to prevent. The answer here is a narrow
  workload and accounting tools that compute, from a run's own trajectories,
  what the run should have cost.
