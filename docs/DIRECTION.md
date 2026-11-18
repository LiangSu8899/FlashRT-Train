# Direction: which layer this project owns

A statement of scope for the years ahead, not a design. It says where the
boundary between this project and its hosts sits, why there, and how the
boundary is kept. Milestones are in [ROADMAP.md](ROADMAP.md).

## The stack today

Physical AI training runs on spliced ecosystems.

- **Policy hosts** (openpi, LeRobot): a model definition, a data format, a
  loop and a checkpoint format around a framework's autograd.
- **Language-model policies in reinforcement learning**: a trainer framework,
  a serving engine for rollouts, a host-level cache, an orchestration layer and
  simulators, each from a different project, joined by configuration.

The first version of anything here is built on those hosts, and has to be:
their checkpoints, their configurations and their results are what a number
is compared against.

## What the splices cost

Working inside these stacks showed three things.

1. **The gains are not only in kernels.** In a rollout engine, a kernel for
   the verify step of speculative decoding was one improvement; the draft
   head's sampling and the prefix cache's hashing were the others, and both
   live in the scheduler and cache layer, above any kernel.
2. **A hook into a host's internals is an adapter per host version.** It
   patches functions that are not an interface. A host's own kernels may not
   cover the path an optimization needs, and then the host falls back piece by
   piece.
3. **Some defects are visible only against an accounting of what should have
   been computed.** A cache that silently recomputes a large share of its turns
   produces correct tokens and no error. Nobody inside one layer of a spliced stack is
   placed to notice.

Owning kernels alone leaves the layer above them to absorb the gain, and
carries the highest maintenance cost per unit of result.

## The boundary

| Layer | Holds | Owner |
|---|---|---|
| Algorithm and orchestration | objectives, advantage estimation, data, simulators, the training loop, cluster scheduling | the host |
| Host interface | checkpoint format, configuration, the call a trainer makes to get rollouts or a step | the host defines it; this project writes thin adapters |
| Runtime state | sessions, key/value and recurrent-state pools, prefix cache, batch scheduling, speculative decoding, sampling | **this project** |
| Step programs | decode step, verify step, prefill, training forward and backward as whole-step graphs | **this project** |
| Kernels | per target | **this project** |

In one sentence: this project owns how a step is computed, for rollout and for
training, and does not own what is computed or why.

Why the line is drawn under the host interface:

- **Agreement between rollout and training needs one owner of both sides.**
  A spliced stack samples with one implementation and differentiates with
  another; only an engine that runs both can state how they differ and hold
  the difference fixed.
- **A host's checkpoints and configurations are inputs, not things to
  maintain.** Hosts evolve; the engine follows their formats and one narrow
  call.
- **The workload class is narrow on purpose.** Multi-turn, multimodal policy
  loops over a fixed model family; not a general serving engine, not a model
  zoo, not an API surface. The runtime layer is maintainable only because of
  that.

A vision-language-action policy and a language model that emits actions are
the same loop at this level: an observation arrives, a prefix is encoded with
what the cache already holds, a generation follows (tokens, or a denoising
schedule), an action leaves; the update runs over the same weights with the
same kernels. One step program and one runtime serve both.

## What rollout-training agreement is for

Stated carefully, because it is easy to overclaim.

- **It is an invariant that can be checked.** When the rollout's recorded
  log-probabilities are the trainer's forward, bit for bit or to a stated
  noise floor, any departure is a defect with an address. Without the
  invariant, a real defect and ordinary numerical difference look alike.
- **It defines "lossless".** An optimization of the rollout engine is
  accepted against the distribution the trainer sees, not against another
  engine's output.
- **It is not a claim about learning.** Hosts train successfully with
  rollout and trainer implementations that differ numerically. Whether closing
  that difference changes what is learned is an open question that needs
  training experiments, and this project does not assert an answer.

## How the boundary is kept

- **The host is the reference.** Every native path is compared with the
  host's real code path at a pinned version: bitwise, or the engine against
  the host next to the host against itself ([EQUIVALENCE.md](EQUIVALENCE.md)).
  A host release reruns the comparison before the adapter moves.
- **Adapters are thin and removable.** They live under
  `flashrt_train/hosts/<host>/`, hold no arithmetic of their own, and print
  what they installed and what they declined.
- **Defects of general interest go upstream.** A patch carried here is a
  cost; a fix accepted there is not.
- **The runtime ships with its own accounting.** Owning the cache and the
  scheduler means owning their correctness. Each comes with a tool that
  computes, from a run's own trajectories, what the run should have cost.

## Stages

1. **On the hosts.** Hooks into the host engine and the host's training step
   through its frontends (`flashrt_train/hosts/`). Fast to a credible number,
   brittle across host versions. This is where the work is now.
2. **A native rollout engine for one model family**, behind the call the
   trainer framework already makes to its serving engine, so that it is a
   replacement and not a port. Runtime state and step programs move from hooks
   into the engine; the adapters shrink to format and configuration.
3. **One step program and runtime for both kinds of policy**, with the
   training side joined: the rollout's records are what the update consumes,
   under the agreement invariant above.

## Open

- **Net gain where a host ships its own kernels.** On targets where the host
  already has a tuned rollout backend, the engine must first match it on the
  ordinary step before a path the host lacks counts as a gain. Stage 2's
  scope is set after that is measured.
- **The cost of the runtime layer.** The class of defect found in a host's
  cache becomes this project's to prevent. The answer proposed here is a
  narrow workload class and accounting tools; whether that is enough is
  learned by running it.
