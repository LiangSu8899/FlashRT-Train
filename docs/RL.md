# On-policy improvement (`flashrt_train.rl`)

The engine's policy schedule ([POLICY.md](POLICY.md)) gives a rollout and an
update that share one arithmetic. `flashrt_train.rl` is the host side built on
it: the algorithm, the buffers, the checks an iteration runs on itself. It
uses nothing of the engine but `flashrt_train.native.Trainer`.

This page states which paper each piece comes from, where the papers are
silent or disagree with themselves, and what this package does there.

## Sources

| | what is taken from it |
|---|---|
| π0 (arXiv 2410.24164), π0.5 (arXiv 2504.16054) | the flow policy itself: the path, the velocity, the Euler sampler, a prefix whose keys and values are computed once per observation, a missing camera as masked tokens |
| πRL (arXiv 2510.25889) | policy gradients for a flow policy: the flow-SDE transition as the stochastic step, one scored step per environment step, PPO over action chunks, a critic on the language model's output |
| π\*0.6 (arXiv 2511.14759) | the other family, not implemented yet: advantage-conditioned supervised improvement from collected experience (a distributional value function, an improvement indicator in the prompt) |

The two families answer different settings. Likelihood-ratio updates need
fresh on-policy data and an exact log-probability of what the rollout did;
they fit simulation. Advantage conditioning needs neither and fits experience
that is expensive to collect. The package is laid out so that the improvement
step is one module among the others.

## Conventions

Time runs from t = 1, noise, to t = 0, the action (the checkpoints' own
convention): `x_t = (1 - t) x_0 + t ε`, `v = ε - x_0`, the Euler step is
`x' = x - d v`. From a point and its velocity, `x_0 = x - t v` and
`x_1 = x + (1 - t) v`.

π0 writes the opposite direction (τ = 0 noise, target `A - ε`); π0.5 writes
the target as `ω - a`. πRL states the π0 direction in its preliminaries, but
its flow-SDE equations (score, noise schedule, eq. 8–9) are in the direction
used here; read with its stated direction the noise schedule would diverge at
the action. `flashrt_train/rl/flow.py` carries the derivation in one direction
and `tests/rl/test_flow.py` checks the coefficients against it.

## From the equations to the code

| statement | where |
|---|---|
| Euler step of the flow ODE | `flow.flow_schedule(steps)`: `a = 1`, `b = -d` |
| flow-SDE transition (πRL eq. 8–9): mean `x - d v - σ² d / (2t) · x_1`, std `σ √d`, `σ = level · √(t / (1 - t))` | `flow.flow_schedule(steps, level)` as `x' = a x + b v + s ε` |
| one stochastic step per environment step, the rest deterministic (πRL § 4.2.3) | `flow.one_stochastic_step`, drawn in `collect.Collector.episodes` |
| log-probability of the scored transition | `flow.log_prob_elements`, `flow.joint_log_prob` |
| a chunk is one decision; its reward is the chunk's (πRL § 4.3.1) | `collect.Collector.episodes`, `buffer.RolloutBuffer` |
| GAE (πRL eq. 13) | `returns.gae` |
| clipped objective and ratio (πRL eq. 14–15) | `ppo.surrogate` |
| critic on the language model's output (πRL § 4.3.2, π0.5) | `Trainer.policy_prefix_features`, `value.ValueHead` |
| the action expert trains, the prefix does not (πRL app. B.2) | `Trainer(frozen=["paligemma."])` |
| the prefix computed once per observation (π0 app.) | kept through the update as well: `records.Records`, `ppo.Transitions.forward` |

## What the papers leave open

πRL does not state these; its reference implementation chooses, and the
defaults here follow that implementation until a test here decides otherwise.
Each is an argument or a small function, not a property of the engine.

| choice | default here | alternatives to test |
|---|---|---|
| scored elements of a chunk | the executed actions × the environment's dimensions | the whole horizon |
| which step is stochastic | one index for the whole batch, uniform over the steps that have noise | uniform over some of them (`Collector(scored_steps=...)`; the reference implementation has an option that leaves the last step out); one per sample |
| the first step's σ (singular at t = 1) | its denominator taken at the second time | exclude the first step |
| discretization of the SDE step | Euler–Maruyama | a step that keeps the path's marginal exactly (`flow_schedule(step="marginal")`; its last step has no noise and is never the scored one) |
| advantage normalization | over the iteration, `std + 1e-5` | none; per task |
| an episode cut by the step limit | an end (no bootstrap) | bootstrap from the critic's value of the observation after the last chunk (`Collector(bootstrap=True)`: one more prefix per cut episode) |
| weighting of decisions | every episode weighs the same | every decision weighs the same |
| value loss | Huber, clipped to the rollout's value | plain squared error |
| critic head | MLP (1024, 512, 256) on the mean valid prefix token | distributional |
| gradient clipping | policy and critic each at norm 1 | jointly |
| reward at success | 5 (the paper states 1) | 1 |
| optimizer precision | fp32 master weights under the bf16 model | the host's in-place bf16 AdamW |
| a camera the robot does not have | left out: no tower rows, no prefix tokens (`cameras`) | a blank image with its mask off, the host policy's form |

Two of these deserve a note.

*Optimizer precision.* At the learning rates of this recipe an AdamW step is
far below half the spacing of most bf16 weights, and an in-place bf16 update
rounds it away at every step; `tools/policy_accumulation.py` reports the share
of stored values a step changes for either optimizer. With fp32 master weights
every step accumulates.

*The SDE step's discretization.* The Euler–Maruyama step keeps the path's
marginal only to first order in the step size. A step from t to t' leaves
`t' - σ² d / (2t)` on the model's noise and adds `σ √d` of fresh noise:
`d² (σ² / t + σ⁴ / (4 t²))` more variance than the path has at t'
(`flow.excess_noise_variance`). The last step's surplus lands on the action.
Whether that surplus is an error or useful exploration is an empirical
question; πRL reports a drop of the policy's success when the noise is turned
on and better final results at higher noise levels.

## The contract: a ratio of exactly one

With `gemm_algo = "invariant"` the update's forward returns the rollout's
velocity bit for bit ([POLICY.md](POLICY.md)). The reference the update
divides by is then the rollout's own log-probability, and nothing is rescored
or reweighted. The host keeps its half of that:

- the mean of the transition is formed as the engine forms it, `a x + b v`;
- a transition's log-probability is added up in a fixed order
  (`flow.joint_log_prob`), in the rollout and in the update alike. A
  framework's own reduction over a short batch is not always the bits of the
  same rows reduced inside a long one;
- the readings use the quantity the update consumes, not a quantity upstream
  of it.

`readings.replay_check` runs before the first step of every iteration:
velocity elements that differ, and the log-ratio as the update forms it. Both
are zero, so any other reading is a defect. `readings.first_step_gradients`
puts the first step's gradient under the rollout's reference next to the one
under a rescored reference; on the invariant arm they are the same bits, on
the control arm (`gemm_algo = "heuristic"`) their cosine and norms say what a
framework's shape-dependent arithmetic does to the step.

## Failure modes this is built against

Each of these has been reported against public implementations of on-policy
VLA fine-tuning, with a loss that looked healthy. The left column is the
defect; the right is where it cannot happen here, or the check that shows it.

| defect | here |
|---|---|
| the rollout's log-probability and the update's differ before a parameter moves, because a GEMM or a reduction depends on the batch | invariant GEMM algorithms in the engine; fixed-order sums in the host; `readings.replay_check` every iteration |
| optimizer steps smaller than half a bf16 spacing are rounded away, so most of the trained weights never move while the loss and the gradients look normal | fp32 master weights by default; `tools/policy_accumulation.py` and the first iteration's line report the share of stored values that changed |
| a learning rate or noise level tuned while most weights were frozen by rounding is carried over to an optimizer that moves them | the two optimizers are separate arms, never one recipe; a recipe is quoted with its optimizer |
| the critic's gradient reaches features the policy shares | the critic reads features the engine returned as values; there is no graph between them |
| conditional log-probabilities of a denoising chain are averaged instead of added, which takes a root of the ratio and loosens the clip | one scored transition per decision, its elements added; a chain's joint probability, when a method needs it, is the sum of its transitions and is tested as such |
| a trajectory's noise depends on a global stream's position, so it changes with the batch it was merged into | every draw is addressed by seed, purpose, episode and decision (`draws.Draws`); `examples/ppo_libero.py --batch-check` |
| the training loss converges and the policy fails in the environment | the same adapter and schedule serve evaluation and rollout; an evaluation runs before the first update |

## Randomness

A rollout's draws (the initial noise, which step is stochastic, that step's
noise) are functions of the run's seed and of what they are for, not of a
stream's position: `draws.Draws` addresses a counter-based generator by
(seed, purpose) and (episode key, decision index). With a width-invariant
engine the policy's part of a trajectory is then a function of the weights,
the observations and the key alone, whatever shares the batch, and a
reordered or pipelined collection can be checked against the plain one bit
for bit. An evaluation episode's key is its task and initial state, so two
evaluations differ by the policy and not by the noise.

`--batch-check` reads this before the first iteration, in two parts that are
kept apart on purpose:

- the policy: every decision's batch of a recorded round against the same
  decisions in two halves, in the other order, on the same observations
  (features, the sampler's trace, actions). Zero on the invariant arm; the
  control arm differs from the first decision on;
- the simulator: the round's own actions again from the same initial states,
  every observation against the first time. This is a property of the
  environment, not of this package, and an end-to-end comparison of two
  collections says nothing about the policy unless it holds; the first part
  is the one that does.

LIBERO rebuilds the scene at every reset and draws from the process's global
generator while it does, so the same initial state reset twice is not the
same scene, and the difference shows a few decisions into the episode, at the
first contacts. `envs/libero` therefore sends a scene seed with every reset
(the run's seed, the task, the initial state): the same start is the same
scene, an evaluation episode is the same episode at every evaluation, and the
simulator part of the check reads zero.

Still open: the stochastic step's index is one per round and decision, shared
by the batch (the sampler takes one schedule per call); one per episode needs
per-sample coefficients in the engine.

## Layout

```
flashrt_train/rl/
  flow.py       schedule, flow-SDE transition, log-probability
  draws.py      addressed random draws
  collect.py    episodes from a pool of environments
  records.py    kept prefixes between the rollout and the update
  buffer.py     an iteration's transitions, GAE at episode end
  returns.py    GAE, advantage normalization
  value.py      critic head, value loss
  ppo.py        the likelihood-ratio update
  readings.py   replay check, first-step gradients, what moved
  checkpoint.py the run's state between two iterations
  group.py      the loop on several devices: what the ranks tell each other
  phases.py     wall time by phase
  envs/libero/  simulator processes behind pipes; pi0.5's LIBERO conventions
examples/
  ppo_libero.py           arguments and wiring
  eval_libero.py          success rate of a checkpoint, episode by episode
  camera_slots_libero.py  two camera slots against three with the third masked
tests/rl/         closed-form tests of the pieces above (CPU)
```

`flashrt_train.rl` imports torch and nothing of a simulator;
`flashrt_train.rl.envs.libero` adds SentencePiece in the trainer's process,
and the simulator runs in its own Python (`envs/libero/server.py`).

## Collection

`collect.Collector.episodes` serves every environment's decision in one batch.
With `groups` > 1 the environments are dealt into groups that take turns: a
group's simulators run its chunk while the policy serves the next group, so
the device and the simulators work at the same time. Nothing else changes:
the groups advance decision by decision, the buffer's rows come out in the
order one group would have written them, and an episode is the same episode.
`--batch-check` collects a round both ways and compares it row for row. How
much time the overlap saves depends on what else the device does: simulators
that render on the policy's device take their turns on it.
It pays in full when a group's policy time is about the time its simulators
need for a chunk: with too few environments a turn still waits for the
simulators, and with more groups than that the batches get small and the
policy slower per sample.

The critic's values are set after a round (`buffer.RolloutBuffer.set_values`),
from the stored features in chunks of a fixed size, so a value does not depend
on the batch its decision was served in.

## Stopping and resuming

`checkpoint.save` / `checkpoint.load` (`--checkpoint`, `--resume`) keep a run
between two iterations: the trained parameters as stored, the optimizer's
state of each (AdamW's two moments and, with fp32 master weights, the master
copy the stored value is the rounding of; `Trainer.read_state`), the step
count, the critic and its optimizer. The bytes go between the device and the
file through host memory, so a checkpoint allocates nothing on the device, and
on the host they are one buffer: released, it goes back to the system, where a
buffer per parameter and state would stay with the process's allocator (several
times the checkpoint's size, in a process that otherwise holds under a
gigabyte). There is no generator state to keep,
because nothing in the loop draws from a stream: the noise, the stochastic
step and the initial state of every episode are addressed. A run resumed at
iteration k is the run that did not stop, field for field.

## On several devices

What does not fit on one device is the iteration's prefix records. With
`--devices 0,1` the loop is a data-parallel group (`group.py`): a process per
device, each with the whole policy, its share of the environments and the
records of the transitions it collected. The records never move.

- **Collection.** An episode is addressed and the engine's result for it does
  not depend on its batch, so the ranks together collect the episodes one
  device would have collected.
- **Critic.** What is small goes to rank 0: the prefix features, the rewards,
  how each episode ended. Rank 0 keeps the group's rows in the order one
  process would have written them (by round, by decision, by environment) and
  does on them what one process does: the values, GAE, the normalization of
  the advantages, the critic's update. A rank gets back, for each of its rows,
  the row's place in that order, its advantage and its loss weight.
- **Policy.** The global batches are drawn over the group's rows, the same on
  every rank. A rank runs the backwards of the rows it holds, as many per
  batch as fall to it, and the optimizer step reduces the ranks' accumulated
  gradients once (gradient accumulation in a group, [POLICY.md](POLICY.md)).
  Every rank keeps the whole optimizer state, so the checkpoint is rank 0's
  and a run resumes on any number of devices.

Against one device, then: the same episodes, the same critic, and a policy
gradient that is the same sum in another order. What to check, in that order,
on a short run of each: the first evaluation, the number of transitions, the
replay check and the value loss are equal; the first optimizer step's loss and
gradient norm agree to rounding; from the second step on the two runs drift
apart as two runs of one device do when the same global batch is accumulated
over another micro-batch size (`--micro-batch`), which is the reading to put
beside it.

## Reading an evaluation

An evaluation episode is addressed by its task and initial state (noise and
scene alike), so two evaluations are paired, episode by episode. A policy of
middling success is still chaotic at the level of an episode: another
accumulation order of the same weights (`eval_libero.py --gemm-algo
heuristic` against the default) flips a share of the episodes both ways. A
difference between two policies, or two forms of one, is read against that:
the episodes that flip in each direction, next to the flips between two
arithmetic orders of the same policy. `examples/camera_slots_libero.py` reads
the same question per decision, on shared observations and noise.

## Where the time goes

`examples/ppo_libero.py --phases` times the rollout and the update phase by
phase (`phases.Phases`: a lap ends with a device synchronization, so a phase
is charged what it enqueued, and the run is slower for it). With
`FRT_TRAIN_SYNC_PROFILE` set in the environment the engine's own ranges and
leaf operations are printed under each table (`native.profile_report`).

## Checks

```
PYTHONPATH=. python -m pytest tests/rl          # formulas, CPU
```

The gates that need a checkpoint and a device are the policy schedule's
([POLICY.md](POLICY.md), `tools/policy_loop.py`, `tools/policy_accumulation.py`);
the loop's own check is the replay reading every iteration prints.
