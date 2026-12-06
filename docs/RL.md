# On-policy improvement (`flashrt_train.rl`)

The engine's policy schedule ([POLICY.md](POLICY.md)) gives a rollout and an
update that share one arithmetic. `flashrt_train.rl` is the host side built on
it: the algorithm, the buffers, the checks an iteration runs on itself. It
reaches the engine through `flashrt_train.native` alone, and it has no tensor
framework under it: what the engine reads lives on the device in
`flashrt_train.device.Array`s, the loss between the update's forward and its
backward is the engine's own stated arithmetic, the critic is an engine head,
and the rest is numpy. The loop's process imports numpy, and SentencePiece for
the prompt.

This page states which paper each piece comes from, where the papers are
silent or disagree with themselves, and what this package does there.

## Sources

| | what is taken from it |
|---|---|
| π0 (arXiv 2410.24164), π0.5 (arXiv 2504.16054) | the flow policy itself: the path, the velocity, the Euler sampler, a prefix whose keys and values are computed once per observation, a missing camera as masked tokens |
| πRL (arXiv 2510.25889) | policy gradients for a flow policy: the flow-SDE transition as the stochastic step, one scored step per environment step, PPO over action chunks, a critic on the language model's output |
| π\*0.6 (arXiv 2511.14759) | the other family: advantage-conditioned supervised improvement from collected experience (RECAP: a distributional value function, an improvement indicator in the prompt, the policy and the value function refitted from their pre-trained forms at every iteration) |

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
| log-probability of the scored transition | `Trainer.flow_log_prob` in the engine; `flow.log_prob_elements`, `flow.joint_log_prob` are the same arithmetic on the host |
| a chunk is one decision; its reward is the chunk's (πRL § 4.3.1) | `collect.Collector.episodes`, `buffer.RolloutBuffer` |
| GAE (πRL eq. 13) | `returns.gae` |
| clipped objective and ratio (πRL eq. 14–15) | `Trainer.flow_ppo_backward` in the engine (the surrogate and its gradient at the velocity); `ppo.surrogate`, `ppo.surrogate_gradient` on the host |
| critic on the language model's output (πRL § 4.3.2, π0.5) | `Trainer.policy_prefix_features`, `native.ValueHead` (started by `value.initial_values`) |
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
| critic head | MLP (1024, 512, 256) on the mean valid prefix token, started uniformly in ±1/√(fan in) from addressed draws | distributional |
| advantage normalization's arithmetic | fp32 advantages, mean and deviation in fp64, the result rounded to fp32 | a device reduction (its order belongs to the framework that runs it) |
| gradient clipping | policy and critic each at norm 1 | jointly |
| reward at success | 5 (the paper states 1) | 1 |
| optimizer precision | fp32 master weights under the bf16 model | the host's in-place bf16 AdamW |
| a camera the robot does not have | left out: no tower rows, no prefix tokens (`cameras`) | a blank image with its mask off, the host policy's form |

Two of these deserve a note.

*Optimizer precision.* At the learning rates of this recipe an AdamW step is
far below half the spacing of most bf16 weights, and an in-place bf16 update
rounds it away at every step; `tools/pi05/policy_accumulation.py` reports the share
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
- a transition's log-probability is added up in a fixed order, pair by pair,
  in the rollout and in the update alike. A framework's own reduction over a
  short batch is not always the bits of the same rows reduced inside a long
  one;
- the readings use the quantity the update consumes, not a quantity upstream
  of it.

The loss itself is the engine's (`Trainer.flow_log_prob`,
`Trainer.flow_ppo_backward`), stated operation by operation: every product,
sum and quotient rounded on its own in fp32, in the order a tensor framework
evaluates the same expression and its autograd walks back through it. A host
that forms the loss in such a framework gets the engine's gradient at the
velocity bit for bit, signed zeros included, and where the two branches of
the clipped objective tie (every decision, before a parameter moves) each
passes half. `tests/native/kernels/test_policy_update` holds the kernels to a host
evaluation of that arithmetic and `tools/pi05/policy_update_check.py` to torch's
evaluation and autograd on the same device, each with a control that must
differ; `flow.py`, `ppo.py` and `value.py` carry the same formulas in numpy
for the closed-form tests.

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
| optimizer steps smaller than half a bf16 spacing are rounded away, so most of the trained weights never move while the loss and the gradients look normal | fp32 master weights by default; `tools/pi05/policy_accumulation.py` and the first iteration's line report the share of stored values that changed |
| a learning rate or noise level tuned while most weights were frozen by rounding is carried over to an optimizer that moves them | the two optimizers are separate arms, never one recipe; a recipe is quoted with its optimizer |
| the critic's gradient reaches features the policy shares | the critic reads features the engine returned as values; there is no graph between them |
| a value depends on the batch it was computed in, so the rollout's value and the update's differ for the same feature | the critic's layers run one algorithm whatever the row count: a row alone is the row among a thousand, bit for bit (`tests/native/kernels/test_policy_update`) |
| conditional log-probabilities of a denoising chain are averaged instead of added, which takes a root of the ratio and loosens the clip | one scored transition per decision, its elements added; a chain's joint probability, when a method needs it, is the sum of its transitions and is tested as such |
| a trajectory's noise depends on a global stream's position, so it changes with the batch it was merged into | every draw is addressed by seed, purpose, episode and decision (`draws.Draws`); `examples/ppo_libero.py --batch-check` |
| the training loss converges and the policy fails in the environment | the same adapter and schedule serve evaluation and rollout; an evaluation runs before the first update |

## Randomness

A run's draws (the initial noise, which step is stochastic, that step's
noise, the critic's starting weights, the order an update reads an
iteration's rows in) are functions of the run's seed and of what they are
for, not of a stream's position: `draws.Draws` addresses a counter-based generator by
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
simulator part of the check reads zero. That is a task's property too. Where
a rebuild also goes by what the environment did before, no seed makes the
same start the same scene, an episode is not the same episode twice, and
only the policy part of a comparison says anything; the check below tells
such a task apart (its environments that rebuild after another history and
under another environment seed).

Rebuilding the scene is also most of what a reset costs. With `keep_scene`
(`EnvPool(keep_scene=True)`, `--keep-scene` in the examples; off by default)
an environment rebuilds its scene at its first reset and afterwards sets only
its state; the scene seed is sent as before and still decides the
generator's draws. That is the same episode only where the scene is nothing
but its state. Two things were seen to break it, and neither raises an error:
a rebuild that does not place the scene the same way every time, so that the
kept scene is not the one a rebuild would have made (the model differs from
the first kept reset on, and what is seen with it, the simulator's state the
same there); and views
that differ while model and state are the same, by something a scene shows
that is neither. So the option is not taken on trust.
`envs/libero/reset_check.py` runs a rebuilding and a scene-keeping
environment through the same initial states, seeds and random actions and
compares what the policy sees, the simulator's whole state and a digest of
its model after every reset and chunk; `tests/rl/test_env_pool.py` holds it
to a toy scene of each kind. The examples run it for their tasks before they
use the option and stop on a task that fails;
`tools/pi05/libero_reset_check.py` prints it for a suite. It is a task's
property: within one suite some tasks pass and others do not. Its actions are
random, so the simulator part of `--batch-check` adds a round under the
policy's own actions. Where both read zero, an iteration collects the
transitions it collected before.

Still open: the stochastic step's index is one per round and decision, shared
by the batch (the sampler takes one schedule per call); one per episode needs
per-sample coefficients in the engine.

## Layout

```
flashrt_train/rl/
  flow.py       schedule, flow-SDE transition, log-probability (the host's form of the engine's)
  draws.py      addressed random draws
  collect.py    episodes from a pool of environments
  records.py    kept prefixes between the rollout and the update: on the device, or in page-locked host memory
  buffer.py     an iteration's transitions, GAE at episode end
  returns.py    GAE, advantage normalization
  value.py      the critic head's start, the value loss as a formula
  ppo.py        the likelihood-ratio update: engine calls per micro-batch, nothing back to the host until the step
  recap.py      advantage-conditioned improvement: reward, return bins, n-step advantage, marks
  experience.py episodes kept frame by frame: demonstrations and rollouts as one kind of data
  weights.py    a policy's parameters between a training stage and a rollout
  readings.py   replay check, first-step gradients, what moved
  checkpoint.py the run's state between two iterations
  group.py      the loop on several devices: what the ranks tell each other
  phases.py     wall time by phase
  envs/views.py     a flow policy over camera views and a prompt: the device side of an observation
  envs/libero/      simulator processes behind pipes; pi0.5's LIBERO conventions
  envs/synthetic/   no simulator: episodes of addressed length, views of addressed pixels (checks and timings)
flashrt_train/device.py   arrays on the trainer's device, allocated and copied through the C ABI
examples/
  ppo_libero.py           arguments and wiring
  eval_libero.py          success rate of a checkpoint, episode by episode
  camera_slots_libero.py  two camera slots against three with the third masked
  recap_value.py          the value function's fit and the marks
  recap_policy.py         the policy's supervised stage on marked experience
  recap_collect.py        a policy's rollouts as experience, and its evaluation
  recap_algorithm1.sh     the stages in the order of the paper's algorithm 1
tools/
  libero_demonstrations.py  a LIBERO dataset's episodes as experience sets
tests/rl/         closed-form tests of the pieces above (CPU)
```

`flashrt_train.rl` imports numpy and nothing of a simulator
(`recap.py`, whose value function trains on the host's model, is the one
module that imports torch, and only its own stages load it);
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

`--workers` sets how many simulators run, apart from which episodes are
collected. `--envs` × `--rollouts` name an iteration's episodes (their keys,
starts and tasks) and its rounds; with a multiple of `--envs` simulators that
many rounds are collected at the same time, each round in its own groups (a
batch shares its stochastic step, which goes by the round), the rounds'
groups taking turns together. The ledger orders rows by round, decision and
environment, and the update reads a rank's rows through their places in it,
so the iteration is the one collected round after round
(`tests/rl/test_group.py`): on tasks whose reset repeats (the check above)
every reading of it is the same, and on the others the episodes differ as
they do between any two runs. Fewer simulators than a round has episodes is
not built.

An iteration's line in `examples/ppo_libero.py` says where its rollout went:
`policy` (the decisions: the sampler, the prefix, the records), `simulators`
(the loop waiting for the environments) and the resets among the simulators'
time (`policy_s`, `sim_s`, `reset_s` in the JSON). What they call for:

- the simulators' time without the resets is large against the policy's: the
  device waits for chunks. More simulators leave it no idle turn:
  `--workers` keeps the iteration's episodes, while another split of
  `--envs` × `--rollouts` is another set of episodes from the same
  distribution (an episode's key and start follow the two). A larger batch
  also costs less per observation where the device serves nothing else;
- the resets are large: `--keep-scene`, where its check passes (above);
- the policy's time is nearly all of it: the device is the limit, and what
  else runs on it is paid for in decisions. Simulators that render on the
  policy's device are such a load: a decision takes longer beside them than
  alone, and they hold device memory the iteration's records then may not
  have (`--records host`). `--egl-device` names where they render, one
  device for every rank or one per rank; by default a rank's simulators
  render on its own device.

`--sampler flashrt` takes a decision's prefix, chunks and traces from FlashRT's
Pi0.5 pipeline instead of the trainer's policy schedule
(`flashrt_sampler.FlashRTSampler`): FlashRT's routed binding in its
`train_isomorphic` arithmetic, batched in the trainer's prefix layout (a sample's
image rows, then its text slots), the trainer in the aligned settings that
compute it (`use_aligned_settings`). The same observation, prompt, noise and
schedule give the same chunk and trace, bit for bit. FlashRT's prefix (every
layer's keys and values, the last layer's input) is handed to the trainer
(`Trainer.policy_prefix_given`), which builds the masks' tables and the
critic's features from it as from its own: during a rollout the trainer does
not compute the prefix, and the records the update reads are what its own
prefix would have left, so the contract below holds as with the trainer's own
sampler. After every update the trained parameters go to FlashRT through its
in-place reload: when they are all the action expert's (the vision tower and
the language model frozen) the expert alone is reloaded, a few tenths of a
second on an A800 against about 2.4 s for the whole model.
`tools/pi05/flashrt_sampler_check.py` checks a device and a FlashRT build: the
chunks, the features, the trainer's schedule from FlashRT's prefix, the
update's replay of the records, and all of it after every trained parameter
moved and was handed over. FlashRT holds its own copy of the weights and a
batch's buffers on the device (about 8 GB for a decision of 16 two-camera
observations); each iteration's row reports the trainer's arena high-water
mark (`arena_peak_gib`), so `--arena-gib` can be sized to it and the records
kept on the device.

The critic's values are set after a round (`buffer.RolloutBuffer.set_values`)
from the stored features; the head computes a row the same way in any batch,
so a value does not depend on the batch its decision was served in.

A decision's prefix records go from the engine straight into the store's rows
on the device (`records.Records`, `--records device`), and a micro-batch of
them is picked there by index. `--records host` keeps them in page-locked
host memory instead, for a device that has no room for an iteration's
records: the same bits. The device reads a micro-batch's rows from there
itself, through its mapping of the page-locked memory, in one gather at the
link's bandwidth (no copy on the host). `--records-device-gib` keeps the
store's first rows on the device and the rest on the host: a micro-batch is
gathered from both parts in one launch, and only the host part's rows cross
the link.

## Stopping and resuming

`checkpoint.save` / `checkpoint.load` (`--checkpoint`, `--resume`) keep a run
between two iterations: the trained parameters as stored, the optimizer's
state of each (AdamW's two moments and, with fp32 master weights, the master
copy the stored value is the rounding of; `Trainer.read_state`), the step
count, the critic and its optimizer's state. The file is a safetensors
container: the parameters as tensors of their own dtype and shape, the states
as byte tensors. The bytes go between the device and the file through one
small host buffer, a range at a time, so a checkpoint allocates nothing on the
device and the host never holds more than that buffer. There is no generator
state to keep,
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

## Advantage-conditioned improvement

RECAP (π\*0.6, algorithm 1) improves a policy without a likelihood ratio.
Experience is labeled by a value function and the policy is trained on all of
it by its own supervised objective, each frame's label in the prompt.
`recap.py` holds the arithmetic (`tests/rl/test_recap.py`); the stages are
programs that hand files to each other, and `examples/recap_algorithm1.sh`
runs them in the algorithm's order.

| algorithm 1 | stage |
|---|---|
| 1: V_pre on the demonstrations D_demo (eq. 1) | `recap_value.py`, from the π0.5 backbone |
| 2: π_pre on D_demo with eq. 3 and V_pre | `recap_policy.py --marks <V_pre's labels>`, from the π0.5 base |
| 3–5: per task, π⁰ from π_pre on the task's demonstrations | `recap_policy.py --marks positive` (sec. V-D: supervised, every frame marked improved; the algorithm's line 5 says "with eq. 3 and V⁰", the text is followed) |
| 7: rollouts of π^(k−1), added to the task's data | `recap_collect.py --mark positive --out <set>` |
| 8: V^k from V_pre on the task's data | `recap_value.py --value-in <V_pre>`; the marks from it |
| 9: π^k from π_pre on the task's data with eq. 3 and V^k | `recap_policy.py --weights-in <π_pre> --marks <V^k's labels>` |

What the paper states, and where it is in the code:

- **Reward** (eq. 5): −1 per step, 0 at a successful end, −C_fail at a failed
  one, so a state's value is minus the time left to success; returns are
  normalized per task into (−1, 0) (`recap.rewards`, `returns_to_go`).
- **Value function** (eq. 1): distributional, 201 bins, the cross-entropy
  against the bin of the Monte-Carlo return, read out as the expectation
  (`bin_index`, `distributional_loss`, `expected_value`). It sees the
  observation and the instruction, and is refitted from V_pre at every
  iteration. Advantages are computed on the data it was fitted to.
- **Advantage**: over the whole episode in the pre-training (the return minus
  the value), a 50-step lookahead afterwards (`n_step_advantages`).
- **Mark** (eq. 3): a frame is marked improved where its advantage is above a
  per-task threshold, set so that about 30 % of a task's frames are marked in
  the pre-training and about 40 % of the rollouts' afterwards (`thresholds`,
  `indicators`).
- **Conditioning**: the text `Advantage: positive` or `Advantage: negative`
  after the task's text; left out of 30 % of the training samples
  (`marked_prompt`, `keep_mark`). The improved policy is the one prompted with
  the positive mark (β = 1; `guided` is the sharpened form of eq. 12–13).
- **From the pre-trained forms**: the value function and the policy of every
  iteration start from V_pre and π_pre, not from the iteration before.

What the paper leaves open, and the choice here:

| | here |
|---|---|
| C_fail | the task's longest episode; returns are divided by the longest episode plus C_fail |
| the bins | 201 equidistant centers on [−1, 0], the nearest one |
| the lookahead's unit | environment steps |
| demonstrations after the pre-training | marked improved, as in the supervised stage |
| which parameters train | all of the policy; all of the value function |
| the policy's recipe | the public π0.5 LIBERO fine-tuning's: AdamW, peak learning rate 5e-5, clipping at 1, flow times from Beta(1.5, 1), a global batch of 256 |
| the value function's recipe | the same optimizer and learning rate; its length judged by the explained variance of the return on held-out episodes (`--holdout-share`, a reading and not part of the method) |

What differs from the paper, and cannot be otherwise with public weights:

| the paper | here |
|---|---|
| π0.6, pre-trained with the mark on its whole demonstration corpus | π0.5; lines 1–2 are run on the suite's demonstrations, from the public base |
| the discrete-action term next to flow matching | flow matching alone, as π0.5's public training has it |
| a subtask text before the mark | none; the mark follows the task's text |
| a smaller vision-language model as the value function, co-trained on web data | the policy's own backbone (image tower and language model, from the base's weights) with a linear head over the mean of its output tokens |
| human corrections, marked improved | none: autonomous rollouts only, success judged by the simulator |

So the algorithm is reproduced; the paper's numbers are not comparable.

**Experience** (`experience.py`). A set is a directory: every frame of every
episode with the action taken at it, and the episodes' task, outcome and
source. A demonstration (`tools/data/libero_demonstrations.py`) and a rollout
(`recap_collect.py`, which asks the simulator for the views after every step
of a chunk) are the same kind of data, and the stages take any number of sets.

**The policy's stage** is the engine's supervised step over every parameter
(`Trainer(objective="flow_matching")`, fp32 master weights), on one device or
as a data-parallel group. A global batch is accumulated over micro-batches:
the engine sums each backward's gradient of its own mean loss, a group reduces
the sums at the optimizer step, so the accumulated gradient is the global
batch's times the number of backwards per device, and clipping is set to that
number. The frames' order follows from the epoch, a sample's time, noise and
dropped mark from the frame and the epoch; the stage keeps its state
(`train_state`) and continues from it after an interruption. Its result is a
parameter file (`weights.py`) that a rollout on the policy schedule loads over
a checkpoint of the same architecture.

**The value function's stage** runs on the host's model (openpi's PyTorch
π0.5): the engine has no value objective. fp32 parameters under a bf16
forward, since at this learning rate an in-place bf16 update rounds most
steps away; gradient checkpointing per layer, since the backbone's activations
at a useful batch do not fit otherwise.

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
build/tests/test_policy_update                  # the update's arithmetic and the critic head, GPU, no checkpoint
FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_update_check.py --checkpoint $CKPT   # the same against torch on the device
FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_iteration.py --checkpoint $CKPT      # iterations of the loop, no simulator
```

`tools/pi05/policy_iteration.py` runs the loop on `envs/synthetic` and prints a
digest of everything an iteration computed (the rollout's fields, the
rollout's log-probabilities, the parameters after the update): two builds or
two record placements of one arithmetic print the same lines (another
micro-batch size is another order of the gradient's sum, and prints other
parameters). With `--phases` it prints where an iteration's time goes without
a simulator in the way.

The gates that need a checkpoint and a device are the policy schedule's
([POLICY.md](POLICY.md), `tools/pi05/policy_loop.py`, `tools/pi05/policy_accumulation.py`);
the loop's own check is the replay reading every iteration prints.
