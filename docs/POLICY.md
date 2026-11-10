# Rollouts and on-policy updates on one arithmetic

A policy that is trained on its own rollouts is computed twice: once when it
acts, and again when the trainer recomputes what it did. An on-policy update
weighs every recorded transition by the ratio of its probability under the
policy being updated to its probability under the policy that acted. Before
the first update those are the same policy and the ratio is 1 by definition.
It is 1 in practice only if the trainer's forward is the rollout's
arithmetic.

FlashRT-Train's step has one forward. This page describes how it runs on the
inference schedule as well as the training one, what makes the two the same
bits, what was measured, and what the result is not.

## 1. The mismatch, measured in the host

`tools/rollout_mismatch_openpi.py` rolls openpi's PyTorch π0.5 out with its
own `sample_actions` schedule (ten steps, recorded) and recomputes the
velocity of every recorded (x, t) the ways a trainer would. On the A800 node
of [BENCHMARKS.md](BENCHMARKS.md) § 1, rollout at width 8:

| recomputation | elements that differ | relative rms of the difference | log-probability shift of the ten-step chain, rms (sigma 0.1 / 0.05) |
|---|---|---|---|
| the same call again | 0 | 0 | 0 |
| the same samples in another order | 0 | 0 | 0 |
| transitions shuffled into minibatches of the same size | 0 | 0 | 0 |
| every sample alone | 100% | 3.0e-3 | 0.33 / 0.67 |
| the training forward's schedule (prefix and actions in one pass) | 100% | 1.9e-3 | 0.24 / 0.46 |
| with autograd recording | 0 | 0 | 0 |

The host is deterministic and does not depend on which samples share a batch.
It depends on how many: its GEMM library picks an algorithm by row count, and
a different algorithm rounds every row differently. The size of the
difference is one bf16 code after eighteen layers, 0.3% of the velocity. What
makes it matter is the shape of the action: a ten-step chain over a 50 × 32
action chunk is 16 000 Gaussian dimensions, and the log-probability of the
chain sums their shifts, so a relative error of 0.3% per element becomes a
log-ratio of a third at a transition noise of 0.1. Per transition (1 600
dimensions), a rollout at width 8 recomputed in minibatches of 4 gives a
log-ratio of rms 0.10 and ratios between 0.80 and 1.28 before anything has
been learned (§ 5), the width of a PPO clip range.

A host that recomputes at exactly the rollout's width has no mismatch. A
trainer whose minibatch differs from the number of environments, a last
partial minibatch, a policy that acts alone on a robot and is trained in
batches: each is the "every sample alone" row.

## 2. What makes the two the same bits

**One forward, split along its rows.** A joint layer runs the language
model's half over the prefix rows and the action expert's half over the
action rows; they meet only in the attention, where every query reads the
keys and values of both. The prefix never attends an action token, so its
half depends on the observation alone. The policy schedule
(`Step::policy_prefix`, `policy_velocity`) runs that half once per
observation and keeps every layer's rotated keys and values with room for
the action rows behind them; an evaluation runs the action expert's half
against them. Each half issues the calls `joint_layer` issues for its rows,
on the same operand layouts.

**Width-invariant GEMM algorithms.** `gemm_algo = "invariant"` runs every
row-wise product on the algorithm cuBLASLt's heuristic picks for its operator
at one reference width (2048 rows; batch 8 for batched products), whatever
the call's own row count. `probe_row_invariance` measures the premise on
every linear and attention shape of the step, from one sample's rows to
thirty-two samples', first and last position: with the heuristic's own
choice the rows differ at most widths (27 of 60 linear cells); on one
algorithm, the unit's or the widest GEMM's, no row differs in any cell. A
call the reference algorithm cannot run is an error, not a fallback. Every
other kernel of the forward reduces in a fixed order per row.

**The update on the rollout's prefix.** For the forms that freeze the prefix
(the action expert trains, or adapters over it), a taped evaluation lays its
internals out as the training forward's state, and the step's own backward
runs on it along its frozen-prefix path. The kept prefix leaves the trainer
as flat records (19.9 MB per observation: thirty-six key and value tensors,
the action tokens' mask, the rotary tables) that a replay buffer stores and
hands back in any batch and order. An update never runs the vision tower and
the language model a second time.

## 3. Gates

`tests/native/test_policy_rollout` (and `test_width_invariance` for the
training forward itself); every row is "0 elements differ" on the A800:

| gate | statement | elements compared |
|---|---|---|
| width, training forward | a sample's prefix embeddings, mid-depth streams and action head output alone vs in batches of 2 to 8, three orders | 32 (batch, tensor) cells; with the heuristic all 32 differ |
| schedule | policy schedule vs training forward at the same x and t, batch 4 | 6 400 |
| width, policy schedule | a sample's velocity alone vs in batches of 2, 4, 5, 8 in other orders | 30 400 |
| replay | a ten-step rollout at width 4, its transitions in shuffled minibatches of 3 through the policy schedule, and through the training forward | 64 000 each |
| update | gradients of the kept-prefix update (prefix exported at width 4 in another order, imported at 3) vs the training step's backward | 548 769 856 (action expert); 1 352 704 (LoRA adapter) |
| loop, through the C ABI | `tools/policy_loop.py`: rollout at width W, every stochastic transition recomputed in minibatches of another size, prefix kept and recomputed | 115 200 (W 8) to 921 600 (W 64) |

The training step's own digests are unchanged by the refactor that shares
the prefix embedding and the rotary tables between the two schedules.

## 4. The API

C ABI 9 (`native/api/flashrt_train.h`), wrapped by `flashrt_train.native.Trainer`:

| call | what it does |
|---|---|
| `policy_prefix(images, lang_tokens, lang_masks)` | the observation's prefix once; keys and values stay in the trainer |
| `policy_velocity(x, t, out)` | the velocity at any (x, t) against the kept prefix |
| `policy_sample(noise, actions, steps, sigma, step_noise, trace_x, trace_v)` | a rollout: Euler steps from t = 1, optionally the flow-SDE transition x + dt v + sigma eps, with every step's input and velocity recorded |
| `policy_export(records)` / `policy_import(records)` | the kept prefix out as records; records of any batch and order in |
| `policy_forward_kept(x, t, v)` | the update's forward against the kept prefix (objective "policy", frozen prefix forms) |
| `policy_forward(images, lang_tokens, lang_masks, x, t, v)` | the update's forward from the observation (any form) |
| `policy_backward(d_v)` then `optimizer_step(lr)` | the backward from the host's d loss / d v; the loss is the host's (PPO surrogate, weighted regression, anything of v) |

The engine owns the forward, the backward and the optimizer; the host owns
the environment, the noise, the loss and the replay buffer. After
`optimizer_step` the next `policy_prefix` runs on the updated weights:
rollout and update share the parameters, nothing is copied or reloaded.

## 5. Readings

A800, one GPU, π0.5 base checkpoint, synthetic observations, ten steps;
engine with invariant GEMMs; medians; the data is in
`benchmarks/a800/policy.json`, the commands in [USAGE.md](USAGE.md) § 6.

Rollout by width (`test_policy_rollout`; the heuristic column is the same
schedule without width invariance):

| width | prefix | velocity, per step | rollout per sample | samples/s | per sample with the heuristic | cost of invariance | kept-prefix update, per transition |
|---|---|---|---|---|---|---|---|
| 1 | 32.3 ms | 9.60 ms | 128.3 ms | 7.8 | 63.8 ms | 2.0× | |
| 2 | 53.6 ms | 9.72 ms | 75.4 ms | 13.3 | 47.3 ms | 1.6× | |
| 8 | 187.4 ms | 10.94 ms | 37.1 ms | 27.0 | 32.2 ms | 1.15× | 6.1 ms |
| 32 | 740.2 ms | 16.69 ms | 28.4 ms | 35.3 | 27.4 ms | 1.03× | 2.2 ms |
| 64 | 1485.5 ms | 25.64 ms | 27.2 ms | 36.7 | 27.0 ms | 1.01× | 1.65 ms |

The update column is a taped evaluation and its backward for as many
transitions as the width, the action expert training (`FRT_TRAIN_FROZEN=paligemma.`).
Ten training forwards, the rollout without the schedule, take 6.7× the
rollout at width 8.

The loop, same process and window, the action expert training
(`tools/policy_loop.py --host`; sigma 0.1; the loop around the host's model
is the tool's, openpi ships no on-policy trainer):

| rollout width / minibatch | | rollout per sample | replay: elements that differ | log-ratio of a transition before any update, rms (ratio range) | update, prefix kept | update, prefix recomputed |
|---|---|---|---|---|---|---|
| 8 / 4 | engine | 37.0 ms | 0 of 115 200 | 0 (1, 1) | 51.8 ms | 147.9 ms |
| | host | 57.8 ms | 115 198 | 0.097–0.106 (0.80, 1.28) | 96.6 ms | 242.6 ms |
| | engine vs host | 1.56× | | | 1.87× | 1.64× |
| 32 / 8 | engine | 28.4 ms | 0 of 460 800 | 0 (1, 1) | 56.4 ms | 242.4 ms |
| | host | 41.4 ms | 268 265 | 0.020–0.029 (0.86, 1.28) | 95.4 ms | 357.9 ms |
| | engine vs host | 1.46× | | | 1.69× | 1.48× |
| 32 / 32 | engine | 28.2 ms | 0 of 460 800 | 0 (1, 1) | 82.6 ms | 876.4 ms |
| | host | 41.4 ms | 0 | 0 (1, 1) | 132.3 ms | 1049.1 ms |
| | engine vs host | 1.47× | | | 1.60× | 1.20× |
| 64 / 64 | engine | 27.2 ms | 0 of 921 600 | 0 (1, 1) | 122.7 ms | 2099.1 ms |
| | host | 40.3 ms | 0 | 0 (1, 1) | 228.1 ms | 2045.9 ms |
| | engine vs host | 1.48× | | | 1.86× | 0.97× |

With a LoRA adapter over the action expert (engine, 32 / 32): rollout 29.0 ms
per sample, replay 0 of 460 800, update 83.3 ms with the prefix kept and
855.8 ms recomputed.

Reading:

- **Replay.** The engine's log-ratio is exactly zero at every size. The
  host's is zero when the minibatch is the rollout's width, and nonzero
  otherwise (rms 0.10 per transition from width 8 to minibatches of 4, 0.02
  to 0.03 from 32 to 8, ratios out to 0.80 and 1.28), with its own key/value
  cache or without it.
- **Rollout.** 1.5–1.6× the host. A rollout is 85% prefix at width 32, and
  the prefix is the training forward's language-model half: its MLP GEMMs
  run at 82% of the device's bf16 peak, the same library in both engines, so
  what the engine gains is the rest (fused attention in the tower, fused
  norms and activations, no framework between kernels, the ten velocity
  steps). Against the per-shape heuristic, invariance costs 1–3% from width
  32 and more below it (the action expert's small GEMMs run an algorithm
  chosen for a wider call): 15% at 8, 2× for a single sample.
- **Update.** With the prefix kept an update is the action expert alone:
  1.65 ms per transition at 64, 1.6–1.9× the host given the same structure,
  and 8 to 17 times less than recomputing the prefix in either engine.
  Recomputing it, the engine is 1.5–1.6× the host at small minibatches and
  level with it at 64 (0.97×): that update is the joint training forward,
  whose cost at this size is the same GEMMs in both.
- **Against the host (sigma-level).** At a host rollout's (x, t) the engine's
  velocity is 3.1e-3 from the host's in relative rms, where the host is
  3.0e-3 from itself with every sample alone and 1.9e-3 on its training
  schedule; after ten steps the engine's actions are 1.2% from the host's
  rollout and the host's own single-sample actions 2.3%. The engine's
  gradients for the same cotangent have cosine 0.9984–0.99999 with the
  host's autograd (the lowest is the time MLP, which the host computes with
  TF32 and the engine in fp32).

## 6. Scope

- One device model and one cuBLAS release: the reference algorithm is the
  heuristic's answer for a fixed shape. Rollout and update in different
  processes are the same bits on the same library; across devices nothing is
  claimed (the cross-device gate of [EQUIVALENCE.md](EQUIVALENCE.md) applies).
- The plain tower (one frame), no soft prompt, bf16 streams, the full text
  layout. Cutting padded text columns changes the key extent of the
  attention products, so the layout is fixed per deployment.
- The kept-prefix update needs every prefix parameter frozen; other forms use
  `policy_forward` and recompute the prefix.
- The host arm is this tool's loop over openpi's model, at the host's default
  settings (eager attention, TF32 as its constructor leaves it).
- Not done: graph capture of the rollout, kernels for the action expert's
  small GEMMs (the cost of invariance at small widths), data-parallel
  rollouts, the deployment precisions of FlashRT's inference pipelines (the
  next target's work, see [ROADMAP.md](ROADMAP.md)).
