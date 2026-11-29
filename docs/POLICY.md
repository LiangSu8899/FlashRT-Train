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

`tools/hosts/openpi/rollout_mismatch_openpi.py` rolls openpi's PyTorch π0.5 out with its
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
row-wise product on one algorithm per operator, whatever the call's own row
count. `probe_row_invariance` measures the premise on every linear and
attention shape of the step, from one sample's rows to thirty-two samples',
first and last position: with the heuristic's own choice the rows differ at
most widths (27 of 60 linear cells); on one algorithm no row differs in any
cell. A call the pinned algorithm cannot run is an error, not a fallback.
Every other kernel of the forward reduces in a fixed order per row.

Which algorithm is pinned is a choice of speed, not of correctness, and it is
made per operator at a **reference width** in samples (8 by default,
`gemm_reference_width`): a linear over r rows per sample runs the algorithm
cuBLASLt's heuristic picks for r × 8 rows. The time conditioning (one row
per sample), the action expert (the action tokens) and the language model
(the prefix) each get the algorithm of their own row count at that width, so
a rollout or an update at the reference width runs exactly what the
heuristic would have picked and the other widths pay for running its choice.
The attention products keep one fixed reference (2048 query rows, batch 8):
a joint attention and its two halves are the same operator on different row
counts and must stay one family. Reference rows below 32 are raised to 32;
algorithms picked for fewer rows are special cases that refuse other row
counts.
A linear's input gradient in the backward (`dx = dy · W`) is a row from a
row like the linear itself and is pinned the same way, by the linear's rows
per sample; pinned at the batched products' reference instead, the few rows of
a per-sample conditioning ran an algorithm picked for thousands of rows in
batches.

**The update on the rollout's prefix.** For the forms that freeze the prefix
(the action expert trains, or adapters over it), a taped evaluation lays its
internals out as the training forward's state, and the step's own backward
runs on it along its frozen-prefix path. The kept prefix leaves the trainer
as flat records (19.9 MB per observation: thirty-six key and value tensors,
the action tokens' mask, the rotary tables) that a replay buffer stores and
hands back in any batch and order. An update never runs the vision tower and
the language model a second time.

## 3. Gates

`tests/native/pi05/test_policy_rollout` (and `test_width_invariance` for the
training forward itself); every row is "0 elements differ" on the A800:

| gate | statement | elements compared |
|---|---|---|
| width, training forward | a sample's prefix embeddings, mid-depth streams and action head output alone vs in batches of 2 to 8, three orders | 32 (batch, tensor) cells; with the heuristic all 32 differ |
| schedule | policy schedule vs training forward at the same x and t, batch 4 | 6 400 |
| width, policy schedule | a sample's velocity alone vs in batches of 2, 4, 5, 8 in other orders | 30 400 |
| replay | a ten-step rollout at width 4, its transitions in shuffled minibatches of 3 through the policy schedule, and through the training forward | 64 000 each |
| update | gradients of the kept-prefix update (prefix exported at width 4 in another order, imported at 3) vs the training step's backward | 548 769 856 (action expert); 1 352 704 (LoRA adapter) |
| loop, through the C ABI | `tools/pi05/policy_loop.py`: rollout at width W, every stochastic transition recomputed in minibatches of another size, prefix kept and recomputed | 115 200 (W 8) to 921 600 (W 64) |
| chunks | the schedule, width, replay and update gates and the training forward's width gate again with the language model's MLP run two samples at a time (`FRT_TRAIN_MLP_CHUNK_SAMPLES=2`): a chunk of a batch must read as its own samples, not as the batch | the same counts |
| accumulation | `tools/pi05/policy_accumulation.py`: a sum of one backward is that backward; two backwards accumulated are torch's `gA + gB` in each gradient's dtype, in either order; `zero_gradients()` starts over; under the in-place and the fp32-master AdamW | 430 098 464 (action expert) each |
| fused evaluation | `tools/pi05/policy_fused_check.py`: a rollout through the fused boundaries and the shared conditioning (below) vs the call-by-call evaluation, a trainer of each form in one process: the ODE and the stochastic sampler with its trace, eager and as a graph, the scheduled sampler, one evaluation at per-sample times, a rollout after an optimizer step; two layouts, widths 1 to 32 | every action and trace element of each case |

The training step's own digests are unchanged by the refactor that shares
the prefix embedding and the rotary tables between the two schedules.

A rollout's evaluations do not run the action expert launch by launch as the
taped evaluation of an update does. Two things are taken out of the per-step
path, neither changing a bit:

- **The conditioning, once per schedule.** The time MLP and the modulation of
  every adaptive norm depend on the times and the weights alone.
  `Step::policy_conditions` computes them for every (step, sample) in one pass
  before the first step, each linear declared as one row per sample
  (`Blas::SampleScope`), so it runs the algorithm of its per-step call and a
  row is that call's row. Under a GEMM choice that depends on the row count
  (the heuristic) the steps keep their own calls.
- **The work between two products, one launch each.** The gated residual, the
  row statistic and the adaptive norm are one kernel (a block per token row,
  the statistic's partial sums in the order `row_inv_rms` forms them); the
  rotation of the queries and the key with the placement of the key and the
  value behind the prefix's are another. A layer is 14 launches instead of 26.

`FRT_TRAIN_POLICY_FUSED=0` (read when a trainer is built) keeps the
call-by-call evaluation; the replay gate of the loop compares the fused
rollout with the taped forward in every iteration.

**The prefix pass runs the rows that hold tokens.** A batch's text columns
behind its last valid one are padding in every sample: no row attends them and
nothing reads their output. Under the invariant algorithms a row does not
depend on its call's other rows, so `policy_prefix` computes the language
model over the rows up to that column and the valid rows are the bits the
whole layout gives (the schedule, width, replay and update gates above run
with text of several lengths in one batch). The linears of the pass stay
declared at the whole layout's rows per sample (`Blas::UnitScope`): a linear's
pinned algorithm is the one picked at its rows per sample, and the rows a
batch computes must not pick another. `tools/pi05/policy_text_rows_check.py`
computes one observation beside a second whose prompt takes every length and
compares its feature and velocity with the whole layout's. The keys and values
keep the whole layout; the rows without a token (the columns cut, a sample's
own padding before them, an absent camera) are stored as zeros, so a record is
its sample's alone. `FRT_TRAIN_POLICY_TEXT_ROWS=all` computes every column,
and then stores what the padding rows computed. In the update the rotary
backward runs over the action rows (the rows written and read with a frozen
prefix), and `policy_import(store, rows=idx)` takes the records of a
micro-batch out of a device store in one copy.

**The reference width is a choice of speed.** Width invariance pins every
operator to the algorithm cuBLASLt picks for it at a reference width (8
samples unless `gemm_reference_width` says otherwise), and any reference keeps
the contract: a sample's bits do not depend on its batch. What the reference
decides is which widths run algorithms picked for them. A rollout far
narrower than the reference runs, in the prefix and in the sampler alike,
algorithms picked for several times its rows, and a single-sample decision
pays for it; a reference of 1 gives those widths the algorithms of their own
size and costs the wide ones a little. Rollouts and the updates that replay
them must share one reference (it is part of the arithmetic), so a loop picks
it for the widths it collects at, and a deployment that only serves single
observations picks 1. `tools/pi05/policy_fused_check.py --no-gates` under
`FRT_TRAIN_GEMM_REFERENCE_WIDTH` times the sampler by width for a candidate.

The batched products of an attention (Q Kᵀ and P V) are pinned apart from the
linears, at a row count of their own
(`FRT_TRAIN_GEMM_PRODUCT_REFERENCE_ROWS`, 256 unless set), because one
algorithm serves shapes that have nothing in common: a training batch's joint
rows, a rollout's prefix rows, and the action tokens' few rows, which every
velocity evaluation of every layer runs. Pinned for thousands of rows, the
two products were about half of a narrow rollout's sampler; pinned for a few
hundred they run the action tokens' rows near the speed of an unpinned call
and cost the long shapes a little: a training step under invariant GEMMs,
whose backward runs the same operators over a batch's joint rows, pays for it
(set the variable to 2048 for a run that is all such steps). Only the
strided-batch products of the language model's and the action expert's
attention are pinned there; every other product keeps the fixed reference.
`benchmarks/native/bench_policy_attention` times the two products at each of
those shapes for any list of references, and reports a reference whose
algorithm cannot run a shape.

## 4. The API

C ABI 20 (`native/api/flashrt_train.h`), wrapped by `flashrt_train.native.Trainer`:

| call | what it does |
|---|---|
| `policy_prefix(images, lang_tokens, lang_masks)` | the observation's prefix once; keys and values stay in the trainer |
| `policy_velocity(x, t, out)` | the velocity at any (x, t) against the kept prefix |
| `policy_sample(noise, actions, steps, sigma, step_noise, trace_x, trace_v)` | a rollout: Euler steps from t = 1, optionally the flow-SDE transition x + dt v + sigma eps, with every step's input and velocity recorded |
| `policy_sample_schedule(noise, actions, times, a, b, sigma, step_noise, trace_x, trace_v)` | a rollout on the host's schedule: x ← (a·x + b·v) + sigma·eps per step, each product and sum rounded on its own, so `a * x + b * v` in fp32 on the host is the mean's bits. The flow-SDE transitions of on-policy methods have this form |
| `policy_prefix_features(out)` | per observation, the mean over its real prefix tokens of the last hidden state the schedule computes: a value function's input (no gradient with the prefix frozen) |
| `set_policy_graph(on)` | `policy_sample`'s steps as one device graph, captured on the second rollout at a layout and replayed after that: the same bits |
| `policy_export(records)` / `policy_import(records)` | the kept prefix out as records; records of any batch and order in |
| `policy_import(store, rows=idx)` | the same from a store on the device: its records `idx` in that order, one copy instead of a gather and an import |
| `policy_forward_kept(x, t, v)` | the update's forward against the kept prefix (objective "policy", frozen prefix forms) |
| `policy_forward(images, lang_tokens, lang_masks, x, t, v)` | the update's forward from the observation (any form) |
| `policy_backward(d_v)` then `optimizer_step(lr)` | the backward from the host's d loss / d v; the loss is the host's (PPO surrogate, weighted regression, anything of v) |
| `set_gradient_accumulation(on)`, `zero_gradients()` | every backward adds its gradients to a running sum in each gradient's dtype, the host's `.grad +=`; the optimizer step uses the sum and `zero_gradients()` starts the next. A global batch too large for one backward is then one step over several micro-batches, the loss scaled by the host. In a group (`set_comm`) each rank accumulates its own micro-batches, any number of them, and the optimizer step, called on every rank, reduces the sums once: the ranks may hold unequal shares of a global batch, each scaling its loss by world / (the global batch) |
| `state_bytes(i, which)`, `state_range(i)`, `read_state` / `write_state`, `optimizer_steps`, `reset_optimizer_state()` | the optimizer's state of a parameter (AdamW's two moments and, with fp32 master weights, the master copy), the bytes of it this trainer holds (all, or a rank's slice of a sharded optimizer) and the step count: with `read_param_bytes` / `write_param_bytes`, everything a checkpoint needs to resume on the same bits, moved in ranges through host memory |
| `flow_log_prob(v, x, x_next, coef, n, horizon, dims, rows, elements, log_prob)` | the log-probability of the schedule's stochastic step x' ~ N(a·x + b·v, s²) over the scored part of the chunk: element by element, and a row's elements added pair by pair in a fixed order, so a row's sum does not depend on the rows beside it. `x_next` and `coef` belong to a store and are read through `rows` |
| `flow_ppo_backward(v, x, x_next, coef, old_log_prob, advantage, weight, n, cotangent, horizon, dims, clip, scale, rows, stats)` | PPO's clipped surrogate over those log-probabilities and its gradient at v, what `policy_backward` takes: every operation rounded on its own in fp32, in the order a tensor framework's autograd walks the same expression, a tie between the two branches giving each half. The per-decision readings (loss, clipped, old − new) stay on the device until the host reads them |
| `native.ValueHead(trainer, dim, hidden, init)`: `values`, `backward`, `zero_gradients`, `step`, `read` / `write`, `steps` | a critic head on the trainer's device: an fp32 MLP on the prefix features, its clipped Huber loss, gradients accumulated over micro-batches, AdamW with clipping. A row's value is the same bits alone or in any batch |
| `device_alloc` / `device_free`, `copy`, `zero`, `gather_rows` / `scatter_rows`, `images_to_model`; `native.host_alloc` / `host_free` | what a host without a tensor framework needs: memory on the trainer's device (wrapped by `flashrt_train.device.Array`), copies either way, rows of a store by index, camera pixels as the model's images, page-locked host memory |
| `native.profile_reset()`, `native.profile_report(per)` | with `FRT_TRAIN_SYNC_PROFILE` set: wall time by range and by leaf operation since the last reset, each closed by a device synchronization, for a host that drives the engine call by call |

The engine owns the forward, the backward and the optimizer; the host owns
the environment, the noise, the loss and the replay buffer. A host with a
tensor framework forms any loss of v there and hands back its gradient; a
host without one uses the engine's (`flow_ppo_backward`), which is that
framework's arithmetic for the flow-SDE surrogate, bit for bit
(`tools/pi05/policy_update_check.py`). After
`optimizer_step` the next `policy_prefix` runs on the updated weights:
rollout and update share the parameters, nothing is copied or reloaded.

## 5. Readings

A800, one GPU, π0.5 base checkpoint, synthetic observations, ten steps;
engine at `2cf615b` with invariant GEMMs at the default reference width of 8
samples; medians, read on 2026-11-28; the data is in
`benchmarks/a800/policy.json`, the commands in [USAGE.md](USAGE.md) § 6.

Rollout by width (`test_policy_rollout`; the heuristic column is the same
schedule without width invariance, the fixed-reference column pins every
operator at 2048 rows, `gemm_reference_width = 0`):

| width | prefix | velocity, per step | rollout per sample | samples/s | per sample with the heuristic | cost of invariance | per sample at the fixed reference | kept-prefix update, per transition |
|---|---|---|---|---|---|---|---|---|
| 1 | 35.8 ms | 5.33 ms | 89.1 ms | 11.2 | 63.2 ms | 1.41× | 121.5 ms |  |
| 2 | 58.8 ms | 5.47 ms | 56.7 ms | 17.6 | 46.8 ms | 1.21× | 72.4 ms |  |
| 8 | 180.8 ms | 7.09 ms | 31.5 ms | 31.8 | 32.4 ms | 0.97× | 36.4 ms | 2.71 ms |
| 32 | 706.5 ms | 14.40 ms | 26.6 ms | 37.6 | 27.6 ms | 0.96× | 27.7 ms | 1.46 ms |
| 64 | 1424.9 ms | 25.94 ms | 26.3 ms | 38.0 | 27.0 ms | 0.98× | 26.9 ms | 1.28 ms |

Widths 8 to 64 are the median of three passes, 1 and 2 the second of two (the
first pass read width 1 at 98.0 ms per sample, its prefix at 44.0 ms). The
update column is a taped evaluation and its backward for as many transitions
as the width, the action expert training (`FRT_TRAIN_FROZEN=paligemma.`;
4.44 ms per transition at width 4). With a LoRA adapter over the action
expert the rollout is 32.8 / 27.2 / 26.6 ms per sample at widths 8 / 32 / 64
and the kept-prefix update 3.76 / 1.65 / 1.34 ms per transition. Ten training
forwards, the rollout without the schedule, take 7.8× the rollout at width 8.

The sampler as a device graph (`set_policy_graph`, `tools/pi05/policy_sampler_graph.py`;
ten velocity steps with the trace, without the prefix):

| width | eager | as a graph | |
|---|---|---|---|
| 1 | 39.2 ms | 35.3 ms | 1.11× |
| 2 | 40.7 ms | 36.7 ms | 1.11× |
| 8 | 54.4 ms | 49.9 ms | 1.09× |
| 32 | 127.3 ms | 119.3 ms | 1.07× |

A replayed rollout is the eager one bit for bit (actions and trace, the ODE
and the stochastic sampler, the first replay and later ones, on a new
observation of the same batch, after an optimizer step; the action expert
and the LoRA form). The gain is small because the launches were not the
cost: as a graph, with no host between its kernels, a velocity step at width
1 still takes 3.5 ms. What a single sample pays for is the
number of kernels in a dependent chain and the 50-row GEMMs, not their
dispatch.

The loop, same process and window, the action expert training
(`tools/pi05/policy_loop.py --host`; sigma 0.1; the loop around the host's model
is the tool's, openpi ships no on-policy trainer; every time is the median
the tool prints, 3 rollouts and 8 updates):

| rollout width / minibatch | | rollout per sample | replay: elements that differ | log-ratio of a transition before any update, rms (ratio range) | update, prefix kept | update, prefix recomputed |
|---|---|---|---|---|---|---|
| 8 / 4 | engine | 29.8 ms | 0 of 115 200 | 0 (1, 1) | 24.7 ms | 126.0 ms |
| | host | 57.1 ms | 115 198 | 0.096–0.097 (0.79, 1.29) | 90.3 ms | 229.8 ms |
| | engine vs host | 1.91× | | | 3.65× | 1.82× |
| 32 / 8 | engine | 26.0 ms | 0 of 460 800 | 0 (1, 1) | 29.1 ms | 218.0 ms |
| | host | 42.1 ms | 257 991–268 265 | 0.019–0.029 (0.89, 1.28) | 96.3 ms | 351.2 ms |
| | engine vs host | 1.62× | | | 3.31× | 1.61× |
| 32 / 32 | engine | 26.1 ms | 0 of 460 800 | 0 (1, 1) | 57.2 ms | 828.6 ms |
| | host | 42.2 ms | 0 | 0 (1, 1) | 133.4 ms | 1068.8 ms |
| | engine vs host | 1.62× | | | 2.33× | 1.29× |
| 64 / 64 | engine | 25.9 ms | 0 of 921 600 | 0 (1, 1) | 97.9 ms | 2078.2 ms |
| | host | 40.8 ms | 0 | 0 (1, 1) | 227.3 ms | 2073.6 ms |
| | engine vs host | 1.57× | | | 2.32× | 1.00× |

The first two rows were read twice and the second reading is given (each
run started once the machine's load had settled); the first read the engine
within 3% and the host within about 8% of it (the host at 8 / 4: rollout
61.5 ms, updates 92.2 and 239.3 ms; at 32 / 8: updates 94.2 and 379.4 ms). The 64 / 64 row was
read twice as well: 96.8 against 227.6 ms with the prefix kept, 2090.6
against 2086.1 ms recomputed.

With a LoRA adapter over the action expert (engine, 32 / 32): rollout 26.7 ms
per sample, replay 0 of 460 800, update 57.3 ms with the prefix kept and
839.0 ms recomputed.

The on-policy loop's pieces in the form the LIBERO example runs
(`tools/pi05/policy_bench.py`: two camera slots, 40 text tokens, five sampler steps
with one stochastic step and the trace, a fine-tuned checkpoint, micro-batches
of 64 transitions; each piece synchronized, the median of three runs):

| width | prefix | sampler | a decision | per environment | a micro-batch: rows, forward, loss, backward | per transition | clip and AdamW |
|---|---|---|---|---|---|---|---|
| 8 | 114.3 ms | 15.7 ms | 130.3 ms | 16.3 ms | | | |
| 32 | 414.6 ms | 27.5 ms | 443.2 ms | 13.9 ms | 30.6 ms = 1.07 + 9.71 + 0.08 + 19.77 | 0.48 ms | 8.8 ms |
| 64 | 824.8 ms | 42.3 ms | 868.1 ms | 13.6 ms | 30.7 ms | 0.48 ms | 8.8 ms |

A decision is the prefix, the sampler and the records' export; the prefix
pass runs the rows that hold tokens (section 3), here at most 24 of the 40
text columns. A micro-batch's records come straight from the store's rows.

Reading:

- **Replay.** The engine's log-ratio is exactly zero at every size. The
  host's is zero when the minibatch is the rollout's width, and nonzero
  otherwise (rms 0.10 per transition from width 8 to minibatches of 4, 0.02
  to 0.03 from 32 to 8, ratios out to 0.79 and 1.29), with its own key/value
  cache or without it.
- **Rollout.** 1.6× the host at widths 32 and 64 and 1.9× at 8. A rollout
  is 83% prefix at width 32, and the prefix is the training forward's
  language-model half: its MLP GEMMs run at 82% of the device's bf16 peak,
  the same library in both engines, so what the engine gains is the rest
  (fused attention in the tower, fused norms and activations, no framework
  between kernels, the rows without a token left out, the ten velocity
  steps).
- **The cost of invariance.** None from the reference width up: at 8, 32
  and 64 samples the pinned algorithms are the heuristic's own or as fast.
  Below it the action expert's 50-row GEMMs and the attention products run
  an algorithm chosen for a wider call: 1.2× at two samples, 1.4× at one.
  With one fixed row count for every operator, the first form of this
  schedule, the cost is 1.13× at width 8 and 1.9× for a single sample.
- **Update.** With the prefix kept an update is the action expert alone:
  1.28 ms per transition at 64 as a taped evaluation and its backward, 0.48 ms
  in the loop's micro-batches over their shorter prefix (two cameras, 40 text
  columns); 2.3× to 3.7× the host given the same structure, and 5× (minibatches of 4) to 21× (64) less than recomputing the
  prefix. Recomputing it, the engine is 1.8× the host at minibatches of 4,
  1.6× at 8, 1.3× at 32 and level with it at 64: that update is the joint
  training forward, whose cost at this size is the same GEMMs in both.
- **Against the host (sigma-level).** At a host rollout's (x, t) the engine's
  velocity is 3.0e-03 from the host's in relative rms, where the host is
  2.9e-03 from itself with every sample alone and 1.9e-03 on its training
  schedule; after ten steps the engine's actions are 1.3% from the host's
  rollout and the host's own single-sample actions 2.3%. The engine's
  gradients for the same cotangent have cosine 0.9980–0.99999 with the
  host's autograd (the lowest is the time MLP, which the host computes with
  TF32 and the engine in fp32).

### On an H100 (`cuda_sm90`)

One H100 PCIe 80 GB, the engine at `5cf9830` built for `cuda_sm90` (the native pipeline's arithmetic, [EQUIVALENCE.md](EQUIVALENCE.md)), the same
tools and settings as above, 2026-11-29; the machine and its caveats are in
[BENCHMARKS.md](BENCHMARKS.md) § 7. Data:
[benchmarks/h100/policy.json](../benchmarks/h100/policy.json).

| width | prefix | velocity step | rollout per sample | heuristic's algorithms | one fixed reference | update on the kept prefix, per transition |
|---|---|---|---|---|---|---|
| 1 | 21.6 ms | 3.07 ms | **52.3 ms** | 47.8 | 59.8 | |
| 2 | 32.0 | 3.95 | **35.7** | 33.9 | 39.6 | |
| 8 | 111.1 | 6.09 | **21.5** | 22.3 | 22.8 | 3.00 ms |
| 32 | 457.7 | 11.99 | **18.1** | 18.5 | 18.2 | 1.62 |
| 64 | 957.4 | 21.62 | **18.3** | 18.7 | 18.0 | 1.31 |

With a LoRA adapter over the action expert: rollout 23.0 / 19.0 / 18.9 ms per
sample at width 8 / 32 / 64, update 3.33 / 1.65 / 1.35 ms per transition. Ten
velocity steps as a graph: 31.5 → 25.0 ms at width 1, 53.2 → 45.9 at 8,
111.8 → 106.7 at 32.

The loop next to the host's (rollout per sample; one update on the kept
prefix; one with the prefix recomputed):

| width / minibatch | engine | openpi PyTorch | engine vs host |
|---|---|---|---|
| 8 / 4 | 21.9 ms; 23.1 ms; 93.1 ms | 47.4; 136.9; 242.1 | 2.16×; 5.93×; 2.60× |
| 32 / 8 | 18.9; 27.1; 150.9 | 31.2; 136.3; 308.6 | 1.65×; 5.03×; 2.05× |
| 32 / 32 | 18.6; 48.9; 548.1 | 31.1; 135.8; 785.9 | 1.67×; 2.78×; 1.43× |
| 64 / 64 | 18.4; 84.0; 1123.5 | 30.3; 170.7; 1516.0 | 1.65×; 2.03×; 1.35× |

The host's columns are the readings of the earlier window (the same tools,
the same day); the engine's are one reading of this build.

On this card and library the host's replay returns its own rollout at these
widths (0 of 115 200 to 921 600 elements differ), where on the A800 it does
not (section 1): the mismatch is a property of the host on a device and a
library, not of the model. The engine's replay is zero on both by
construction. At 64 / 64 with the prefix recomputed the update is a whole
training step at batch 64 inside the tool's 24 GiB arena, where the engine
recomputes most of what it would keep; the kept-prefix update is the loop's.

The loop's pieces as the LIBERO example runs them (`tools/pi05/policy_bench.py`,
micro-batches of 64): a decision at width 32 is 316.7 ms, 9.9 ms per
environment; a micro-batch is 30.4 ms, 0.48 ms per transition. At width 64 a
decision is 615 ms, at width 8 92 ms. These are slower than in the arithmetic
of `cuda_sm80` on this card (the update by about half): the stated attention's
backward over the kept prefix keys is the cost, and it is the next work on
this target.

FlashRT's own H100 pipeline in its `train_isomorphic` arithmetic computes
these rollouts bit for bit, the stochastic sampler's trace included: a call
is 25.4 ms at three views and horizon 50 (23.7 ms in its
deploy arithmetic), so a rollout served at that speed is the one the update
recomputes.

## 6. Behind FlashRT's Pi0.5 frontend

[FlashRT](https://github.com/flashrt-project/FlashRT) (branch
`feat/pi05-sm80-train-isomorphism`) serves this schedule as
`Pi05TorchFrontendIsomorphic`: prompts and camera frames in, actions and the
denoise trace out, the trainer attached. Its own BF16 pipeline runs on the
same A800 next to it (three views, horizon 50, ten steps; per sample):

| batch | FlashRT native BF16 | this schedule through the frontend |
|---|---|---|
| 1 | 38.8 ms | 90.1 ms |
| 8 | 26.1 ms | 29.2 ms |
| 32 | 26.2 ms | 24.9 ms |

The native pipeline is the faster one for a single sample (one captured
graph, fused kernels, time conditioning precomputed) and owns its
arithmetic: this forward at a native rollout's recorded states differs from
it in every element, 0.56–0.60% in relative rms, a log-ratio of rms
0.11–0.24 per transition at sigma 0.1 and ratios from 0.49 to 1.83 before
any update. Through the isomorphic frontend no element differs at widths 1,
8 and 32, and four processes give one digest. FlashRT's
`docs/pi05_isomorphic.md` has the check.

## 7. Scope

- One device model and one cuBLAS release: the reference algorithm is the
  heuristic's answer for a fixed shape, and one `gemm_reference_width`. Rollout and update in different
  processes are the same bits on the same library; across devices nothing is
  claimed (the cross-device gate of [EQUIVALENCE.md](EQUIVALENCE.md) applies).
- The plain tower (one frame), no soft prompt, bf16 streams, the full text
  layout. Cutting padded text columns changes the key extent of the
  attention products, so the layout is fixed per deployment.
- The kept-prefix update needs every prefix parameter frozen; other forms use
  `policy_forward` and recompute the prefix.
- The host arm is this tool's loop over openpi's model, at the host's default
  settings (eager attention, TF32 as its constructor leaves it).
- A linear's reference follows its rows per sample, which the step declares
  (its batch on entry, a chunk's samples inside a chunked loop). A forward
  that runs a product over part of a batch without declaring it would pin
  the wrong algorithm for that width; the chunk gate and the loop at a
  width above the chunk (32 / 8) are what catch it.
- The sampler graph holds one layout (batch, steps, sampler, trace) at a
  time; alternating widths recapture. It reads the parameters where they
  are, so an optimizer step needs no recapture.
- Not done, and what a single sample's 2.3× over FlashRT's native pipeline
  is made of: the action expert's step as fewer kernels (its norms, rotary
  and copy steps fused the way the training forward's bits allow), a cache
  of the time conditioning across rollouts (about a tenth of the step by a
  synchronized profile; it needs the parameters versioned), kernels for the
  50-row GEMMs. Also not done:
  data-parallel rollouts, the deployment precisions of FlashRT's inference
  pipelines (the next target's work, see [ROADMAP.md](ROADMAP.md)).
