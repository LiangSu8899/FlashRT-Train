# The language-model policy's pipeline

One native pipeline for a vision-language model that acts by writing text (the
Qwen3.5 family: Gated DeltaNet layers with a full attention layer every few, a
multi-token-prediction draft head, an fp32 image tower), trained on its own
rollouts in simulation. Rollout, update and the loop between them are this
repository's code; the simulators and the tasks' protocol are the environment
family's. The recipe implemented is one published recipe's (GRPO groups, the
DAPO filter, REINFORCE with score centering, AdamW), with no trainer framework
around it. Why the project owns this layer: [DIRECTION.md](DIRECTION.md).

## The pipeline's card

The card's format and the contract behind it: [PIPELINES.md](PIPELINES.md). The small models its checks run on are made
from nothing by `tools/sandbox/make_lm_models.py`, and `tools/sandbox/gates.py` runs the checks ([USAGE.md](USAGE.md) § 9).

| | |
|---|---|
| Contract | the arithmetic below; one profile, `fp32_stream`, with the image tower in fp32 |
| Native pipeline | `flashrt_train/lm/`: the binding (`__init__.py`), the serving loop (`serve.py`), the tower's processor (`vision.py`), the loop (`rl/`) |
| Host entries | none on the update side. On the rollout side `flashrt_train/hosts/verl/` puts the decoder behind the call a trainer framework makes to its serving engine; `hosts/vllm/` and `hosts/transformers/` are references to measure against |
| Roles in the C ABI (`native/api/flashrt_lm.h`) | version: `frt_lm_abi_version`. Load: `frt_lm_create`, `frt_lm_vision_create`. Sampling: `frt_lm_step`, `frt_lm_propose`, `frt_lm_fork`. Scoring again: `frt_lm_score`, `frt_lm_score_at`, `frt_lm_update_forward`. Update: `frt_lm_update_backward`, `frt_lm_vision_backward`, `frt_lm_optimizer_step`. State: `frt_lm_optimizer_save`. Weights to the next rollout: written back by the optimizer's step, or another decoder's taken (`frt_lm_copy_weights`, `frt_lm_vision_copy_parameters`). Devices: a model cut in shares; replicas (`frt_lm_optimizer_add_replica`) and the batch's order (`frt_lm_optimizer_set_ordered`, `frt_lm_update_set_place`, `frt_lm_optimizer_take_tower`, `frt_lm_optimizer_end_place`) |
| Stages | update step, rollout, loop: native. Simulators and the tasks' protocol: the environment family's. No data path: the trajectories are the loop's own |
| The loop's imports | numpy and `tokenizers`; `safetensors` to read a draft list. torch and PIL only with `--vision host`, a comparison |
| Targets | `cuda_sm80`: every check of this page. `cuda_sm90`: the kernels' tests and the small models' checks pass on one H100, its forms timed there on a random model of the checkpoint's shapes (`benchmarks/h100/lm.json`); a run of the checkpoint itself has not been made there |
| Not built | the last section |

```
        Collector (flashrt_train/lm/rl/rollout.py)           update_step (lm/rl/update.py)
 sims <-> chat/protocol <-> Server <-> Rollout  --trajectories-->  Update -> Optimizer -> Rollout's weights
                                       (native/models/qwen3_5)                            (the next rollout)
```

## Arithmetic

The profile is `fp32_stream`: the residual stream is fp32, every half layer's
output is bf16 and is added to it in fp32, products take bf16 operands and sum
in fp32, norms and softmaxes sum in a fixed order. The image tower computes in
fp32 from fp32 weights. A row's result depends on the row and its session only:
the products run one algorithm per shape whatever the rows of a call (width
invariance), so a trajectory scored again, alone or in other company, gets the
bits it was sampled with. A call of many rows may run another of cuBLASLt's
ranked algorithms for its own shape when that algorithm sums along the inner
dimension as the pinned one does (the same split, reduction and inner tile); the
plan's first call checks it against the pinned algorithm's bits and keeps the
pinned one where they differ. A row's bits follow the order of its sums, not the
tile of outputs a block computes. A call of few rows (the decode's) may run the
engine's own product instead (`kernels::few_rows_linear_bf16`), which sums in
the order of the pinned algorithm when that algorithm is of split-K 1: one
accumulator along the inner dimension in chunks of 16, or two when the
algorithm slices it over two warps (each the first or the second half of every
tile of 64). The plan's first call finds the order that gives the pinned
algorithm's bytes and keeps the faster of the two by time.

A model can be cut in two or four shares, one per device (heads, the MLP's
width and the vocabulary divided among them; four need head counts that divide
by four); the cut is part of the arithmetic, the devices are not: the shares on
one device give the bits of as many devices. A sum across shares adds their
partial results in the shares' order. Four shares are on four devices with peer
access between them all, or all on one device.

Several replicas (decoders of the same checkpoint and cut, on devices of their
own) are not part of the arithmetic either. A trajectory's draws are seeded by
the trajectory, so it gets the same tokens on any replica. The update in the
batch's order adds a parameter's gradients trajectory by trajectory in one
order of the batch, its kept trajectories by their rows, shortest first (of
equal rows, by their places in the step's list, not by which ended first),
whatever replica computes each and whenever it hands them over: the step is the
same bits on one replica and on several. It is an arithmetic of its own beside
the update without the order (which adds in the batch's given order, and sums the
tower's gradients on its device across trajectories, where the order takes them a
trajectory at a time).

## Rollout

`Rollout` (`native/models/qwen3_5/rollout.h`) holds sessions. A session owns its
state: the attention layers' keys and values in blocks of a shared pool, the
Gated DeltaNet layers' recurrent state and convolution carry. A call gives rows
to sessions (a piece of a prompt, the next token of a stream) and samples the
streams' next tokens; a turn computes its new tokens and nothing else. The
sampler draws by Gumbel maxima from addressed randomness (a session's seed and a
token's position), and keeps per token the k most probable tokens of its
distribution and their log-probabilities (the head the update's score centering
reads). The draft head proposes tokens that the next call verifies with sampled
drafts; what is emitted is distributed as the model's own tokens. Calls of a
recurring shape are captured as graphs and replayed, up to a number of rows that
is the target's choice (`FRT_TRAIN_LM_GRAPH_ROWS`; `FRT_TRAIN_LM_GRAPHS_KEPT`: the
shapes whose graphs are kept).

The attention layers read the pool through a paged kernel: the query heads of a
key/value head and a session's query tokens share one pass over its keys, and a
long context is cut into chunks of keys with a partial result each, merged in
chunk order. The chunk's length is part of the arithmetic (the update's forward
scores with the rollout's); the rows a block takes, its tiles, and the order the
blocks take the chunks are not.

`lm.serve.Server` is the loop's view of the sessions: requests, prefix reuse
across a conversation's turns, the room in the pool. `lm.vision.Tower` is the
processor in numpy and the native tower (`vision.h`). A tower can have copies on
other devices (`helpers`), which share an encode's images and a backward's
groups of images with it, a thread each: an image's rows are the image's alone,
and a group's gradients, computed from zero, are added to the tower's in the
groups' order, which is what the tower alone does. The copies take the tower's
weights whenever those have changed.

## The update step

`Update` (`update.h`) computes the gradient of a trajectory's loss through every
weight, a trajectory at a time.

- **Forward.** The trajectory is given to an empty session through the rollout's
  own forward, a chunk at a time, with taps at the stream's boundaries; it
  scores the sampled tokens and the sampler's head's tokens. With a stride k only
  every k-th layer's input is kept, in host memory or in a file
  (`set_boundary_dir`), and each span of k layers is computed again in the
  backward by the rollout's span mode: the same bits as the whole forward, so the
  gradients do not depend on the stride. A span's last layer is computed through
  its mixer half only (its output is the next span's kept input); the next span's
  input is read from the file (or host memory) while a span is computed, and goes to the device a
  call's rows at a time beside the span's calls; the span's Gated
  DeltaNet layers hand their states before every call and their rows to the
  backward, which then has no pass over the calls of its own. Kept boundaries in
  host memory are laid out as the file's and go the same way, by copies. With
  the boundaries in a file or so in memory the forward also keeps the mixer
  output of an attention
  layer that ends a span, so the span does not compute that layer again (its
  middle boundary is its input plus the kept output, the forward's own add). The
  forward's calls take more rows where the devices have room: with the
  boundaries in memory, and with them in a file when every share's device holds
  the wider call's arena (sized from the first call's high-water mark) and a
  margin; the arenas go back to their first size for the backward. A row's bits
  do not depend on its call's rows.
- **Loss** (`lm/rl/loss.py`). Advantages within a group, `(r - mean) / (std + eps)`;
  groups whose rewards do not vary are dropped; every generated token of the batch
  weighs the same. Per generated token the loss is
  `A (-log p(a) + sum_h sg[q_h - rho p_h] log p_h) / N` over the sampler's head
  (q the sampler's probabilities, p the scored ones, rho the tails' ratio). Its
  gradient at the logits is a multiple of the distribution plus a few places,
  the form the head's backward takes. When the scores carry the sampler's bits,
  the centering's residuals are zero.
- **Backward.** From the head through every layer from the last, a half layer at
  a time: the stream's adjoint fp32, a half's output adjoint rounded to bf16 as
  its output was, products of bf16 operands with fp32 sums. The MLP half chunk by
  chunk; the attention half with the layer's keys and values for the whole
  trajectory and the chunks from the last; the Gated DeltaNet half from its state
  kept before every chunk, the recurrence's backward by state column in the
  forward's sum order, a chunk's history (the part that reads only its rows and
  its state before) on a second stream while the chunk after it runs its rule.
  The history and the rule run in staged kernels that hold a chunk of rows'
  inputs in shared memory and keep the history every few rows, the history's
  with a state column over eight threads (`FRT_TRAIN_LM_HISTORY_EIGHT=0`: over
  four); the column kernels before them give the same bits and stay behind a
  switch.
  The attention runs in three fused kernels (the forward of every row
  with its log-sum-exp and the row's sum of the output times its adjoint, then
  the keys' and values' adjoints by key block, the queries' by query block),
  without the [heads, rows, keys] arrays, every sum in a fixed order. Each
  kernel has a few loop forms (unrolling, the next block's loads issued ahead)
  that take the same operands in the same order, so the same bits; the default
  is the form measured fastest, and a switch chooses any other. The
  projections' weight gradients take a group of calls a product (the MLP's and
  the head's calls are that wide; the attention's and the Gated DeltaNet's
  adjoints of a group are gathered first, and so are a Gated DeltaNet layer's
  rows when they are computed again rather than handed over by its span: which
  of the two a layer takes hangs on the device's free memory, its gradients do
  not). The shares run at once and meet once per half layer
  through events. A layer's gradients, once whole, are summed for the global
  norm and handed to the optimizer, and their memory reused.
- **The tower.** The image rows' adjoint goes back through the tower
  (`Vision::backward`): its forward again a few images at a time with every
  block's input kept, then every block's inside again in its backward, the
  position table's gradient through the grid's bilinear weights.

## The optimizer

`Optimizer` (`optimizer.h`) is AdamW as torch's foreach implementation runs it,
every operation rounded to fp32, on fp32 masters, after the gradients' global
norm is clipped. Every parameter keeps its provenance in the checkpoint (which
tensor, which rows and columns, where in the rollout's stacked or cut layout),
so the masters are read from the checkpoint exactly and a step's result can be
saved as a checkpoint a new rollout loads to the same weights. A step writes the
masters back rounded as the rollout holds them (bf16 to nearest even; the norms'
fp32 copies; the draft head's rows of the output projection). The tower's
parameters are fp32 and are their own masters.

Where the states live: the gradients accumulate in host memory (a host thread
adds them as their copies arrive from the devices); the masters and the two
moments in host memory or in files on a local disk, read and written a slice at
a time with direct I/O while the devices compute the slices. With the states in
files the gradients take a budget of host memory (`--grad-host-gb`: a figure, or
what the container's limit leaves after its unreclaimable use); the rest
accumulate in a fourth file beside the states, each slice read, added and
written back as it arrives, and the step reads them with the masters. With a
budget of a share's device memory (`--grad-device-gb`) the parameters that share
alone holds may accumulate there instead, added on the device as their gradients
are made; the step takes them by a device copy. Every placement adds the same
values in the same order: the same bits. A step reports its first-order change of the loss (the gradients times the change of the weights
the rollout computes with), which a check reads against the batch scored again.

With every state in host memory the step runs on the devices of all the replicas
at once: the states are page-locked once, each slice goes from them to the
device with the fewest elements so far, whether it holds the parameter or not,
and back (`FRT_TRAIN_LM_STEP_SPREAD=0`: to the devices that hold it in turn),
the device rounds the new weights and copies them, over the link, to the shares
that hold the parameter, and sums the slice's first-order change in the host's
pieces and order. That sum is a chain over the elements that changed; where most
did (a tower's fp32 parameters) it adds every element's product, an unchanged
one's a zero (`FRT_TRAIN_LM_AFTER_DENSE`, from how many of 32, default 8; 0:
never). The same bits as the slices through host stages (the states in files, or
gradients on a device), which run on one replica's devices. The towers'
parameters are written from their masters once every slice is back
(`FRT_TRAIN_LM_TOWER_AFTER=0`: a tower slice's as soon as it is back, which held
its device's queue a slice at a time); `FRT_TRAIN_LM_UPDATE_REPORT` prints each
device's slices, bytes, finishing time and seconds by phase (copies in, kernels,
weights out, copies out). The global norm sums every state's pieces of 4M
elements on one pool of host threads (`FRT_TRAIN_LM_NORM_THREADS`, default 64;
0: a state at a time), each piece in order and the pieces in order: the same
bits.

The replicas: `add_replica` gives the optimizer another decoder (and its
tower); every step writes its weights too. In the batch's order (`set_ordered`)
a gradient comes with its trajectory's place in the batch (the update's
`set_place`); a parameter takes a place's pieces once the place before is over
for it, the pieces of one place coming from one thread in its backward's order
and being over when the group they were handed in is settled (or the place ends),
and a replica that comes early waits for its turn. The gradients stay in host
memory. A step ends the batch's places: the next one's order starts at place 0
again.

## The loop

`flashrt_train.lm.rl.train`: a `Collector` runs a step's groups of trajectories
to their ends (the simulators in processes of their own; a trajectory's episode
is replayed from its native actions, so a lost call restarts that trajectory
only); the server forgets its sessions; `update_step` runs the update on the
same decoder; the server forgets again and the next step's rollouts run the new
weights. The rollout's records and the update's scores are one forward, so
nothing is scored twice for an old policy. A finished trajectory keeps its
frames, not its image rows: the update encodes them again with the same tower
and pixels (the same bits), so no batch of fp32 rows is held in host memory
beside the optimizer's gradients.

With several replicas (`--devices 0,1;2,3;...`) the collector runs a lane a
replica, a thread each, over one pool of simulators: a lane takes the step's next
trajectory when one of its sessions is free. The update is `update_step_ordered`:
every replica takes the batch's next place when it is free and encodes that
trajectory's frames with its own tower, and the optimizer adds the gradients in
the batch's order. `--ordered` runs that update on one replica, the reference of
several. A replica's tower works on a thread of its own
(`FRT_TRAIN_LM_TOWER_BEHIND=0`: in the replica's thread): the next trajectory's
frames encoded, then this one's adjoint back through the tower and its gradients
taken at its place, while the replica's decoder runs the next trajectory. The
tower has a copy on each of the replica's devices (`--tower-devices first`: on the
first alone), so its work is spread as the decoder's is; the bits are the same. A
trajectory's draws are seeded from its step's tag and its place in the step
(a CRC-32 of the tag: the same in every process).

While trajectories run, the frames a simulator returned go through the tower on a
thread beside the loop, and the answer to them is asked for once their rows are
there (`--tower-behind off`: between the decoder's steps, which every answer in
progress then waits for). The tower queues a block at a time, so a step waits for
at most one. A trajectory's draws are its own, so its tokens are the same.

A batch is over when its last trajectory is. With one sampling replica the
trajectories of the tasks that generated most when they last ran start first
(`--start-order`, default `longest`; `given`: the list's order), so that one that
runs to its budget does not start when a first one's session is free. The lengths
are of the process's own earlier batches: a task not run yet counts as the mean of
the others, and the first batch starts in the list's order. The batch keeps the
list's order and the draws their seeds: the same bits. Several sampling replicas
start in the list's order.

`--pipeline on` (the fixed-version pipeline): the first replica of `--devices`
samples, the others train, at once. Step k's update (batch k, from w_{k-1} to w_k)
runs while batch k + 1 is sampled with the weights the sampler holds, w_{k-1};
batch 1 is sampled alone first. Batch k is sampled with w_{k-2} and trained from
w_{k-1}: one version behind from the second step on, the loss as it is (the score
centering against the sampler's recorded heads, no importance weights). Which
weights a batch is sampled with is fixed by its step, not by which side ends
first, so a run's bits are those of `--pipeline serial` (the same steps one after
the other). With `--join on` (the default) the sampler is one of the optimizer's
replicas too: once its batch is over it takes the update's next places (it holds
w_{k-1}, the weights the update computes its gradients at), and the step writes
its weights as the trainers' and waits for its batch to end. With `--join off`
the trainers update alone and the sampler takes their weights after the step
(`Decoder.copy_weights_from`, `Vision.copy_parameters_from`). The step's record
carries the slot's times (`pipeline`: the update, the next batch, who waited, the
places the sampler took).

## What lives where

| | |
|---|---|
| each device | its share's weights; the attention caches (made again, for the update's time, for its longest trajectory); the update's arrays: `2 k + 1` stream boundaries, the adjoint, a half layer's inputs and adjoints, a layer's gradients |
| host memory | the gradient accumulators; the batch's frames; with a stride and no boundary directory, the kept boundaries; with a boundary directory and `--boundary-host-gb` (the update in the batch's order), the kept boundaries of the trajectories in flight that fit the budget |
| a local disk | the optimizer's masters and moments when they do not fit host memory; with a boundary directory, the kept boundaries of every trajectory with a stride |

A trajectory longer than a threshold takes a shorter stride, the device holding
fewer boundaries. Kept boundaries go through staging buffers (a device copy on
the compute stream, then a page-locked one on a stream beside it), written by
threads into a file or into host memory laid out as the file is, and read back
ahead of the spans; they keep the spans' last attention outputs too.

A sum across shares is made in two launches where that is faster: with more
than two shares in every call (a step's graphs included: they keep buffers made
once), with two from 256 rows a call. Every share sums its own columns of the
shares' partial results, then reads the others' columns where they lie. The adds
and roundings per element are those of one launch reading every share's partial
result; the bytes across the devices are fewer (with four shares, 22.5 KB a row
instead of 60). On the A800 with four shares, an exchange of 4 / 32 / 64 rows
costs 2.5 / 4.5 / 25 us in columns against 9 / 34 / 69 read whole
(`benchmarks/native/bench_share_exchange`); a decode step of eight streams at
20k rows of context went from 23.1 to 20.7 ms. The backward sums a half's input
adjoint over the shares the same way: each share adds its columns of every
share's array, in share order, into the first share's.

## Checks

| Check | What it compares |
|---|---|
| `tests/native/lm/test_lm_update` | every piece of the backward and the chain against a host's fp32 gradients on a small model; chunkings; strides and the boundaries in a file, as bits |
| `tests/native/lm/test_lm_optimizer` | masters against the checkpoint; two steps against torch's AdamW in fp64; the weights handed back; a rollout made from the saved masters; the states in files against host memory, as bits |
| `tests/native/lm/test_lm_vision` | the tower's stages and gradients against an fp64 reference (`tools/hosts/transformers/dump_reference_lm_vision.py`, with an fp32 host's reading beside it); an image alone against a call of many |
| `tools/lm/lm_step_check.py` | the update phase on trajectories a small decoder samples: scores against the sampler's bits; the step's change against its prediction; the tower trained; the long path; the attention caches made again; `--replicas N` the batch's order over N decoders of one device, the same bits for every N (`tools/sandbox/gates.py`, tier lm); `--steps K` K steps in the order, each step's bits; `--copy DEVICES` a decoder and tower elsewhere take the stepped weights, its answers and rows the stepped ones' as bits; `--tower-helpers DEVICES` the towers with copies, the same bits |
| `tools/lm/lm_update_check.py` | recorded trajectories of a real run: scores against the records, the backward's time, two runs against each other (a race between the shares), a step of a batch; `--ordered --replica-devices` the step over replicas |
| `tools/lm/lm_score_check.py`, `tools/lm/lm_rl_replay_check.py` | the rollout's scores against a host's; a run's trajectories scored again |
| `tests/native/kernels/test_paged_attention` | the rollout's attention against fp64; a sequence alone against a batch, verify against decode, other physical blocks, every block shape and chunk order, as bits; `bench` times a launch after a second of warm-up launches |
| `tests/native/kernels/test_causal_attention` | the update's fused attention against fp64, beside the GEMM path's rounding points; the same call twice, every loop form against the default, a query block in two parts, as bits |
| `tests/native/kernels/test_same_sums` | long calls under same sums against the pinned algorithm's bits; the control without the first call's check, which differs |
| `tests/native/kernels/test_few_rows_linear` | the few-rows product in each order of sums against the pinned algorithm's bytes at 1 .. 64 rows (operands of a wide range of magnitudes), every launch shape, Blas with it on against off; the control with the inner dimension reversed; `bench` times the launch shapes against the pinned algorithm |
| `tests/native/kernels/test_weights_after_step` | the weights a step leaves and its first-order sums against the host's loop, as bits: from no element changed to every one, pieces of every length, infs, nans and signed zeros; the control sums backward; `bench` times a slice |
| `benchmarks/native/probe_lm_reference_bits`, `bench_lm_reference` | which of cuBLASLt's algorithms give a pinned product's bits on this device, and what each reference row count costs at the update's call sizes |

## On another hardware class

The arithmetic above is the contract; a hardware class changes the following,
and a new one is brought up by running the checks above on it before any timing.
What `cuda_sm80` decides is one file,
`native/models/qwen3_5/targets/cuda_sm80/bundle.h`; a new class states its own
beside it ([LAYOUT.md](LAYOUT.md), Targets).

- **The pinned algorithms are the device's.** cuBLASLt ranks algorithms per
  device, so within a device a row's bits do not depend on its call, and across
  classes they differ. Same sums depends on the device's ranked algorithms
  summing as the pinned one; where they do not, the first call's check keeps the
  pinned one (`FRT_TRAIN_GEMM_ALGO_LOG=1` lists the choices).
- **Forms and shapes are chosen by timing on the device.** The fused kernels'
  loop forms, the paged kernel's block rows and tiles, the staged or column
  Gated DeltaNet kernels: none changes bits, so each class takes its fastest.
- **The kernels use warp-level matrix instructions** (sm_80 and later). A class
  with wider ones runs them as they are; a kernel written for those may sum in
  another order, which a bundle may choose: its rollout and its update take the
  same kernel, so a run's records still carry the update's bits on that class.
- **Memory is read from the device and the host.** A share's weights, the
  attention caches and the update's arrays per device; the gradient budget per
  host; a local disk for the boundaries and the states. The stride by length and
  the call rows by free memory read the device; a long trajectory's forward with
  its boundaries in a file runs at the disk's write rate.
- **Across classes** a run's results are compared at the noise floor
  ([EQUIVALENCE.md](EQUIVALENCE.md)), not as bits.

### One H100

An H100 PCIe 80 GB (114 SMs, 310 W, CUDA 13.2, cuBLASLt 13.3), one card, the
readings in `benchmarks/h100/lm.json`:

- The checks above pass on the small models; `tools/lm/lm_step_check.py`'s seven
  configurations give the same bits twice and with each form switch of the
  bundle and the kernels flipped (the list in the readings; the small tiles
  apart: another sum order, kept for the tests).
- The pinned algorithms at 64 rows are other than the A800's and slower on this
  card at long calls; same sums takes the faster ones (every ranked candidate
  of the model's products gives the pinned bits here; the small models' steps
  with same sums from one row take 564 plans and refuse none), so the update's
  calls run near the unpinned speed.
- The forms the A800 chose are the fastest here as well, or within the noise:
  the fused attention kernels' loop forms, the staged Gated DeltaNet backward,
  the scan's blocks by SM count, and the bundle's forms timed one against
  another in one process on the whole model. The paged kernel's block shapes and
  chunk order were checked for their bits here, not timed.
- The card runs the update and the decode at its power limit (SM clock about
  1425 MHz in the update, about 1300 MHz in the decode).
- One card holds the whole model (52.5 GiB on the device as loaded) and its update
  arrays up to about 38,000 rows at stride 2 (the kept boundaries in host
  memory); 24,000 rows need stride 4, and 70,000 rows do not fit at stride 2.
  Longer ones take stride 1, the smallest spans, whose kept boundaries are
  185 GB at 70,000 rows on a disk or in host memory (not run here), or the
  model in two shares on two cards.

## Not built

- Several trajectories through a layer together (the layer's gradients summed on
  the device before they go to the host).
- More than four shares, or three; a target bundle for a class other than `cuda_sm80` and `cuda_sm90`.
