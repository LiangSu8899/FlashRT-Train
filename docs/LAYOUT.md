# Repository layout

Every directory has one job, one owner of its acceptance, and one list of
things that do not belong in it. Moving a file between directories is a
Tier 1 change: digests unchanged, or it does not merge.

## The tree

```
native/                  the engine (C++ / CUDA), reached through the C ABI alone
  api/                   the C ABI: flashrt_train.h (π0.5), flashrt_lm.h (the language-model policy)
  core/                  model-agnostic machinery: tensors, arena, BLAS handles, collectives, optimizer, safetensors
  targets/<target>/      what the model-agnostic machinery takes from a card class: cuda_sm80 (A100 / A800), cuda_sm90 (H100 / H800); target.h selects the built one
  kernels/               every kernel, a file per family (elementwise, norm, softmax, attention, backward, optimizer, ...); kernels.h lists them
  models/pi05/           the π0.5 step and its policy schedule: the operation sequence, profiles, objectives
  models/qwen3_5/        the language-model policy: rollout, update, optimizer, vision tower
  models/<model>/targets/<target>/    the model's bundle: what the card class decides for it; bundle.h selects the built one
  rl/                    the critic head of an on-policy update
  runtime/               framework-free execution over the C ABI: batch sets, a run's state, the schedule
apps/train_pi05/         an executable built from native/runtime: supervised π0.5 training, no Python
flashrt_train/           the Python side, all of it over the C ABI
  native.py              the ctypes binding of flashrt_train.h
  device.py  batches.py  train_state.py     arrays on the trainer's device, batch sets, a run's state
  data/                  the frame cache and the device feed
  rl/                    π0.5's native pipeline: on-policy improvement, numpy and the engine
  lm/                    the binding of flashrt_lm.h and the language-model policy's native pipeline (lm/rl/)
  hosts/<host>/          what a host's own loop needs: openpi, transformers, verl, vllm
examples/                the entry scripts of π0.5's loops: LIBERO fine-tuning and evaluation, RECAP's stages
tests/native/kernels/    kernel tests against host evaluations of the stated arithmetic: a GPU, no checkpoint
tests/native/pi05/       π0.5: the reference tests m0 to m3, the step's digest, the C ABI, the policy schedule
tests/native/lm/         the language-model policy: rollout, update, optimizer, vision tower, shares
tests/rl/  tests/hosts/  formula tests on the CPU
tools/pi05/  tools/lm/    each pipeline's checks that take a checkpoint (the policy schedule, the loop, stop and resume, the device group)
tools/hosts/<host>/      a host's reference dumps and its step's timing: openpi, lerobot, torch, transformers, vllm
tools/data/              the frame cache, the data path's timing, demonstrations as experience sets
tools/sandbox/           every check that needs no simulator and no dataset, in one command
tools/sigma_assess.py    a step comparison read against the host's own noise
benchmarks/native/       the bench_* and probe_* programs (built into build/tests/ with the tests)
benchmarks/<machine>/    measured data, and the figure script beside them
docs/                    this document set
```

Where a task starts:

| to | start at |
|---|---|
| train π0.5 on a dataset without Python | `apps/train_pi05` over batches written by `flashrt_train/batches.py` ([USAGE.md](USAGE.md) § 8) |
| hand a host's supervised step to the engine | `flashrt_train/native.py` (`Trainer.step`); for openpi's trainer, `flashrt_train/hosts/openpi/` ([HOSTS.md](HOSTS.md)) |
| improve π0.5 on its own rollouts | `examples/ppo_libero.py` over `flashrt_train/rl/` ([RL.md](RL.md)) |
| the language-model policy's loop | `flashrt_train/lm/rl/` ([LM.md](LM.md)) |
| check a build on a new card | `tools/sandbox/gates.py` ([USAGE.md](USAGE.md) § 9) |

## Directories

What each directory holds, what it does not, and what accepts a change to it.

| Directory | Holds | Does not hold | Accepted by |
|---|---|---|---|
| `native/api/` | the C ABI, a header and its implementation per model family: `flashrt_train.h` (π0.5), `flashrt_lm.h` (the language-model policy); `frt_abi_version()` | model names, hardware names | `tests/native/pi05/test_c_abi` bitwise against the engine; the pipelines' checks, which reach the engine through it |
| `native/core/` | model-agnostic machinery: tensors, arena, streams, graph capture, BLAS handles, collectives, optimizer, safetensors | model dimensions, model control flow, `if arch ==` | kernel-level and reference tests of every model |
| `native/kernels/` | every kernel, named by operation and format: forward, backward (`<op>_backward_<format>`), optimizer, the collectives' segments, the on-policy update's (`policy_update.cu`) | model names, model control flow | `tests/native/kernels/`: each against a host evaluation of the stated arithmetic, with a control |
| `native/models/<model>/` | one model's step and its schedules: the operation sequence, `Config`, the precision profiles (`profiles.h`), the objectives, the saved-tensor plan; the settings read where they are used, their defaults from the bundle | another model's code, host-private objectives, a target's name | `tests/native/<model>/`; the step's digest |
| `native/models/<model>/targets/<target>/` | `bundle.h`: the defaults of the model's settings on that card class, each marked arithmetic or speed | code | the model's checks on that target; a speed value by the same bits either way, an arithmetic one by the sigma-level reading |
| `native/targets/<target>/` | `target.h`: the class's name, the pinned GEMM algorithms' reference shapes, the list of kernels whose launch reads the device | kernels, model code | every model's checks on that target |
| `native/rl/` | what an on-policy update needs that is not a model's: the critic head (its layers, its loss, its optimizer state). Its kernels are `native/kernels/policy_update.cu` | model dimensions, a tensor framework's types | `tests/native/kernels/test_policy_update` against a host evaluation of the stated arithmetic, with controls |
| `native/runtime/` | framework-free execution over the C ABI: the reader of pre-processed batch sets, the run's state in the layout `flashrt_train.train_state` shares, weights written back, the schedule, the files' JSON | a data pipeline, a trainer framework, engine headers other than `native/api/` | `tools/pi05/train_app_check.py`: `apps/train_<model>` bitwise against the Python binding on the same batches, a resume, the state both ways |
| `apps/train_<model>/` | one native executable per model built from the runtime; it links the shared library alone | Python, engine internals | the same |
| `flashrt_train/native.py` | the ctypes binding of `flashrt_train.h` | framework imports | `test_c_abi`; every loop and tool that uses it |
| `flashrt_train/device.py` | arrays on a trainer's device for a host without a tensor framework: memory, copies, rows by index, all through the C ABI | arithmetic | the loops that use it |
| `flashrt_train/batches.py` | the batch set's writer and reader on the host, and the runtime's schedule in double | a dataset, a transform | the same |
| `flashrt_train/train_state.py` | a run's state saved and restored: trained parameters, the optimizer's state of each, the step count, in the layout the runtime shares | a host's checkpoint format | `tests/test_train_state.py`, `tools/pi05/resume_check.py` |
| `flashrt_train/data/` | the frame cache over a LeRobot dataset, the augmentation on the device, the prefetch | a dataset's own reader | `tools/data/check_frame_cache.py` bit for bit against `LeRobotDataset` |
| `flashrt_train/rl/` | the host side of on-policy improvement ([RL.md](RL.md)): schedule and log-probability, collection, kept-prefix records, returns, the critic's start, updates, the checks an iteration runs on itself | engine internals (it uses `flashrt_train.native` only), a tensor framework, simulator imports | `tests/rl` closed forms; the replay reading every iteration prints (zero, or a defect); `tools/pi05/policy_iteration.py` |
| `flashrt_train/rl/envs/<env>/` | one environment's processes and a model's observation and action conventions for it | algorithm code | an evaluation of a public checkpoint next to its published success rate |
| `flashrt_train/lm/` | the binding of `flashrt_lm.h`, serving, the vision tower's host side; `lm/rl/` the language-model policy's loop ([LM.md](LM.md)) | engine internals, a tensor framework under the loop | `tools/lm/`; `tools/sandbox/gates.py`, tier lm |
| `flashrt_train/hosts/<host>/` | host adapters and the production-form probe (`form.py`: backend, precision profile, optimizer implementation, clipping, batch, devices, sequence length, features, and a `verify()` against the launcher's real configuration) | private checkpoints, private data | the probe's own tests (`tests/hosts/`); `tools/hosts/openpi/adapter_check.py` |
| `examples/` | arguments and wiring of a loop over the packages | algorithm code, measured numbers | a same-seed run equal, field for field, to the run before the change |
| `tests/native/kernels/` | kernel-level tests, each with a negative control | checkpoints | GPU, no checkpoint |
| `tests/native/pi05/` | m0 load, m1 forward, m2 backward, m3 step, activation policy, partial forms, the step's digest, the C ABI, width invariance, the policy schedule's gates | timing | a public π0.5 checkpoint; m1 to m3 a reference dump |
| `tests/native/lm/` | the language-model policy's rollout, update, optimizer, vision tower, shares; a trajectory written and replayed | timing | the small models of `tools/sandbox/make_lm_models.py`, or a checkpoint |
| `tests/rl/`, `tests/hosts/` | closed-form tests of `flashrt_train/rl`, the form probe's tests | checkpoints, simulators | CPU |
| `benchmarks/native/` | the `bench_*` and `probe_*` programs: step, GEMM, optimizer, softmax, what the libraries choose | correctness tests | same-window interleaved A/B only |
| `benchmarks/<machine>/` | the measured data behind [BENCHMARKS.md](BENCHMARKS.md) and [POLICY.md](POLICY.md), one directory per machine; `benchmarks/plot.py` draws the figures | numbers from private hosts | the receipt each file names |
| `tools/pi05/`, `tools/lm/` | a pipeline's checks that take a checkpoint: the schedule's gates between switches, the loop, the update's arithmetic, stop and resume, the device group, the executable against the binding | experiment logs, measured numbers | each prints its own PASS or FAIL line |
| `tools/hosts/<host>/` | a host's reference dump (with the doubled-batch arm and one-code draws), its step's timing and profile, what a comparison with it needs | private hosts | the dump's own determinism reading |
| `tools/data/` | building and checking the frame cache, the data path's timing, public demonstrations as experience sets | datasets | the cache check |
| `tools/sandbox/` | every check that needs no simulator and no dataset in one command (`gates.py`), the small models the language-model checks run on, made from nothing (`make_lm_models.py`), and the check that every path the documents name exists (`doc_paths.py`) | model weights, references, data | its own receipt line |
| `tools/sigma_assess.py` | a step comparison read against the host's own noise ([EQUIVALENCE.md](EQUIVALENCE.md)) | a threshold | the reading it prints |
| `docs/` | ARCHITECTURE, EQUIVALENCE, LAYOUT, ROADMAP; PIPELINES and HOSTS (the two kinds of caller); one page per model, opening with its card; USAGE, BENCHMARKS | measured numbers from private hosts | the PR that changes the code |

## Targets

A target is a training hardware class named `<vendor>_<arch>`: `cuda_sm80`
(A100 / A800), `cuda_sm90` (H100 / H800). The name appears in three places:
`native/targets/<target>/target.h` (what the model-agnostic machinery takes
from the class), a model's bundle `native/models/<model>/targets/<target>/bundle.h`
(what the class decides for the model), and the build's `-DFRT_TRAIN_TARGET=`.
It does not appear as a branch inside shared code: the sources read
`target::` and `bundle::` values through the selecting headers
(`native/targets/target.h`, `native/models/<model>/bundle.h`).

The build is for one target, by default the class of
`CMAKE_CUDA_ARCHITECTURES` (80: `cuda_sm80`, 90: `cuda_sm90`). A target
without a directory is an error, never another target's choices taken
silently; a card of a class without one runs an existing target's choices
when the target is named (`-DFRT_TRAIN_TARGET=cuda_sm80` with the card's own
architecture).

The two targets are two pipelines through the same sources: each has its own
`target.h` and its own bundle per model, a build holds one of them, and a
value of one is never read by the other. `cuda_sm90` starts from
`cuda_sm80`'s arithmetic values (the same computation; the bits are the
class's own, since the library's algorithms are) and states its own speed
values as they are timed on the class; a value still marked `sm80's` there
has not been.

A value in a target or a bundle is the default of a setting, and the
environment variable named beside it overrides it for an experiment. Each is
one of two kinds. **Arithmetic**: the bits, or the order of a sum, follow it
(the pinned GEMM algorithms' reference shapes, the fused gate and up
projections, the attention's key pitch and rounding point); another target
does not take another value silently. **Speed**: the same bits whatever the
value (fused or split forms of one computation, block shapes, rows a call);
another target times the alternatives and states its own. The kernels whose
launch reads the device (block shapes by its multiprocessor count and shared
memory) are listed in the target's header.

Adding a target: its directory under `native/targets/`, a bundle for each
model it runs, a line in the two selecting headers and the build's default
for its architecture; then every check of the model's page on that card
before any timing ([PI05.md](PI05.md), [LM.md](LM.md)).

## Not in the tree

The design in [ARCHITECTURE.md](ARCHITECTURE.md) has more layers than the tree:
a model's contract, profiles and objectives in directories of their own, kernel
directories by kind with a provenance manifest against FlashRT's sources,
framework frontends, region-level operators, receipt lines printed by every
tool. None of them is built and none has a directory; they are rows of
[ROADMAP.md](ROADMAP.md), and a directory is added to this page by the change
that builds it.
