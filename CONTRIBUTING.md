# Contributing to FlashRT-Train

FlashRT-Train is a training step-execution engine. Contributions are welcome,
but every change must preserve what the repository stands on: a step is either
bit-identical to its reference or differs from it no more than the reference
differs from itself, speed is only ever reported from same-window A/B runs,
hardware routing is explicit, and failures are loud.

This guide is the single place for the rules. If a rule here conflicts with a
comment or a document elsewhere, this file wins; fix the other one.

## Start here

Before opening a PR:

1. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (what lives where and why),
   [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md) (what "correct" means here) and
   [docs/PIPELINES.md](docs/PIPELINES.md) (the two kinds of caller and what a
   pipeline must show).
2. Build the native engine and the Python package locally.
3. Run the smallest reference test that covers your change, then the kernel
   test suite.
4. Put the exact GPU, driver, CUDA/ROCm version, command lines, test output and
   timing numbers in the PR description whenever the change touches a kernel,
   a pipeline or a frontend.

## Repository rules

### 1. Equivalence is the acceptance criterion

- Two tiers only: **bitwise** (loss and every parameter gradient identical to
  the reference on the same device), a check that passes or fails; or
  **sigma-level** (the engine differs from the host no more than the host
  differs from itself under a ±1 bf16-code perturbation, measured on the same
  batches), an assessment that is read, not thresholded.
  Definitions, method and tools: [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md).
- A kernel or pipeline change is not mergeable without the test output for
  every target it touches, and for a sigma-level change the assessment on
  several batches with the host's own draws next to it. "Loss curve looks the
  same" is not evidence.
- A sigma-level number is evidence to weigh, in both directions: a parameter
  beyond 2 sigma is not by itself an error (the host leaves such parameters
  against itself), and a clean count does not excuse an engine population
  beyond the host's own or a difference that recurs on every batch. The PR
  says what was measured, how it was read and what was looked into.
- Never change what a test measures, reduce vote counts or pick batches to
  make a change look better. If a check fails, the PR explains why and what
  was found.
- Platforms with known non-deterministic hardware behavior run the tests with
  majority voting; the vote count is part of the target definition, not a
  per-PR choice.

### 2. Speed claims

- Only same-window, interleaved A/B runs count. Report medians and the ratio;
  never compare an absolute number against one measured in another window.
- The baseline is the host's production form (its own eager path, or its own
  compiled path when that is what it ships), never a weakened copy of it.
- Differences under 0.5% are noise; say so.

### 3. Routing and layout

[docs/LAYOUT.md](docs/LAYOUT.md) is the directory contract: what each
directory holds, what it does not, and which test accepts it. In short:

- The engine is `native/`, reached through the C ABI in `native/api/` and by
  no other road: `core/` is model-agnostic, `kernels/` holds every kernel,
  `models/<model>/` one model's step and schedules with its precision
  profiles and objectives, `runtime/` the execution without a framework that
  `apps/train_<model>/` is built from.
- A target is `<vendor>_<arch>` (`cuda_sm80`, `cuda_sm90`). The build is for
  one target (`-DFRT_TRAIN_TARGET=`, by default the class of
  `CMAKE_CUDA_ARCHITECTURES`). What the class decides is stated in
  `native/targets/<target>/target.h` and, per model, in
  `native/models/<model>/targets/<target>/bundle.h`: a new setting takes its
  default from there and says whether the bits follow it.
- The Python side is `flashrt_train/`: the bindings, a native pipeline per
  model (`rl/`, `lm/rl/`), and one host adapter per host under
  `hosts/<host>/`, with the production-form probe.
- Tests are `tests/native/{kernels,pi05,lm}/` and the CPU formula tests in
  `tests/rl/` and `tests/hosts/`; the benchmark programs are in
  `benchmarks/native/`, the measured data in `benchmarks/<machine>/`; a
  pipeline's checks are in `tools/<pipeline>/`, a host's reference dumps and
  timing in `tools/hosts/<host>/`.
- Shared code is model-agnostic. Model names, dimensions or control flow do
  not belong in `native/core/`, a target directory, or a kernel directory.
- No runtime hardware forks (`if arch == ...`) inside a shared pipeline,
  kernel or frontend. Add a target, or a target-specialized kernel instance.
- Moving a file between directories is a Tier 1 change: the digest anchors
  are unchanged, or the move does not merge.

### 4. Failure modes

- Do not continue after a CUDA, cuBLAS, cuBLASLt, HIP, RCCL/NCCL or allocation
  error. Raise with the operation name and the shape.
- An unsupported shape, dtype or layout raises before any work is queued.
- No silent fallbacks: a pipeline that cannot run its native path on the
  requested target fails, it does not quietly run something slower or
  numerically different. Fallbacks that exist are explicit, logged, and
  counted so a gate can see them.

### 5. Kernels and build ownership

- Every C ABI entry point and every Python binding has a matching build target
  for every supported architecture, or an unconditional stub that raises
  "not built for this target".
- Kernels compiled behind an architecture or feature gate are bound behind the
  same gate.
- New kernels come with a kernel-level test that compares against the
  reference math on real-distribution inputs, plus a negative control that
  must fail.
- Kernels are named by operation and format, not by model.
- Backward kernels are `<op>_backward_<format>`.
- Floating-point arithmetic in a kernel is written as it is meant to round:
  every multiply-add that may be contracted is spelled `std::fma` or kept apart
  on purpose, and reductions state their order (partials over fixed chunks,
  combined in chunk order). A compiler's contraction choice is not part of the
  contract, and `tests/native/kernels/test_reduction_order.cpp` checks the statistics
  bit for bit against a host evaluation of the stated arithmetic.

### 6. Pipelines and hosts

- A native pipeline (`flashrt_train/rl`, `flashrt_train/lm/rl`) is a host: it
  reaches the engine through the C ABI's binding and by no other road. What it
  needs and the ABI lacks is added as a new function; a function that exists
  keeps its meaning and its arguments. The contract a pipeline meets is
  [docs/PIPELINES.md](docs/PIPELINES.md), a host integration's
  [docs/HOSTS.md](docs/HOSTS.md).
- A change to a pipeline keeps the model's card (the head of its page) true.
- Frontends adapt to host frameworks; they do not modify them. Where a host
  function has to be mirrored, the mirror carries a source fingerprint check
  and fails when the upstream changes.
- Host-specific test data, checkpoints and private model variants never enter
  this repository. Public checkpoints only.

### 7. Hygiene

- No absolute paths, hostnames, user names, credentials or internal URLs in
  code, docs, tests or commit messages.
- Commit messages describe the change and its evidence. One logical change per
  commit.
- Commit author is the human author of the change.
- Python: `ruff` clean. C++: `-Wall -Wextra` clean, C++20, CUDA 17.
- Documentation changes ride with the code they describe.

## Development setup

```bash
git clone https://github.com/LiangSu8899/FlashRT-Train.git
cd FlashRT-Train
pip install -e ".[torch]"
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j 2
```

`-DCMAKE_CUDA_ARCHITECTURES=` is the training GPU's: 80 for the A100 / A800
class, 90 for H100 / H800.
Builds on shared machines use `-j 2`.

## Pull request checklist

- [ ] Test output for every touched target is in the PR (bitwise, or the
      sigma-level assessment with the host's own draws).
- [ ] Same-window A/B timing is in the PR when speed changed.
- [ ] GPU, driver, toolkit version and exact commands are in the PR.
- [ ] New kernels have a test and a negative control.
- [ ] No private paths, data or model variants.
- [ ] Docs updated with the code.
- [ ] A moved file kept the digest anchors (Tier 1).
