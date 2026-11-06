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

1. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (what lives where and why)
   and [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md) (what "correct" means here).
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

### 3. Routing

- One native pipeline per `(model, target)`: `native/models/<model>/targets/<target>/`.
- One frontend per `(framework, model)`: `flashrt_train/frontends/<framework>/<model>.py`.
- Shared code is model-agnostic. Model names, dimensions or control flow do
  not belong in `native/core/` or in a hardware helper.
- No runtime hardware forks (`if arch == ...`) inside a shared pipeline or
  frontend. Add a target instead.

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
- Floating-point arithmetic in a kernel is written as it is meant to round:
  every multiply-add that may be contracted is spelled `std::fma` or kept apart
  on purpose, and reductions state their order (partials over fixed chunks,
  combined in chunk order). A compiler's contraction choice is not part of the
  contract, and `tests/native/test_reduction_order.cpp` checks the statistics
  bit for bit against a host evaluation of the stated arithmetic.

### 6. Hosts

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
cmake -S native -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j 2
```

Use `-DCMAKE_CUDA_ARCHITECTURES=<arch>` for the training GPU you are on.
Builds on shared machines use `-j 2`.

## Pull request checklist

- [ ] Test output for every touched target is in the PR (bitwise, or the
      sigma-level assessment with the host's own draws).
- [ ] Same-window A/B timing is in the PR when speed changed.
- [ ] GPU, driver, toolkit version and exact commands are in the PR.
- [ ] New kernels have a test and a negative control.
- [ ] No private paths, data or model variants.
- [ ] Docs updated with the code.
