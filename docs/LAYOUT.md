# Repository layout

Every directory has one job, one owner of its acceptance, and one list of
things that do not belong in it. Moving a file between directories is a
Tier 1 change: digests unchanged, or it does not merge.

## Targets

A target is a training hardware class named `<vendor>_<arch>`:
`cuda_sm80` (A100/A800), `cuda_sm89` (RTX 6000 Ada / Ada Lovelace class,
shared kernels only - no wgmma or TMA), `cuda_sm90` (H100/H800),
`rocm_gfx936` (Hygon BW1000), `ascend_910b`. The name appears in exactly three places: the
toolchain under `native/targets/<target>/`, a model's bundle under
`native/models/<model>/targets/<target>/`, and the CMake list
`-DFRT_TRAIN_TARGETS=`. It never appears as a branch inside shared code.

## Directories

| Directory | Holds | Does not hold | Accepted by |
|---|---|---|---|
| `native/api/` | the C ABI header and its implementation; `frt_abi_version()` | model names, hardware names | `tests/native/reference/test_c_abi` bitwise against the engine |
| `native/core/` | model-agnostic machinery: tensors, arena, streams, graph capture, BLAS handles, collectives, optimizer, safetensors | model dimensions, model control flow, `if arch ==` | kernel-level and reference tests of every model |
| `native/targets/<target>/` | `toolchain.cmake` (compiler, arch flags, BLAS/collective libraries), `device.h` (reduction-tree replication, rounding conventions, vote count, known platform faults and their detection) | kernels, model code | `tests/native/targets/<target>/` |
| `native/kernels/shared/` | forward kernels with the same source as FlashRT's, listed in `native/kernels/MANIFEST.json` with source repository, commit, path and sha256 | any kernel whose arithmetic differs from the FlashRT source | `tools/kernel_provenance.py --check` |
| `native/kernels/backward/` | training-only backward kernels, `<op>_backward_<format>` | forward kernels | kernel tests against the reference math with a negative control |
| `native/kernels/optimizer/` | optimizer implementations, clipping, parameter casts and shadows | model-specific layouts | `test_adamw_torch` and friends, bit for bit against the host optimizer |
| `native/kernels/collective/` | reduction segments, sharding helpers | NCCL/RCCL handles (those are `core/comm`) | same-batch bitwise against the single-device step |
| `native/kernels/<family>/<target>/` | target-specialized instances of one op, `<op>_<format>_<target>` | generic kernels | the target's kernel tests, digest or sigma assessment against the generic path |
| `native/models/<model>/contract/` | the semantic contract: operation sequence, `Config`, `Objective` interface, saved-tensor plan, the reference arithmetic the tests compare against | kernel choices, fusion decisions, hardware names | reference tests m0 to m3 on every target |
| `native/models/<model>/profiles/` | precision profiles as data: dtype per parameter, cast points, optimizer semantics; deployment profiles for the cross-device gate | code | profile audit in the reference tests |
| `native/models/<model>/objectives/` | public training objectives | host-private objectives | reference tests under each objective |
| `native/models/<model>/targets/<target>/` | `bundle.h/.cpp`: op to kernel binding, formats, fusion defaults, GEMM algorithm policy, pitch policy | arithmetic that changes the contract beyond accumulation order | the full gate on that target; bundles differ, numerics do not |
| `native/runtime/` | framework-free execution: batch readers, checkpoint write-back in the host format, schedule, logging, signals | a data pipeline, a trainer framework | `apps/train_<model>` bitwise against the Python frontend on the same batches |
| `apps/train_<model>/` | one native executable per model built from the runtime and a bundle | Python | the same |
| `flashrt_train/native.py` | the ctypes binding of the C ABI | framework imports | `test_c_abi` |
| `flashrt_train/frontends/<framework>/<model>.py` | `loss = step(batch)`; weights in and out of the host checkpoint; class `<Model><Framework>Frontend` | host patches, hardware names | frontend equivalence tests |
| `flashrt_train/hosts/<host>/` | host adapters and the production-form probe (`form.py`: backend, precision profile, optimizer implementation, clipping, batch, devices, sequence length, features, and a `verify()` against the launcher's real configuration) | private checkpoints, private data | the probe's own tests; the verifier's host-form gate |
| `flashrt_train/ops/` | T1 autograd operators and T2 region bindings | the T3 step | per-op and per-region gates |
| `tests/native/kernels/` | kernel-level tests, each with a negative control | checkpoints | GPU, no checkpoint |
| `tests/native/reference/` | m0 load, m1 forward, m2 backward, m3 step, reduction order, activation policy, C ABI | timing | public checkpoint and reference dump |
| `tests/native/targets/<target>/` | platform voting, target-specialized kernel comparisons | shared tests | the target's hardware |
| `tests/python/` | frontend, host adapter and probe tests | GPU-heavy runs | CPU or small GPU |
| `benchmarks/` | step, GEMM, optimizer, softmax benchmarks; the interleaved A/B driver for the single-device hosts (`ab_openpi_torch.py`), the envelope-and-window driver for the hosts that report their own out-of-memory (`ab_host_forms.py`), the rank launcher for the engine's data-parallel step (`dp_step.py`) and the host's eight-device window (`dp_host_openpi.py`); every run prints the receipt lines below | correctness tests | same-window interleaved A/B only |
| `tools/hosts/<host>/dump_reference.py` | the host's reference dump with the doubled-batch arm and one-code draws | private hosts | prints the determinism receipt line |
| `tools/` | `sigma_assess.py`, `kernel_provenance.py`, `cross_device_gate.py`, `privacy_scan.sh` | experiment logs, measured numbers | CI |
| `docs/` | ARCHITECTURE, EQUIVALENCE, LAYOUT, ROADMAP, TARGETS | measured numbers from private hosts | the PR that changes the code |

## Receipt lines

Benchmarks and tools print one machine-readable line each, so that a
verifier can derive a verdict from the receipts rather than from a summary:

```text
verifier experiment: target=<bundle> engine=<commit> path=<name> fallback_ops=<N> device_other_processes=<N> interleaved=<true|false>
verifier determinism: batch=<id> runs=<N> bitwise=<true|false>
verifier sigma: batches=<N> host_draws=<N> population_within_host=<true|false> recurring_leads=<N>
verifier provenance: manifest=<path> kernels=<N> verified=<N>
```

## Migration from the flat layout

The flat `native/models/pi05/` is the `cuda_sm80` bundle plus the contract in
one directory, and `native/kernels/` is the union of the four kernel
directories. They are split in this order, each step with digests unchanged:

1. top-level `CMakeLists.txt`, `benchmarks/`, tests split by level;
2. `native/targets/cuda_sm80/` and `native/models/pi05/targets/cuda_sm80/bundle` taking over the fusion defaults and GEMM policy the step now holds as booleans;
3. `native/models/pi05/{contract,profiles,objectives}/`;
4. kernel directories, `MANIFEST.json`, `tools/kernel_provenance.py`;
5. `flashrt_train/frontends/torch/pi05.py` and `flashrt_train/hosts/`;
6. `native/runtime/` and `apps/train_pi05`.

Done so far: the targets `native/targets/cuda_sm80/` and `cuda_sm90/` (toolchain architecture, device conventions),
selected with `-DFRT_TRAIN_TARGETS=` (or derived from `CMAKE_CUDA_ARCHITECTURES`); the pi05 bundles
`native/models/pi05/targets/<target>/bundle.cpp` holding the step's path and GEMM-layout defaults
(`models/pi05/bundle.h`; the `FRT_TRAIN_*` variables still override them); `native/kernels/MANIFEST.json` and
`tools/kernel_provenance.py` (`--check`, and `--scan --source <FlashRT checkout>` to find the files identical to
FlashRT's). No kernel is shared with FlashRT yet, so the manifest lists none; the kernel directories, the contract and
profiles split, the frontends and hosts, and the runtime are still to come.
