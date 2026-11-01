# FlashRT-Train

**FlashRT-Train is the training counterpart of [FlashRT](https://github.com/flashrt-project/FlashRT):
a native step-execution engine for Physical AI training.**

FlashRT runs robot policies and world models as model-specific, statically
scheduled native pipelines, one per `(model, hardware)` target, and proves each
pipeline against its reference. FlashRT-Train applies the same construction to
the training step: the forward, the backward, the gradient path and the
optimizer of one model are written as a native pipeline per training target,
driven through a small C ABI, and bound to the host framework as a single
`loss = step(batch)` call. The host keeps its model definition, data pipeline,
checkpoint format and training loop.

Every pipeline ships with an equivalence gate. A step is accepted only when its
loss and parameter gradients are bit-identical to the host's eager step on the
same device, or when the difference is below a measured noise yardstick
(see [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md)). Speed is reported only from
same-window, interleaved A/B runs.

## Status

Pre-alpha. The native π0.5 training step (`native/`) runs on sm80 and is gated
against the openpi PyTorch host (`tools/dump_reference_openpi.py` produces the
reference; `tests/native/` holds the kernel, forward, backward and step gates).
Two precision profiles are implemented: the openpi profile (bf16 backbone with
the host's fp32 parameters) and an all-bf16 profile. Nothing here is released
yet; see [docs/ROADMAP.md](docs/ROADMAP.md) for the order of work and
[CONTRIBUTING.md](CONTRIBUTING.md) for the rules every change follows.

## What it is, and is not

| FlashRT-Train is | FlashRT-Train is not |
|---|---|
| A step-execution engine: native forward + backward + gradient path + optimizer per `(model, target)` | A trainer or a training framework |
| Bound to PyTorch (first) and JAX (second) through a C ABI | A replacement for the host's data pipeline, logging or checkpointing |
| Proven by equivalence gates on every target | "Faster" without a numerical contract |
| Built for the training hardware people actually use: NVIDIA A/H-class GPUs, Hygon DCUs, then others | A single-vendor library |

## Layout

```
native/        C++/CUDA engine: shared semantic contract, per-target bundles, C ABI
flashrt_train/ Python package: frontends (torch, jax) and gate tooling
tests/         kernel-level, step-level and gate tests
benchmarks/    same-window A/B timing
docs/          architecture, equivalence contract, roadmap
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
