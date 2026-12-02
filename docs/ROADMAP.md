# Roadmap

Order of work. Each milestone is accepted by its gate, not by a demo.

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Repository scaffold: rules, architecture, equivalence contract, build | this document set; CI builds the native core |
| M1 | Native π0.5 training step, target `sm80` (A800 / A100 class), single GPU, public π0.5 checkpoint | bitwise or ≤ 1 sigma against the PyTorch eager step; checkpoint round-trip; execution efficiency reported |
| M1.5 | Layout ([LAYOUT.md](LAYOUT.md)). Done: tools by subject, native tests by level, the benchmark programs under `benchmarks/native/`; `native/targets/<target>/` and one bundle per model and target, the defaults of what a card class decides (`cuda_sm80`). Later, each with the change that needs it: a model's contract, profiles and objectives in directories of their own; kernel directories by kind with the FlashRT provenance manifest (`MANIFEST.json`, a provenance check); framework frontends under `flashrt_train/frontends/`; receipt lines printed by every benchmark and tool | every move keeps the digest anchors |
| M2 | Multi-GPU: gradient reduction and parameter sharding inside the step | bitwise against the single-GPU step summed over ranks where the contract allows; 8 GPUs |
| M2.4 | The policy schedule on `sm80`: the forward on the inference schedule (prefix once, keys and values kept; the action expert per evaluation), width-invariant GEMM algorithms, a sampler with a recorded trace, prefix records for a replay buffer, the on-policy update against a kept prefix ([POLICY.md](POLICY.md)) | velocity bit-identical to the training forward's, at any batch width and order; a rollout's transitions replayed bit for bit in minibatches of another size; the kept-prefix update's gradients bit-identical to the training step's; the same loop over the host in the same window |
| M2.6 | On-policy improvement on the policy schedule (`flashrt_train.rl`, [RL.md](RL.md)): flow-SDE policy gradients for π0.5 from the papers, addressed randomness, stopping and resuming, the loop as a data-parallel group; then advantage-conditioned improvement from collected experience | the replay check zero in every iteration; a resumed run equal, field for field, to the run that did not stop; the group's episodes and critic those of one device; formula tests against the papers' equations |
| M2.5 | Target `cuda_sm90` (H100 / H800 class): new bundle, same contract; training and inference on one architecture with FlashRT's H100 pipeline. Done on one H100: the target computes the pipeline's arithmetic (its `train_isomorphic` form), every operation, a rollout and the stochastic sampler's trace bit for bit against the pipeline, the step within the openpi host's own perturbation; the policy schedule and the on-policy loop with their gates; the readings ([BENCHMARKS.md](BENCHMARKS.md) § 7, [POLICY.md](POLICY.md) § 5). Open: a data-parallel group on this class (two cards) | gates pass; cross-device gate between the training forward and the inference pipeline on the same device and profile |
| M3 | PyTorch frontend and host adapters (LeRobot, openpi PyTorch). The hosts' partial-parameter forms (frozen parameters by name, PEFT LoRA adapters) are in the step and the C ABI already, gated against the host's dumps of the same forms; the LeRobot data feed (decoded frame cache, bit-identical to `LeRobotDataset`; GPU augmentation; device prefetch) is in `flashrt_train.data` | one-line switch in the host loop; gates pass, the partial forms against the host's own; same-window efficiency card per host and form |
| M4 | Target `gfx936` (Hygon) | same contract, new bundle; platform voting; gates pass |
| M3.5 | Framework-free runtime and `apps/train_<model>` (`apps/train_pi05` over pre-processed batch sets, one device: [USAGE.md](USAGE.md) § 8) | bitwise with the Python binding on the same batches, a resume and the state both ways (`tools/pi05/train_app_check.py`); the fastest arm in the efficiency card |
| M5 | JAX frontend (GPU): dlpack first, FFI second | same engine, same gates, JAX host |
| M6 | Region-level binding (T2) and T1 autograd operators | gates per region; host keeps its own autograd around them |
| M7 | Precision profiles: declared per deployment target, emulated in training, certified by the cross-device gate | profile audit for the shipped deployment pipelines; QAT path for FP8 |
| M8 | Second model family (GR00T N1.x, Qwen-VL based VLAs), then world-action models | per-model contract and bundles; same gates |

Out of scope: a trainer, a data framework (the frame cache serves the host's own dataset format; it does not define one), a sharding framework, TPU.

Which layer the project owns as the stack around it changes, and why: [DIRECTION.md](DIRECTION.md).

## Coverage priorities

Expand training and rollout tests across the Qwen family, covering more checkpoints and workloads. Integrate GR00T and extend coverage to more language models (LMs), vision-language-action models (VLAs) and world-action models (WAMs). Validate each new pipeline against its host reference step. For AMD GPUs, establish a native target and document its training, replay and timing results. Extend the RL comparison to additional algorithms and environments under matched conditions.
