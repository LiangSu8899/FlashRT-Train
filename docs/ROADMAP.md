# Roadmap

Order of work. Each milestone is accepted by its gate, not by a demo.

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Repository scaffold: rules, architecture, equivalence contract, build | this document set; CI builds the native core |
| M1 | Native π0.5 training step, target `sm80` (A800 / A100 class), single GPU, public π0.5 checkpoint | bitwise or ≤ 1 sigma against the PyTorch eager step; checkpoint round-trip; execution efficiency reported |
| M2 | Multi-GPU: gradient reduction and parameter sharding inside the step | bitwise against the single-GPU step summed over ranks where the contract allows; 8 GPUs |
| M3 | PyTorch frontend and host adapters (LeRobot, openpi PyTorch) | one-line switch in the host loop; gates pass; same-window efficiency card per host |
| M4 | Target `gfx936` (Hygon) | same contract, new bundle; platform voting; gates pass |
| M5 | JAX frontend (GPU) through the FFI | same engine, same gates, JAX host |
| M6 | Region-level binding (T2) and T1 autograd operators | gates per region; host keeps its own autograd around them |
| M7 | Precision profiles: declared per deployment target, emulated in training, certified by the cross-device gate | profile audit for the shipped deployment pipelines; QAT path for FP8 |
| M8 | Second model family (GR00T N1.x, Qwen-VL based VLAs), then world-action models | per-model contract and bundles; same gates |

Out of scope: a trainer, a data pipeline, a sharding framework, TPU.
