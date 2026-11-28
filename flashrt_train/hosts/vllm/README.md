# vLLM host hooks

Rollout-side adapters for a vLLM engine that serves a policy during
reinforcement learning: a multi-turn, multimodal agent whose context only
grows, sampled at the training temperature, optionally with a multi-token
prediction (MTP) draft head. Each hook replaces one function of the host and
leaves its results the same: bit-identical where it only routes, the same
sampling distribution where it samples.

Written against vLLM 0.28.0. The hooks patch internal functions, so a new
host version is a new adapter until the checks below pass on it.

## Enabling

Put this directory first on `PYTHONPATH` of the engine's processes (workers are
spawned, so the environment must reach them) and set the switches. Nothing is
imported when no switch is set. Python runs a single `sitecustomize`; the next
one on the path is chained from ours.

| Switch | Hook | What changes |
|---|---|---|
| `FRT_PAGED_ATTN=1` | `frt_paged_attn.py` | decode and speculative-verify attention goes to `native/kernels/paged_attention.cu`; prefill, mixed steps and unsupported layer options keep the host's path |
| `FRT_DRAFT_SHORTLIST=<file>` (`FRT_DRAFT_SPARSE=1`) | `frt_draft.py` | the draft head proposes from a short list of the vocabulary; the rejection sampler is given the distribution the draft was drawn from |
| `FRT_MM_BLOCK_HASH=1` | `frt_block_hash.py` | prefix-cache hashes of blocks completed while decoding cover every multimodal input, as the hashes computed on arrival do |

Each hook prints one line per process when it installs and one line the first
time it declines a call, with the reason. A run is read only after those lines
are checked: a hook that did not install looks like a hook that did nothing.

## Build

```bash
bash flashrt_train/hosts/vllm/build.sh          # ARCH=sm_80 by default; OUT=<dir>
```

builds `libfrt_paged_attention.so` (the kernel and its C entry,
`paged_attention_capi.cpp`) and the kernel's test. The library links the CUDA
runtime dynamically so that its launches land on the host's streams and inside
its captured graphs.

## What each hook rests on

**Paged attention.** A query token's output depends on its own rows, the keys
below its limit, the chunk size and the scale; not on the batch, the sequence's
other query tokens, or the physical blocks. `tests/native/kernels/test_paged_attention`
checks these as bf16 codes (alone against in a batch, verify against decoding
alone, other physical blocks), with NaN in every unused cache slot, and the
accuracy against an fp64 reference. Inside the engine,
`FRT_PAGED_CHECK=<n>` runs the host's path next to the kernel on the first `n`
eligible calls and prints the distance: a layout check on live tensors. The
chunk size is part of the arithmetic and stays fixed within a run.

**Short-list drafter.** Speculative sampling is exact for any draft
distribution as long as the sampler receives the distribution the draft was
drawn from. The drafter therefore may live on a fixed list of token ids: a
token off the list costs acceptance, never correctness.
`tools/hosts/vllm/check_draft_exact.py` tests the output distribution by
chi-square, through the rule written in torch and through the host's sampler
and kernels, with two controls that must fail. The list is built from recorded
rollouts of the task family (`tools/hosts/vllm/build_shortlist.py`) and is
rebuilt when the task family changes.

**Block hashes.** The host hashes a request's blocks on arrival and, for
blocks completed by generated tokens, later. The late path considers the last
multimodal input only. A block that starts inside the prompt and holds more
than that one image is hashed differently by the next turn's request, and
since hashes chain, nothing after it is served from the cache.
`tools/hosts/vllm/check_block_hash.py` reproduces this without a GPU on the
host's own hasher and shows the patched hasher agreeing on every block. The
patch touches no arithmetic.

## Reading a rollout

Two runs of the same episodes do not pass through the same states: sampling
differs, so different episodes run long. Compare configurations at matched
engine state (running requests and cache usage), not by totals. Compute the
prefill a run needed from its own trajectories (new observation tokens plus
the tail of the last cached block per turn) and set the engine's computed
prefill against it; a gap is a cache defect or a capacity limit, and it does
not show in synthetic workloads without images.

## Not done

- Other attention backends, quantized caches, sliding windows and
  context-parallel decode are declined, not handled.
- With a draft head the host gives up the last matching cache block of every
  hit (the draft layer's cache entries depend on tokens the hash does not
  cover). The hooks leave that as it is.
- Only `sm_80` has been run through an engine.
