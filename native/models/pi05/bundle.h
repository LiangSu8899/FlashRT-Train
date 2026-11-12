#pragma once
// The (model, target) bundle's interface: the physical choices one target makes for the pi05 step (kernel paths, GEMM
// layout policy), as defaults the FRT_TRAIN_* environment variables and the trainer's setters may override. Exactly one
// bundle is compiled into a build (native/models/pi05/targets/<target>/bundle.cpp, selected by FRT_TRAIN_TARGETS).
// A bundle may change accumulation order, never the contract's rounding points (docs/LAYOUT.md).
#include <cstdint>

namespace flashrt_train::pi05 {
// A target kernel for the fused SigLIP attention forward with fp32 scores, kernels::vision_attention_forward_bf16's
// arguments and bits; returns false (nothing launched) where it does not apply.
using VisionAttentionForward = bool (*)(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l,
                                        float scale, int64_t batch, int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride,
                                        bool stats_given);

struct BundleDefaults {
  const char* target;               // the target id, e.g. "cuda_sm90"
  bool fused_gate_up;               // the VLM MLP's gate and up projections as one GEMM (FRT_TRAIN_MLP_GATE_UP)
  bool fused_temporal_attention;    // image-history attention as one fused kernel (FRT_TRAIN_TEMPORAL_ATTENTION)
  bool fused_vision_attention;      // SigLIP attention as fused kernels (FRT_TRAIN_VISION_ATTENTION)
  bool padded_key_extent;           // joint attention GEMMs over the padded key extent (FRT_TRAIN_KEY_EXTENT)
  bool aligned_key_pitch;           // attention rows on a key pitch rounded up to 8 (FRT_TRAIN_KEY_PITCH)
  // The SigLIP attention's scores in fp32 up to the softmax: the rounding points of the host's fused SDPA kernels,
  // which the openpi PyTorch host runs on this target (FRT_TRAIN_VISION_ATTENTION_LOGITS=bf16|fp32).
  bool vision_fp32_scores;
  // The target's own SigLIP attention forward kernel (nullptr: the shared kernel; FRT_TRAIN_VISION_ATTENTION_KERNEL=shared
  // selects the shared kernel where a target has one).
  VisionAttentionForward vision_attention_forward;
};

const BundleDefaults& bundle_defaults();

}  // namespace flashrt_train::pi05
