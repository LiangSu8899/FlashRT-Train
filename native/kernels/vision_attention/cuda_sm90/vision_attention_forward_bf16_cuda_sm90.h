#pragma once
// cuda_sm90: the fused SigLIP attention forward with fp32 scores on Hopper tensor cores (wgmma), the same arithmetic
// as kernels::vision_attention_forward_bf16(..., fp32_scores = true): the same bits (kernels/vision_attention/cuda_sm90/vision_attention_forward_bf16_cuda_sm90.cu).
#include <cstdint>

namespace flashrt_train::kernels::cuda_sm90 {
// false (nothing launched) for a shape or alignment the kernel does not cover; the caller then runs the shared kernel.
bool vision_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale,
                                    int64_t batch, int64_t tokens, int64_t heads, int64_t head_dim, int64_t row_stride, bool stats_given);
}  // namespace flashrt_train::kernels::cuda_sm90
