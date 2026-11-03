// Fused causal attention over the frames of an image history (the space-time SigLIP tower's temporal sub-layer).
// One attention entry per (sequence, token, head): `frames` queries attend the keys of the same token position up to
// their own frame. The entry is tiny (frames <= 8, head_dim 72), so one warp computes it whole in registers, reading
// q, k and v straight from the frame-major rows the projections wrote and writing the output rows the out projection
// reads: no time-major permutes, no [entries, frames, frames] logits or probabilities in memory.
//
// Arithmetic (the rounding points of the GEMM + masked softmax + GEMM path it replaces, see masked_softmax_bf16):
//   logit = bf16(fp32 dot(q_i, k_j)), z = bf16(logit * scale) for j <= i; m = max z, e = exp(z - m), l = sum e in
//   key order; p = bf16(e / l) for j <= i, 0 beyond; out_i = bf16(sum over j of p_ij v_j) with fp32 accumulation.
// Backward (the softmax backward's formula, dp and the gradients rounded where the GEMMs rounded):
//   dp_ij = bf16(dot(d_out_i, v_j)); dot_i = sum of p_ij dp_ij over j <= i (p = e / l in fp32);
//   g_ij = bf16(bf16(p_ij (dp_ij - dot_i)) * scale); d_q_i = bf16(sum_j g_ij k_j); d_k_j = bf16(sum_i g_ij q_i);
//   d_v_j = bf16(sum_i bf16(p_ij) d_out_i) with the rounded probabilities, as the P V GEMM consumed them.
// Only the fp32 accumulation order of the 72-term dots (a butterfly over the warp here, the GEMM's own order there)
// differs from the replaced path: an occasional one-code difference, inside the gate's noise yardstick.
//
// Layouts (bf16 row-major): q, k, v, out and their gradients [sequences * frames * tokens, heads * head_dim], the row
// of (s, f, t) at (s * frames + f) * tokens + t, head h at columns h * head_dim. head_dim must be 72; frames <= 8.
#include "kernels/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/profile.h"

namespace flashrt_train {
namespace kernels {
namespace {

constexpr int kFrames = 8;    // the register tile; the actual frame count is a runtime argument below it
constexpr int kHeadDim = 72;  // SigLIP so400m
constexpr int kWarps = 4;     // entries per block

__device__ __forceinline__ float bf(uint16_t value) { return __bfloat162float(__ushort_as_bfloat16(value)); }
__device__ __forceinline__ uint16_t to_bf(float value) { return __bfloat16_as_ushort(__float2bfloat16_rn(value)); }
__device__ __forceinline__ float round_bf(float value) { return bf(to_bf(value)); }

// The lane's columns of a head row: pair `lane` (columns 2 lane, 2 lane + 1) and, for lanes 0-3, pair 32 + lane
// (columns 64 + 2 lane, 65 + 2 lane): 36 pairs = 72 columns, one 128-byte line per warp load.
__device__ __forceinline__ void load_row(const uint16_t* row, int lane, float (&x)[4]) {
  const uint32_t a = *reinterpret_cast<const uint32_t*>(row + 2 * lane);
  x[0] = bf(static_cast<uint16_t>(a & 0xffffu));
  x[1] = bf(static_cast<uint16_t>(a >> 16));
  if (lane < 4) {
    const uint32_t b = *reinterpret_cast<const uint32_t*>(row + 64 + 2 * lane);
    x[2] = bf(static_cast<uint16_t>(b & 0xffffu));
    x[3] = bf(static_cast<uint16_t>(b >> 16));
  } else {
    x[2] = 0.0f;
    x[3] = 0.0f;
  }
}

__device__ __forceinline__ void store_row(uint16_t* row, int lane, const float (&x)[4]) {
  *reinterpret_cast<uint32_t*>(row + 2 * lane) = static_cast<uint32_t>(to_bf(x[0])) | (static_cast<uint32_t>(to_bf(x[1])) << 16);
  if (lane < 4) *reinterpret_cast<uint32_t*>(row + 64 + 2 * lane) = static_cast<uint32_t>(to_bf(x[2])) | (static_cast<uint32_t>(to_bf(x[3])) << 16);
}

// fp32 dot product of two head rows held across the warp: the lane's partial over its columns, then a butterfly sum.
__device__ __forceinline__ float warp_dot(const float (&a)[4], const float (&b)[4]) {
  float part = a[0] * b[0];
  part = fmaf(a[1], b[1], part);
  part = fmaf(a[2], b[2], part);
  part = fmaf(a[3], b[3], part);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
  return part;
}

struct Entry {
  int64_t row0;  // element offset of frame 0's head row
  int64_t stride;  // elements between consecutive frames' rows
};

__device__ __forceinline__ Entry locate(int64_t entry, int64_t frames, int64_t tokens, int64_t heads) {
  const int64_t h = entry % heads, t = (entry / heads) % tokens, s = entry / (heads * tokens);
  const int64_t width = heads * kHeadDim;
  return {((s * frames) * tokens + t) * width + h * kHeadDim, tokens * width};
}

__global__ void __launch_bounds__(32 * kWarps) k_temporal_attention_fwd(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                                                                         float scale, int64_t frames, int64_t tokens, int64_t heads,
                                                                         int64_t entries) {
  const int lane = threadIdx.x & 31;
  const int64_t entry = static_cast<int64_t>(blockIdx.x) * kWarps + threadIdx.x / 32;
  if (entry >= entries) return;
  const Entry e = locate(entry, frames, tokens, heads);
  float kf[kFrames][4], vf[kFrames][4];
#pragma unroll
  for (int f = 0; f < kFrames; ++f) {
    if (f < frames) {
      load_row(k + e.row0 + f * e.stride, lane, kf[f]);
      load_row(v + e.row0 + f * e.stride, lane, vf[f]);
    }
  }
#pragma unroll
  for (int i = 0; i < kFrames; ++i) {
    if (i >= frames) break;
    float qf[4];
    load_row(q + e.row0 + i * e.stride, lane, qf);
    float z[kFrames];
    float m = -3.0e38f;
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      z[j] = round_bf(round_bf(warp_dot(qf, kf[j])) * scale);
      m = z[j] > m ? z[j] : m;
    }
    float l = 0.0f;
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      z[j] = expf(z[j] - m);
      l += z[j];
    }
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      const float p = round_bf(z[j] / l);
#pragma unroll
      for (int c = 0; c < 4; ++c) o[c] = fmaf(p, vf[j][c], o[c]);
    }
    store_row(out + e.row0 + i * e.stride, lane, o);
  }
}

__global__ void __launch_bounds__(32 * kWarps) k_temporal_attention_bwd(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* d_out,
                                                                         uint16_t* d_q, uint16_t* d_k, uint16_t* d_v, float scale, int64_t frames,
                                                                         int64_t tokens, int64_t heads, int64_t entries) {
  const int lane = threadIdx.x & 31;
  const int64_t entry = static_cast<int64_t>(blockIdx.x) * kWarps + threadIdx.x / 32;
  if (entry >= entries) return;
  const Entry e = locate(entry, frames, tokens, heads);
  float qf[kFrames][4], kf[kFrames][4], vf[kFrames][4], dk[kFrames][4], dv[kFrames][4];
#pragma unroll
  for (int f = 0; f < kFrames; ++f) {
    if (f < frames) {
      load_row(q + e.row0 + f * e.stride, lane, qf[f]);
      load_row(k + e.row0 + f * e.stride, lane, kf[f]);
      load_row(v + e.row0 + f * e.stride, lane, vf[f]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) dk[f][c] = dv[f][c] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < kFrames; ++i) {
    if (i >= frames) break;
    float dm[4];
    load_row(d_out + e.row0 + i * e.stride, lane, dm);
    // the forward's probabilities, fp32 (p) and as the P V GEMM consumed them (pb)
    float p[kFrames], dp[kFrames];
    float m = -3.0e38f;
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      p[j] = round_bf(round_bf(warp_dot(qf[i], kf[j])) * scale);
      m = p[j] > m ? p[j] : m;
    }
    float l = 0.0f;
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      p[j] = expf(p[j] - m);
      l += p[j];
    }
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      p[j] /= l;
      dp[j] = round_bf(warp_dot(dm, vf[j]));
      dot = fmaf(p[j], dp[j], dot);
    }
    float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kFrames; ++j) {
      if (j > i) break;
      const float g = round_bf(round_bf(p[j] * (dp[j] - dot)) * scale), pb = round_bf(p[j]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        dq[c] = fmaf(g, kf[j][c], dq[c]);
        dk[j][c] = fmaf(g, qf[i][c], dk[j][c]);
        dv[j][c] = fmaf(pb, dm[c], dv[j][c]);
      }
    }
    store_row(d_q + e.row0 + i * e.stride, lane, dq);
  }
#pragma unroll
  for (int f = 0; f < kFrames; ++f) {
    if (f >= frames) break;
    store_row(d_k + e.row0 + f * e.stride, lane, dk[f]);
    store_row(d_v + e.row0 + f * e.stride, lane, dv[f]);
  }
}

void check_shape(int64_t frames, int64_t head_dim) {
  if (head_dim != kHeadDim) throw std::runtime_error("temporal attention: head_dim must be " + std::to_string(kHeadDim));
  if (frames < 1 || frames > kFrames) throw std::runtime_error("temporal attention: frames must be 1.." + std::to_string(kFrames));
}

void check_temporal_launch(const char* name) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
}

}  // namespace

void temporal_attention_forward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float scale, int64_t sequences,
                                     int64_t frames, int64_t tokens, int64_t heads, int64_t head_dim) {
  check_shape(frames, head_dim);
  const int64_t entries = sequences * tokens * heads;
  if (entries <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "temporal_attention_fwd", entries * frames * frames);
  const unsigned grid = static_cast<unsigned>((entries + kWarps - 1) / kWarps);
  k_temporal_attention_fwd<<<grid, 32 * kWarps, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(q, k, v, out, scale, frames, tokens,
                                                                                                                     heads, entries);
  check_temporal_launch("k_temporal_attention_fwd");
}

void temporal_attention_backward_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* d_out, uint16_t* d_q, uint16_t* d_k,
                                      uint16_t* d_v, float scale, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads, int64_t head_dim) {
  check_shape(frames, head_dim);
  const int64_t entries = sequences * tokens * heads;
  if (entries <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", "temporal_attention_bwd", entries * frames * frames);
  const unsigned grid = static_cast<unsigned>((entries + kWarps - 1) / kWarps);
  k_temporal_attention_bwd<<<grid, 32 * kWarps, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(q, k, v, d_out, d_q, d_k, d_v, scale,
                                                                                                                     frames, tokens, heads, entries);
  check_temporal_launch("k_temporal_attention_bwd");
}

}  // namespace kernels
}  // namespace flashrt_train
