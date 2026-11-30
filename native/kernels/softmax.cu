// Attention helpers: rotary embedding, the masked row softmax and its backward (by chunks, and by a warp per row),
// the head permutations.
#include "kernels/common.cuh"
#include "targets/target.h"

namespace flashrt_train::kernels {

namespace {

// ---- attention -----------------------------------------------------------------------------------
__global__ void k_rope(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t len,
                       int64_t heads, int64_t head_dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const float value = bf16_load(x[i]);
  const float rotated = d < half ? -bf16_load(x[i + half]) : bf16_load(x[i - half]);
  const int64_t t = (b * len + l) * head_dim + d;
  out[i] = bf16_store(value * bf16_load(cos[t]) + rotated * bf16_load(sin[t]));
}

// The same by 16-byte vectors along head_dim (head_dim % 16 == 0: a vector and its rotated partner stay within a half).
__global__ void k_rope_vec(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t len, int64_t heads,
                           int64_t head_dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim + d;
  float v[8], r[8], c[8], s[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(x + (d < half ? i + half : i - half), r);
  Vec16<uint16_t>::load(cos + t, c);
  Vec16<uint16_t>::load(sin + t, s);
  for (int k = 0; k < 8; ++k) v[k] = v[k] * c[k] + (d < half ? -r[k] : r[k]) * s[k];
  Vec16<uint16_t>::store(out + i, v);
}

// Rotary embedding of `count` tokens of every sample of a [batch, in_len] layout (from token in_first) into tokens
// out_first.. of a [batch, out_len] layout, with the table rows of the output's tokens ([batch, out_len, head_dim]):
// k_rope_vec's loads, products and sum per element, without a copy of the rows into the output's layout first.
__global__ void k_rope_rows_vec(const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* out,
                                int64_t out_len, int64_t out_first, int64_t count, int64_t heads, int64_t head_dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per_token = heads * head_dim, per_sample = count * per_token;
  const int64_t b = (j * 8) / per_sample, within = (j * 8) % per_sample, l = within / per_token, e = within % per_token;
  const int64_t i = (b * in_len + in_first + l) * per_token + e, o = (b * out_len + out_first + l) * per_token + e;
  const int64_t d = e % head_dim;
  const int64_t half = head_dim / 2;
  const int64_t t = (b * out_len + out_first + l) * head_dim + d;
  float v[8], r[8], c[8], s[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(x + (d < half ? i + half : i - half), r);
  Vec16<uint16_t>::load(cos + t, c);
  Vec16<uint16_t>::load(sin + t, s);
  for (int k = 0; k < 8; ++k) v[k] = v[k] * c[k] + (d < half ? -r[k] : r[k]) * s[k];
  Vec16<uint16_t>::store(out + o, v);
}

// Masked softmax over rows t of z = bf16(logit * scale) in fp32, like PyTorch's float softmax: row max and count of
// allowed keys, then sum(exp(z - max)) over allowed keys, both chunked; outputs elementwise. A row with no allowed key
// yields the uniform distribution. The mask row of t is allowed[(b * q_len + q) * k_len ..] (query rows grouped as
// (position, head)).
constexpr float kLowestFloat = -3.4028235e38f;  // numeric_limits is host-only in device code

inline __host__ __device__ float scaled_logit(uint16_t logit, float scale) { return bf16_load(bf16_store(bf16_load(logit) * scale)); }

// fp32 logits (Step's fp32 attention scores): z = logit * scale in fp32, the rounding point of the host's fused
// attention kernels, which keep the scores in fp32 up to the softmax.
inline __host__ __device__ float scaled_logit(float logit, float scale) { return logit * scale; }

inline __host__ __device__ const uint8_t* mask_row(const uint8_t* allowed, int64_t t, int64_t q_len, int64_t heads, int64_t pitch) {
  const int64_t per_batch = q_len * heads;
  return allowed + ((t / per_batch) * q_len + (t % per_batch) / heads) * pitch;
}

// Softmax rows reduce over a fixed partition of the keys into kSoftmaxChunks sets: set c holds the keys
// kSegmentKeys * j + kLaneKeys * c + i (i < kLaneKeys), one 16-byte run of bf16 per 256-key segment, taken in key
// order; the set partials are combined in set order. The warp kernels give set c to lane c (a warp-wide load then
// covers 512 contiguous bytes); the long-row kernels below give it to a thread.
constexpr int64_t kSoftmaxChunks = 32;

constexpr int64_t kLaneKeys = 8;

constexpr int64_t kSegmentKeys = kSoftmaxChunks * kLaneKeys;  // 256

// Visits the keys of set c of a row of k_len keys in key order.
template <typename F>
__host__ __device__ __forceinline__ void for_softmax_set(int64_t c, int64_t k_len, F&& f) {
  for (int64_t begin = c * kLaneKeys; begin < k_len; begin += kSegmentKeys) {
    const int64_t end = begin + kLaneKeys < k_len ? begin + kLaneKeys : k_len;
    for (int64_t k = begin; k < end; ++k) f(k);
  }
}

// Row max and count of allowed keys of z = scaled_logit(logit, scale). TL: the logits' element type (uint16_t: bf16
// rows, float: fp32 rows), here and in the softmax kernels below.
template <typename TL>
struct SoftmaxMaxCount {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 2;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  float scale;
  float* row_max;
  float* row_count;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const TL* row = logits + t * k_pitch;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float max_z = kLowestFloat, count = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const bool on = mask == nullptr || mask[k] != 0;
      const float z = scaled_logit(row[k], scale);
      max_z = (on && z > max_z) ? z : max_z;
      count += on ? 1.0f : 0.0f;
    });
    out[0] = max_z;
    out[1] = count;
  }
  __device__ void finish(int64_t t, const float* parts) const {
    float max_z = kLowestFloat, count = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) {
      const float m = parts[c];
      max_z = m > max_z ? m : max_z;
      count += parts[chunks + c];
    }
    row_max[t] = max_z;
    row_count[t] = count;
  }
};

// sum over allowed keys of exp(z - max).
template <typename TL>
struct SoftmaxExpSum {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  const float* row_max;
  float scale;
  float* row_sum;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const TL* row = logits + t * k_pitch;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    const float max_z = row_max[t];
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const float e = std::exp(scaled_logit(row[k], scale) - max_z);
      acc += (mask == nullptr || mask[k] != 0) ? e : 0.0f;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { row_sum[t] = ordered_sum(*this, parts, 0); }
};

template <typename TL>
__global__ void k_softmax_out(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                              const float* row_sum, uint16_t* out, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 : true;
  const uint16_t p = bf16_store(std::exp(scaled_logit(logits[at], scale) - row_max[t]) / row_sum[t]);
  const uint16_t uniform = bf16_store(1.0f / static_cast<float>(k_len));
  out[at] = row_count[t] == 0.0f ? uniform : (on ? p : static_cast<uint16_t>(0));
}

// Backward: p is the fp32 probability the forward produced before rounding (uniform for rows with no allowed key).
// dot = sum(p * dp) is chunked; as in eager, the fp32 softmax grad is rounded to bf16 at the cast back to the bf16
// scaled logits, then the bf16 `* scale` backward rounds again.
template <typename TL>
inline __host__ __device__ float softmax_prob(TL logit, float scale, float max_z, float count, float sum, int64_t k_len) {
  return count == 0.0f ? 1.0f / static_cast<float>(k_len) : std::exp(scaled_logit(logit, scale) - max_z) / sum;
}

// sum over keys of p * dp with p recomputed from the logits and the row statistics (softmax backward).
template <typename TL>
struct SoftmaxDot {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, q_len, heads;
  const TL* logits;
  const uint8_t* allowed;
  const float* row_max;
  const float* row_count;
  const float* row_sum;
  const uint16_t* grad_probs;
  float scale;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const bool empty = row_count[t] == 0.0f;
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const bool on = empty || mask == nullptr || mask[k] != 0;
      const float p = softmax_prob(logits[t * k_pitch + k], scale, row_max[t], row_count[t], row_sum[t], k_len);
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_pitch + k]), acc) : acc;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

// The same from kept fp32 probabilities.
struct ProbsDot {
  static constexpr bool kCoop = false;
  static constexpr int kOut = 1;
  int64_t chunks, k_len, k_pitch, p_pitch, q_len, heads;
  const float* probs;
  const uint8_t* allowed;
  const uint16_t* grad_probs;
  float* dot;
  __device__ void chunk(int64_t t, int64_t c, float* out) const {
    const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
    float acc = 0.0f;
    for_softmax_set(c, k_len, [&](int64_t k) {
      const float p = probs[t * p_pitch + k];
      const bool on = mask == nullptr || mask[k] != 0 || p != 0.0f;
      acc = on ? std::fma(p, bf16_load(grad_probs[t * k_pitch + k]), acc) : acc;
    });
    out[0] = acc;
  }
  __device__ void finish(int64_t t, const float* parts) const { dot[t] = ordered_sum(*this, parts, 0); }
};

// kProbsOut: also writes the bf16 probabilities k_softmax_out writes (p is its quotient for a row with an allowed key,
// its uniform value for a row without one; 0 where the key does not take part).
template <typename TL, bool kProbsOut = false>
__global__ void k_softmax_bwd_out(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                  const float* row_sum, const float* row_dot, const uint16_t* grad_probs, uint16_t* grad_logits, uint16_t* probs_out,
                                  float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = row_count[t] == 0.0f || allowed == nullptr || mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0;
  const float p = softmax_prob(logits[at], scale, row_max[t], row_count[t], row_sum[t], k_len);
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[at]) - row_dot[t]))) * scale);
  if constexpr (kProbsOut) probs_out[at] = on ? bf16_store(p) : static_cast<uint16_t>(0);
  grad_logits[at] = on ? g : static_cast<uint16_t>(0);
}

// k_softmax_out that also writes the fp32 probabilities it rounds: 0 for masked keys, uniform for rows without an
// allowed key. With those, a key takes part in the backward iff it is unmasked or its probability is nonzero, which is
// exactly the logits-based rule (empty rows are uniform, masked keys of other rows are 0).
template <typename TL>
__global__ void k_softmax_out_probs(const TL* logits, const uint8_t* allowed, const float* row_max, const float* row_count,
                                    const float* row_sum, uint16_t* out, float* probs, float scale, int64_t q_len, int64_t heads,
                                    int64_t k_len, int64_t k_pitch, int64_t p_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const bool on = allowed ? mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 : true;
  const bool empty = row_count[t] == 0.0f;
  const float p = std::exp(scaled_logit(logits[at], scale) - row_max[t]) / row_sum[t];
  const float uniform = 1.0f / static_cast<float>(k_len);
  probs[t * p_pitch + k] = empty ? uniform : (on ? p : 0.0f);
  out[at] = empty ? bf16_store(uniform) : (on ? bf16_store(p) : static_cast<uint16_t>(0));
}

__global__ void k_softmax_bwd_from_probs(const float* probs, const uint8_t* allowed, const float* row_dot, const uint16_t* grad_probs,
                                         uint16_t* grad_logits, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                         int64_t p_pitch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t t = i / k_len, k = i % k_len, at = t * k_pitch + k;
  const float p = probs[t * p_pitch + k];
  const bool on = allowed == nullptr || mask_row(allowed, t, q_len, heads, k_pitch)[k] != 0 || p != 0.0f;
  const uint16_t g = bf16_store(bf16_load(bf16_store(p * (bf16_load(grad_probs[at]) - row_dot[t]))) * scale);
  grad_logits[at] = on ? g : static_cast<uint16_t>(0);
}

// ---- warp softmax ---------------------------------------------------------------------------------
// Rows of at most kWarpSoftmaxMaxKeys keys: one warp per row, the whole masked softmax in one launch. Lane l owns key
// set l (for_softmax_set), keeps its scaled logits, mask bits and gradients in registers across the passes, forms its
// set partials in key order, and the row totals are combined in set order by every lane in lockstep through shuffles:
// the arithmetic of the long-row kernels. Rows are accessed by 16-byte runs where k_len and the bases allow
// (Align::k16: k_len % 8 == 0), by 4-byte pieces when k_len is even (Align::k4), else element by element; the key
// ownership is the same in every case.
constexpr int kSoftmaxWarps = 8;                            // rows per block

constexpr int64_t kWarpSoftmaxMaxKeys = 8 * kSegmentKeys;  // 2048

constexpr int kRun = static_cast<int>(kLaneKeys);

enum class Align { k16, k4, k2 };

// Keys of a lane's run that exist, given the run's first key.
__device__ __forceinline__ int run_keys(int64_t begin, int64_t k_len) {
  const int64_t n = k_len - begin;
  return n <= 0 ? 0 : (n < kLaneKeys ? static_cast<int>(n) : kRun);
}

template <Align A>
__device__ __forceinline__ void load_run_bf16(const uint16_t* p, int n, float* out) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      Vec16<uint16_t>::load(p, out);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v) {
      if (2 * v < n) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(p + 2 * v);
        out[2 * v] = bf16_load(static_cast<uint16_t>(w & 0xffffu));
        out[2 * v + 1] = bf16_load(static_cast<uint16_t>(w >> 16));
      } else {
        out[2 * v] = out[2 * v + 1] = 0.0f;
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) out[i] = i < n ? bf16_load(p[i]) : 0.0f;
}

template <Align A>
__device__ __forceinline__ void store_run_bf16(uint16_t* p, int n, const float* v) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      Vec16<uint16_t>::store(p, v);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int w = 0; w < kRun / 2; ++w)
      if (2 * w < n)
        *reinterpret_cast<uint32_t*>(p + 2 * w) =
            static_cast<uint32_t>(bf16_store(v[2 * w])) | (static_cast<uint32_t>(bf16_store(v[2 * w + 1])) << 16);
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i)
    if (i < n) p[i] = bf16_store(v[i]);
}

template <Align A>
__device__ __forceinline__ void load_run_f32(const float* p, int n, float* out) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
      out[0] = a.x;
      out[1] = a.y;
      out[2] = a.z;
      out[3] = a.w;
      out[4] = b.x;
      out[5] = b.y;
      out[6] = b.z;
      out[7] = b.w;
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v) {
      if (2 * v < n) {
        const float2 w = *reinterpret_cast<const float2*>(p + 2 * v);
        out[2 * v] = w.x;
        out[2 * v + 1] = w.y;
      } else {
        out[2 * v] = out[2 * v + 1] = 0.0f;
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) out[i] = i < n ? p[i] : 0.0f;
}

template <Align A>
__device__ __forceinline__ void store_run_f32(float* p, int n, const float* v) {
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
      return;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int w = 0; w < kRun / 2; ++w)
      if (2 * w < n) *reinterpret_cast<float2*>(p + 2 * w) = make_float2(v[2 * w], v[2 * w + 1]);
    return;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i)
    if (i < n) p[i] = v[i];
}

// Bit i set iff key i of the run exists and is allowed; a null mask allows every key.
template <Align A>
__device__ __forceinline__ uint32_t load_run_mask(const uint8_t* m, int n) {
  if (m == nullptr) return n >= kRun ? 0xffu : ((1u << n) - 1u);
  uint32_t bits = 0;
  if constexpr (A == Align::k16) {
    if (n == kRun) {
      const uint2 w = *reinterpret_cast<const uint2*>(m);
      const uint32_t h[2] = {w.x, w.y};
#pragma unroll
      for (int i = 0; i < kRun; ++i) bits |= (((h[i / 4] >> (8 * (i % 4))) & 0xffu) != 0u ? 1u : 0u) << i;
      return bits;
    }
  } else if constexpr (A == Align::k4) {
#pragma unroll
    for (int v = 0; v < kRun / 2; ++v)
      if (2 * v < n) {
        const uint32_t w = *reinterpret_cast<const uint16_t*>(m + 2 * v);
        bits |= ((w & 0xffu) != 0u ? 1u : 0u) << (2 * v);
        bits |= ((w >> 8) != 0u ? 1u : 0u) << (2 * v + 1);
      }
    return bits;
  }
#pragma unroll
  for (int i = 0; i < kRun; ++i) bits |= (i < n && m[i] != 0 ? 1u : 0u) << i;
  return bits;
}

struct WarpRowStats {
  float max_z, count, sum;
};

// Every lane returns the 32 lane partials added in lane order.
__device__ __forceinline__ float lane_ordered_sum(float part) {
  float acc = 0.0f;
#pragma unroll
  for (int l = 0; l < 32; ++l) acc += __shfl_sync(0xffffffffu, part, l);
  return acc;
}

// A run of logits of either element type (the fp32 rows share the bf16 rows' pitch, so a run's alignment class
// carries over: 16-byte runs of bf16 are 32-byte runs of fp32).
template <Align A>
__device__ __forceinline__ void load_run_logits(const uint16_t* p, int n, float* out) { load_run_bf16<A>(p, n, out); }

template <Align A>
__device__ __forceinline__ void load_run_logits(const float* p, int n, float* out) { load_run_f32<A>(p, n, out); }

// Loads the lane's share of a row (z = scaled_logit(logit, scale) per key: bf16(logit * scale) for bf16 rows, logit *
// scale in fp32 for fp32 rows; mask bits and key count per run) and returns the row's max and count of allowed keys
// (exact in any order) and its sum of exp(z - max) over the allowed keys in the stated order. On return `e` holds
// exp(z - max) per key (the output pass divides it by the sum: the same expf value, computed once); runs no key fills
// are skipped.
template <int kSeg, Align A, typename TL>
__device__ __forceinline__ WarpRowStats warp_softmax_load(const TL* row, const uint8_t* mask, float scale, int64_t k_len, int lane,
                                                          float (&e)[kSeg][kRun], uint32_t (&on)[kSeg], int (&n)[kSeg]) {
  float max_z = kLowestFloat, count = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    n[j] = run_keys(begin, k_len);
    if (n[j] > 0) {
      load_run_logits<A>(row + begin, n[j], e[j]);
      on[j] = load_run_mask<A>(mask ? mask + begin : nullptr, n[j]);
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        e[j][i] = std::is_same<TL, float>::value ? e[j][i] * scale : bf16_load(bf16_store(e[j][i] * scale));
        const bool o = (on[j] >> i) & 1u;
        max_z = (o && e[j][i] > max_z) ? e[j][i] : max_z;
        count += o ? 1.0f : 0.0f;
      }
    } else {
      on[j] = 0u;
#pragma unroll
      for (int i = 0; i < kRun; ++i) e[j][i] = 0.0f;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float m = __shfl_xor_sync(0xffffffffu, max_z, o);
    max_z = m > max_z ? m : max_z;
    count += __shfl_xor_sync(0xffffffffu, count, o);
  }
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      e[j][i] = std::exp(e[j][i] - max_z);
      part += ((on[j] >> i) & 1u) ? e[j][i] : 0.0f;
    }
  }
  return WarpRowStats{max_z, count, lane_ordered_sum(part)};
}

// Blocks per SM at least: two (16 warps) for rows of more than four segments, whose registers (up to 8 runs of 8 keys,
// their mask bits and gradients) would otherwise leave an SM with one block of these latency-bound warps; for rows of up
// to four segments the target's count (target::kWarpSoftmaxShortBlocks, kWarpSoftmaxShortBackwardBlocks), so more rows'
// loads are in flight where the class has the registers. The bound moves register allocation only: the instructions'
// arithmetic is the same.
template <int kSeg>
constexpr int kWarpSoftmaxBlocks = kSeg <= 4 ? target::kWarpSoftmaxShortBlocks : 2;

template <int kSeg>
constexpr int kWarpSoftmaxBackwardBlocks = kSeg <= 4 ? target::kWarpSoftmaxShortBackwardBlocks : 2;

// AP: the fp32 probabilities' alignment (their rows have their own pitch p_pitch). TL: the logits' element type.
template <int kSeg, Align A, Align AP, bool kProbs, typename TL>
__global__ void __launch_bounds__(32 * kSoftmaxWarps, kWarpSoftmaxBlocks<kSeg>)
    k_softmax_warp(const TL* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t q_len, int64_t heads, int64_t k_len,
                   int64_t k_pitch, int64_t p_pitch, int64_t rows) {
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
  float e[kSeg][kRun];
  uint32_t on[kSeg];
  int n[kSeg];
  const WarpRowStats st = warp_softmax_load<kSeg, A>(logits + t * k_pitch, mask, scale, k_len, lane, e, on, n);
  const bool empty = st.count == 0.0f;
  const float uniform = 1.0f / static_cast<float>(k_len);
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
    const int64_t at = t * k_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    float p[kRun];
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      const float q = e[j][i] / st.sum;
      p[i] = empty ? uniform : (((on[j] >> i) & 1u) ? q : 0.0f);
    }
    if constexpr (kProbs) store_run_f32<AP>(probs + t * p_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys, n[j], p);
    store_run_bf16<A>(out + at, n[j], p);
  }
}

// p: the lane's probabilities (recomputed from the logits, or the kept fp32 ones); on: whether the key takes part
// (k_softmax_bwd_out / k_softmax_bwd_from_probs's rule). dot = sum of p * dp over those keys in the stated order.
// kProbsOut (from the logits only): also writes the bf16 probabilities k_softmax_warp writes, the same values: a row with
// an allowed key has on = its mask bits and p = e / sum, the forward's quotient of the same e and sum, and 0 at its
// masked keys; a row without one has every bit on and p = 1 / k_len, the forward's uniform value.
template <int kSeg, Align A, Align AP, bool kFromProbs, bool kProbsOut, typename TL>
__global__ void __launch_bounds__(32 * kSoftmaxWarps, kWarpSoftmaxBackwardBlocks<kSeg>)
    k_softmax_bwd_warp(const TL* logits, const float* probs_in, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                       uint16_t* probs_out, float scale, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t p_pitch, int64_t rows) {
  static_assert(!(kFromProbs && kProbsOut), "the probabilities are written from the logits");
  const int lane = threadIdx.x & 31;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * kSoftmaxWarps + threadIdx.x / 32;
  if (t >= rows) return;
  const uint8_t* mask = allowed ? mask_row(allowed, t, q_len, heads, k_pitch) : nullptr;
  float p[kSeg][kRun];
  uint32_t on[kSeg];
  int n[kSeg];
  if constexpr (!kFromProbs) {
    const WarpRowStats st = warp_softmax_load<kSeg, A>(logits + t * k_pitch, mask, scale, k_len, lane, p, on, n);  // p: exp(z - max)
    const bool empty = st.count == 0.0f;
#pragma unroll
    for (int j = 0; j < kSeg; ++j) {
      if (empty || mask == nullptr) on[j] = load_run_mask<A>(nullptr, n[j]);
      if (n[j] == 0) continue;
#pragma unroll
      for (int i = 0; i < kRun; ++i) p[j][i] = empty ? 1.0f / static_cast<float>(k_len) : p[j][i] / st.sum;
    }
  } else {
    const float* prow = probs_in + t * p_pitch;
#pragma unroll
    for (int j = 0; j < kSeg; ++j) {
      const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
      n[j] = run_keys(begin, k_len);
      const int64_t off = n[j] > 0 ? begin : 0;
      load_run_f32<AP>(prow + off, n[j], p[j]);
      on[j] = load_run_mask<A>(mask ? mask + off : nullptr, n[j]);
#pragma unroll
      for (int i = 0; i < kRun; ++i) on[j] |= (i < n[j] && p[j][i] != 0.0f ? 1u : 0u) << i;
    }
  }
  const uint16_t* drow = grad_probs + t * k_pitch;
  float dp[kSeg][kRun];
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    const int64_t begin = static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    load_run_bf16<A>(drow + (n[j] > 0 ? begin : 0), n[j], dp[j]);
  }
  float part = 0.0f;
#pragma unroll
  for (int j = 0; j < kSeg; ++j)
#pragma unroll
    for (int i = 0; i < kRun; ++i) part = ((on[j] >> i) & 1u) ? std::fma(p[j][i], dp[j][i], part) : part;
  const float dot = lane_ordered_sum(part);
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    if (n[j] == 0) continue;
    const int64_t at = t * k_pitch + static_cast<int64_t>(j) * kSegmentKeys + lane * kLaneKeys;
    float g[kRun];
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      const float v = bf16_load(bf16_store(bf16_load(bf16_store(p[j][i] * (dp[j][i] - dot))) * scale));
      g[i] = ((on[j] >> i) & 1u) ? v : 0.0f;
    }
    if constexpr (kProbsOut) {
      float q[kRun];
#pragma unroll
      for (int i = 0; i < kRun; ++i) q[i] = ((on[j] >> i) & 1u) ? p[j][i] : 0.0f;
      store_run_bf16<A>(probs_out + at, n[j], q);
    }
    store_run_bf16<A>(grad_logits + at, n[j], g);
  }
}

template <typename K, typename... Args>
void launch_softmax_warp(const char* name, int64_t rows, int64_t k_len, K kernel, Args... args) {
  if (rows <= 0) return;
  const int64_t blocks = (rows + kSoftmaxWarps - 1) / kSoftmaxWarps;
  const ::flashrt_train::profile::Scope scope("op:", name, rows * k_len);
  kernel<<<static_cast<unsigned>(blocks), 32 * kSoftmaxWarps, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args..., rows);
  check_launch(name);
}

bool warp_softmax_fits(int64_t k_len) { return k_len <= kWarpSoftmaxMaxKeys; }

// Access width of softmax rows of the given pitch: the bf16 rows, the fp32 rows and the mask.
Align softmax_align(int64_t pitch, std::initializer_list<const void*> bf16_rows, std::initializer_list<const void*> f32_rows,
                    const void* mask) {
  const auto all = [](std::initializer_list<const void*> ps, size_t a) {
    for (const void* p : ps)
      if (!aligned_to(p, a)) return false;
    return true;
  };
  if (pitch % 8 == 0 && all(bf16_rows, 16) && all(f32_rows, 16) && aligned_to(mask, 8)) return Align::k16;
  if (pitch % 2 == 0 && all(bf16_rows, 4) && all(f32_rows, 8) && aligned_to(mask, 2)) return Align::k4;
  return Align::k2;
}

// Calls f(segments, align) with std::integral_constant arguments: the row's exact 256-key segment count (1..8; a lane
// then holds no register run that no key fills) and its Align.
template <typename F>
void softmax_dispatch(int64_t k_len, Align a, F&& f) {
  const auto with_align = [&](auto seg) {
    switch (a) {
      case Align::k16: f(seg, std::integral_constant<Align, Align::k16>{}); break;
      case Align::k4: f(seg, std::integral_constant<Align, Align::k4>{}); break;
      case Align::k2: f(seg, std::integral_constant<Align, Align::k2>{}); break;
    }
  };
  const int64_t segments = (k_len + kSegmentKeys - 1) / kSegmentKeys;
  switch (segments) {
    case 1: with_align(std::integral_constant<int, 1>{}); break;
    case 2: with_align(std::integral_constant<int, 2>{}); break;
    case 3: with_align(std::integral_constant<int, 3>{}); break;
    case 4: with_align(std::integral_constant<int, 4>{}); break;
    case 5: with_align(std::integral_constant<int, 5>{}); break;
    case 6: with_align(std::integral_constant<int, 6>{}); break;
    case 7: with_align(std::integral_constant<int, 7>{}); break;
    default: with_align(std::integral_constant<int, 8>{}); break;
  }
}

// f(segments, align, probs_align): the above with the fp32 probabilities' own alignment.
template <typename F>
void softmax_dispatch(int64_t k_len, Align a, Align ap, F&& f) {
  softmax_dispatch(k_len, a, [&](auto seg, auto al) {
    switch (ap) {
      case Align::k16: f(seg, al, std::integral_constant<Align, Align::k16>{}); break;
      case Align::k4: f(seg, al, std::integral_constant<Align, Align::k4>{}); break;
      case Align::k2: f(seg, al, std::integral_constant<Align, Align::k2>{}); break;
    }
  });
}

__global__ void k_permute_blhd_bhld(const uint16_t* in, uint16_t* out, int64_t len, int64_t heads, int64_t head_dim,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();  // index in the [b, h, l, d] output
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / head_dim) % len;
  const int64_t h = (i / (head_dim * len)) % heads;
  const int64_t b = i / (head_dim * len * heads);
  out[i] = in[((b * len + l) * heads + h) * head_dim + d];
}

// The same permutations by 16-byte pieces of the contiguous head_dim runs (head_dim % 8 == 0, 16-byte aligned bases).
__global__ void k_permute_blhd_bhld_vec(const uint4* in, uint4* out, int64_t len, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [b, h, l, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t l = (i / pieces) % len;
  const int64_t h = (i / (pieces * len)) % heads;
  const int64_t b = i / (pieces * len * heads);
  out[i] = in[((b * len + l) * heads + h) * pieces + p];
}

__global__ void k_permute_bhld_blhd_vec(const uint4* in, uint4* out, int64_t len, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [b, l, h, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t h = (i / pieces) % heads;
  const int64_t l = (i / (pieces * heads)) % len;
  const int64_t b = i / (pieces * heads * len);
  out[i] = in[((b * heads + h) * len + l) * pieces + p];
}

__global__ void k_permute_bhld_blhd(const uint16_t* in, uint16_t* out, int64_t len, int64_t heads, int64_t head_dim,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();  // index in the [b, l, h, d] output
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t h = (i / head_dim) % heads;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  out[i] = in[((b * heads + h) * len + l) * head_dim + d];
}

// Per-row softmax statistics (max and count of allowed z, sum(exp(z - max))) in scratch rows A, B, C.
struct SoftmaxStats {
  float* max_z;
  float* count;
  float* sum;
};

template <typename TL>
SoftmaxStats softmax_stats(const TL* logits, const uint8_t* allowed, float scale, int64_t rows, int64_t q_len, int64_t heads,
                           int64_t k_len, int64_t k_pitch) {
  const int64_t chunks = kSoftmaxChunks;
  const SoftmaxStats s{scratch(kRowA, rows), scratch(kRowB, rows), scratch(kRowC, rows)};
  row_reduce("softmax.max_count", rows, SoftmaxMaxCount<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, scale, s.max_z, s.count});
  row_reduce("softmax.expsum", rows, SoftmaxExpSum<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, s.max_z, scale, s.sum});
  return s;
}

// Alignment class of softmax rows whose logits are of type TL: bf16 logits share the bf16 rows' requirement, fp32
// logits are checked as fp32 rows (the same pitch, 16-byte runs at twice the bytes).
template <typename TL>
Align logits_align(int64_t pitch, const TL* logits, std::initializer_list<const void*> bf16_rows, const void* mask) {
  const Align rows = softmax_align(pitch, bf16_rows, {}, mask);
  const Align lg = std::is_same<TL, float>::value ? softmax_align(pitch, {}, {logits}, nullptr) : softmax_align(pitch, {logits}, {}, nullptr);
  return static_cast<int>(lg) > static_cast<int>(rows) ? lg : rows;  // the narrower access width of the two
}

// The masked softmax forward, the forward keeping its fp32 probabilities, and the backward recomputing them from the
// logits, for either logit type; the public functions below instantiate them.
template <typename TL>
void masked_softmax_impl(const TL* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch, int64_t q_len, int64_t heads,
                         int64_t k_len, int64_t k_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, logits_align(k_pitch, logits, {out}, allowed), [&](auto seg, auto al) {
      launch_softmax_warp("softmax_warp", rows, k_len, k_softmax_warp<decltype(seg)::value, decltype(al)::value, decltype(al)::value, false, TL>,
                          logits, allowed, out, static_cast<float*>(nullptr), scale, q_len, heads, k_len, k_pitch, k_pitch);
    });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  FRT_LAUNCH(k_softmax_out<TL>, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, scale, q_len, heads, k_len, k_pitch);
}

template <typename TL>
void masked_softmax_with_probs_impl(const TL* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  probs_pitch = probs_pitch > 0 ? probs_pitch : k_pitch;
  const int64_t rows = batch * q_len * heads;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, logits_align(k_pitch, logits, {out}, allowed), softmax_align(probs_pitch, {}, {probs}, nullptr),
                     [&](auto seg, auto al, auto alp) {
                       launch_softmax_warp("softmax_warp_probs", rows, k_len,
                                           k_softmax_warp<decltype(seg)::value, decltype(al)::value, decltype(alp)::value, true, TL>, logits, allowed,
                                           out, probs, scale, q_len, heads, k_len, k_pitch, probs_pitch);
                     });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  FRT_LAUNCH(k_softmax_out_probs<TL>, rows * k_len, logits, allowed, s.max_z, s.count, s.sum, out, probs, scale, q_len, heads, k_len, k_pitch,
             probs_pitch);
}

// probs_out (nullable): the forward's bf16 probabilities, written by the same pass (masked_softmax_backward_with_probs).
template <typename TL>
void masked_softmax_backward_impl(const TL* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits, uint16_t* probs_out,
                                  float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  const int64_t rows = batch * q_len * heads, chunks = kSoftmaxChunks;
  const auto with_probs_out = [&](auto f) {
    if (probs_out) {
      f(std::true_type{});
    } else {
      f(std::false_type{});
    }
  };
  if (warp_softmax_fits(k_len)) {
    const Align a = probs_out ? logits_align(k_pitch, logits, {grad_probs, grad_logits, probs_out}, allowed)
                              : logits_align(k_pitch, logits, {grad_probs, grad_logits}, allowed);
    softmax_dispatch(k_len, a, [&](auto seg, auto al) {
      with_probs_out([&](auto po) {
        launch_softmax_warp(po ? "softmax_bwd_warp_probs_out" : "softmax_bwd_warp", rows, k_len,
                            k_softmax_bwd_warp<decltype(seg)::value, decltype(al)::value, decltype(al)::value, false, decltype(po)::value, TL>, logits,
                            static_cast<const float*>(nullptr), allowed, grad_probs, grad_logits, probs_out, scale, q_len, heads, k_len, k_pitch,
                            k_pitch);
      });
    });
    return;
  }
  const SoftmaxStats s = softmax_stats(logits, allowed, scale, rows, q_len, heads, k_len, k_pitch);
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.dot", rows,
             SoftmaxDot<TL>{chunks, k_len, k_pitch, q_len, heads, logits, allowed, s.max_z, s.count, s.sum, grad_probs, scale, dot});
  with_probs_out([&](auto po) {
    FRT_LAUNCH((k_softmax_bwd_out<TL, decltype(po)::value>), rows * k_len, logits, allowed, s.max_z, s.count, s.sum, dot, grad_probs, grad_logits,
               probs_out, scale, q_len, heads, k_len, k_pitch);
  });
}

}  // namespace

void masked_softmax_backward_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs,
                                  uint16_t* grad_logits, float scale, int64_t batch, int64_t q_len, int64_t heads,
                                  int64_t k_len, int64_t k_pitch) {
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, static_cast<uint16_t*>(nullptr), scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_f32_logits(const float* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                        float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, static_cast<uint16_t*>(nullptr), scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             uint16_t* probs, float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  if (!probs) throw std::runtime_error("masked_softmax_backward_with_probs_bf16: no probabilities to write");
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, probs, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_with_probs_f32_logits(const float* logits, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                                   uint16_t* probs, float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len,
                                                   int64_t k_pitch) {
  if (!probs) throw std::runtime_error("masked_softmax_backward_with_probs_f32_logits: no probabilities to write");
  masked_softmax_backward_impl(logits, allowed, grad_probs, grad_logits, probs, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_from_probs_bf16(const float* probs, const uint8_t* allowed, const uint16_t* grad_probs, uint16_t* grad_logits,
                                             float scale, int64_t batch, int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch,
                                             int64_t probs_pitch) {
  k_pitch = k_pitch > 0 ? k_pitch : k_len;
  probs_pitch = probs_pitch > 0 ? probs_pitch : k_pitch;
  const int64_t rows = batch * q_len * heads, chunks = kSoftmaxChunks;
  if (warp_softmax_fits(k_len)) {
    softmax_dispatch(k_len, softmax_align(k_pitch, {grad_probs, grad_logits}, {}, allowed), softmax_align(probs_pitch, {}, {probs}, nullptr),
                     [&](auto seg, auto al, auto alp) {
                       launch_softmax_warp("softmax_bwd_warp_probs", rows, k_len,
                                           k_softmax_bwd_warp<decltype(seg)::value, decltype(al)::value, decltype(alp)::value, true, false, uint16_t>,
                                           static_cast<const uint16_t*>(nullptr), probs, allowed, grad_probs, grad_logits,
                                           static_cast<uint16_t*>(nullptr), scale, q_len, heads, k_len, k_pitch, probs_pitch);
                     });
    return;
  }
  float* dot = scratch(kRowD, rows);
  row_reduce("softmax.probs_dot", rows, ProbsDot{chunks, k_len, k_pitch, probs_pitch, q_len, heads, probs, allowed, grad_probs, dot});
  FRT_LAUNCH(k_softmax_bwd_from_probs, rows * k_len, probs, allowed, dot, grad_probs, grad_logits, scale, q_len, heads, k_len, k_pitch, probs_pitch);
}

void rope_bf16(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t batch, int64_t len,
               int64_t heads, int64_t head_dim) {
  if (head_dim % 16 == 0 && aligned_to(x, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_rope_vec, batch * len * heads * head_dim / 8, x, cos, sin, out, len, heads, head_dim);
    return;
  }
  FRT_LAUNCH(k_rope, batch * len * heads * head_dim, x, cos, sin, out, len, heads, head_dim);
}

bool rope_rows_bf16(const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t out_len,
                    int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t head_dim) {
  if (in_first < 0 || out_first < 0 || in_first + count > in_len || out_first + count > out_len) {
    throw std::runtime_error("rope_rows_bf16: tokens outside the layouts");
  }
  if (!(head_dim % 16 == 0 && aligned_to(x, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(out, 16))) return false;
  FRT_LAUNCH(k_rope_rows_vec, batch * count * heads * head_dim / 8, x, in_len, in_first, cos, sin, out, out_len, out_first, count, heads, head_dim);
  return true;
}

void masked_softmax_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch,
                         int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_impl(logits, allowed, out, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch, int64_t q_len,
                               int64_t heads, int64_t k_len, int64_t k_pitch) {
  masked_softmax_impl(logits, allowed, out, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_with_probs_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                    int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  masked_softmax_with_probs_impl(logits, allowed, out, probs, scale, batch, q_len, heads, k_len, k_pitch, probs_pitch);
}

void masked_softmax_with_probs_f32_logits(const float* logits, const uint8_t* allowed, uint16_t* out, float* probs, float scale, int64_t batch,
                                          int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch, int64_t probs_pitch) {
  masked_softmax_with_probs_impl(logits, allowed, out, probs, scale, batch, q_len, heads, k_len, k_pitch, probs_pitch);
}

void permute_blhd_to_bhld_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    const int64_t pieces = head_dim / 8;
    FRT_LAUNCH(k_permute_blhd_bhld_vec, batch * len * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), len,
               heads, pieces);
    return;
  }
  FRT_LAUNCH(k_permute_blhd_bhld, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}

void permute_bhld_to_blhd_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 == 0 && aligned_to(in, 16) && aligned_to(out, 16)) {
    const int64_t pieces = head_dim / 8;
    FRT_LAUNCH(k_permute_bhld_blhd_vec, batch * len * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), len,
               heads, pieces);
    return;
  }
  FRT_LAUNCH(k_permute_bhld_blhd, batch * len * heads * head_dim, in, out, len, heads, head_dim);
}
}  // namespace flashrt_train::kernels
