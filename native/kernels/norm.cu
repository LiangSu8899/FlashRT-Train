// Normalization, forward and backward: RMSNorm, AdaRMS, LayerNorm, their row statistics and column reductions.
#include "kernels/common.cuh"

#include <type_traits>

namespace flashrt_train::kernels {

namespace {

// ---- normalization -------------------------------------------------------------------------------
// Row statistics accumulate in fp32, as PyTorch's float reductions do (x.float().pow(2).mean(-1), fp32 LayerNorm).
// Reductions run one thread per (row, chunk of kReduceChunk elements), then a short per-row pass sums the chunk
// results in order: a thread per row looping over the whole row caps parallelism at the row count (256 for SigLIP).
inline __host__ __device__ int64_t reduce_chunks(int64_t dim) { return (dim + kReduceChunk - 1) / kReduceChunk; }

struct ChunkSpan {
  int64_t row, begin, end;  // element range [begin, end) within the row
};

inline __host__ __device__ ChunkSpan chunk_span(int64_t i, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  const int64_t begin = (i % chunks) * kReduceChunk;
  return {i / chunks, begin, begin + kReduceChunk < dim ? begin + kReduceChunk : dim};
}

// Element range of chunk c of a row of `dim` elements.
inline __host__ __device__ ChunkSpan chunk_of(int64_t row, int64_t c, int64_t dim) {
  const int64_t begin = c * kReduceChunk;
  return {row, begin, begin + kReduceChunk < dim ? begin + kReduceChunk : dim};
}

inline __host__ __device__ bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template <typename T>
__device__ __forceinline__ void load_run8(const T* p, int n, bool vec, float* out) {
  if (vec && n == kRowRun) {
    if constexpr (std::is_same<T, uint16_t>::value) {
      Vec16<uint16_t>::load(p, out);
    } else {
      Vec16<float>::load(p, out);
      Vec16<float>::load(p + 4, out + 4);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) out[i] = i < n ? load_f32(p[i]) : 0.0f;
}

// ---- the normalizations' element arithmetic ----
// One function per normalization, shared by its scalar, 8-wide and one-launch kernels, every rounding point written
// out (__fmul_rn, __fadd_rn, __fsub_rn and __fdiv_rn are never contracted into a multiply-add; __fmaf_rn is one), so
// those kernels compute the same bits by construction.

// The RMS norm: x * inv * (1 + w).
__device__ __forceinline__ float rms_norm_element(float x, float inv, float w) { return __fmul_rn(__fmul_rn(x, inv), __fadd_rn(1.0f, w)); }

// LayerNorm: fma((x - mean) * inv, w, b).
__device__ __forceinline__ float layer_norm_element(float x, float mean, float inv, float w, float b) {
  return __fmaf_rn(__fmul_rn(__fsub_rn(x, mean), inv), w, b);
}

// The adaptive RMS norm: fma(x * inv, 1 + scale, shift).
__device__ __forceinline__ float ada_rms_norm_element(float x, float inv, float scale, float shift) {
  return __fmaf_rn(__fmul_rn(x, inv), __fadd_rn(1.0f, scale), shift);
}

// The RMS norms' backward (the weight's or the adaptive scale s): a row's coef = (r * r * r / dim) * sum(g * x) with r its
// inv, then dx = fma(r, g, -(coef * x)) with g = dy * (1 + s).
__device__ __forceinline__ float rms_backward_coef(float r, float sum_gx, int64_t dim) {
  return __fmul_rn(__fdiv_rn(__fmul_rn(__fmul_rn(r, r), r), static_cast<float>(dim)), sum_gx);
}
__device__ __forceinline__ float rms_backward_element(float x, float dy, float s, float r, float coef) {
  const float g = __fmul_rn(dy, __fadd_rn(1.0f, s));
  return __fmaf_rn(r, g, -__fmul_rn(coef, x));
}

// LayerNorm's backward: a row's mean_g = sum(g) / dim and mean_gx = sum(g * x_hat) / dim, then
// dx = inv * fma(-x_hat, mean_gx, g - mean_g) with g = dy * w, x_hat = (x - mean) * inv.
__device__ __forceinline__ float layer_norm_backward_element(float x, float dy, float w, float mean, float inv, float mean_g, float mean_gx) {
  const float g = __fmul_rn(dy, w);
  const float x_hat = __fmul_rn(__fsub_rn(x, mean), inv);
  return __fmul_rn(inv, __fmaf_rn(-x_hat, mean_gx, __fsub_rn(g, mean_g)));
}

// An input gradient written into the residual stream's: bf16(bf16(dx) + residual), the sum add_bf16 forms of the two
// rounded values.
__device__ __forceinline__ float plus_residual(float dx, float residual) { return __fadd_rn(bf16_load(bf16_store(dx)), residual); }

// Eight consecutive elements of a 16-byte aligned run: one bf16 vector or two fp32 ones.
template <typename T>
__device__ __forceinline__ void load8(const T* p, float (&v)[8]) {
  if constexpr (std::is_same<T, uint16_t>::value) {
    Vec16<uint16_t>::load(p, v);
  } else {
    Vec16<float>::load(p, v);
    Vec16<float>::load(p + 4, v + 4);
  }
}
template <typename T>
__device__ __forceinline__ void store8(T* p, const float (&v)[8]) {
  if constexpr (std::is_same<T, uint16_t>::value) {
    Vec16<uint16_t>::store(p, v);
  } else {
    Vec16<float>::store(p, v);
    Vec16<float>::store(p + 4, v + 4);
  }
}

// Row statistics over `dim` elements (one row per block).
template <typename X>
struct RowInvRms {  // inv = 1 / sqrt(mean(x^2) + eps)
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  float* inv;
  float eps;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const { acc[0] = std::fma(in[0][i], in[0][i], acc[0]); }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = load_f32(x[r * dim + d]);
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

template <typename X>
struct RowMean {
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  float* mean;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const { acc[0] += in[0][i]; }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) acc += load_f32(x[r * dim + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { mean[r] = ordered_sum(*this, parts, 0) / static_cast<float>(dim); }
};

template <typename X>
struct RowCenteredInvStd {  // inv = 1 / sqrt(mean((x - mean)^2) + eps)
  static constexpr int kOut = 1, kIn = 1;
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  const float* mean;
  float* inv;
  float eps;
  __host__ __device__ bool aligned() const { return aligned16(x); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const { load_run8(x + r * dim + k0, n, vec, in[0]); }
  __device__ void step(int64_t r, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float v = in[0][i] - mean[r];
    acc[0] = std::fma(v, v, acc[0]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float v = load_f32(x[r * dim + d]) - mean[r];
      acc = std::fma(v, v, acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { inv[r] = 1.0f / std::sqrt(ordered_sum(*this, parts, 0) / static_cast<float>(dim) + eps); }
};

// ---- a row's norm in one launch ----
// The row's statistics by the lanes exactly as k_row_reduce_coop computes them (the functors' run, step and finish:
// the same operations in the same order), every lane keeping the run of elements it loaded, then each lane writes the
// outputs of its own elements: the elementwise kernels' expressions on values already in registers, without a second
// pass over the row. One trip: all of a row's chunks fit the block (row_norm_fits).
struct LaneRun {
  int64_t r, c, k0;
  int n, lane, sub;
};

template <typename Fn>
__device__ __forceinline__ LaneRun lane_run(const Fn& fn) {
  LaneRun l;
  l.r = blockIdx.x;
  l.lane = threadIdx.x & 31;
  l.sub = threadIdx.x & (kRowLanes - 1);
  l.c = threadIdx.x / kRowLanes;
  l.k0 = l.c * kReduceChunk + l.sub * kRowRun;
  const int64_t left = l.c < fn.chunks ? fn.dim - l.k0 : 0;
  l.n = left <= 0 ? 0 : (left < kRowRun ? static_cast<int>(left) : kRowRun);
  return l;
}

// One statistic over the runs the lanes hold, into parts[chunk] (k_row_reduce_coop's inner loop for one trip).
template <typename Fn>
__device__ __forceinline__ void lane_reduce(const Fn& fn, const LaneRun& l, const float (&in)[1][kRowRun], float* parts) {
  float acc[1] = {0.0f};
#pragma unroll
  for (int k = 0; k < kRowLanes; ++k) {
    if (k > 0) acc[0] = __shfl_sync(0xffffffffu, acc[0], (l.lane & ~(kRowLanes - 1)) + k - 1);
    if (l.sub == k)
      for (int i = 0; i < l.n; ++i) fn.step(l.r, l.k0 + i, in, i, acc);
  }
  if (l.sub == kRowLanes - 1 && l.c < fn.chunks) parts[l.c] = acc[0];
}

__device__ __forceinline__ void store_run8(uint16_t* p, int n, bool vec, const float* v) {
  if (vec && n == kRowRun) {
    Vec16<uint16_t>::store(p, v);
    return;
  }
  for (int i = 0; i < n; ++i) p[i] = bf16_store(v[i]);
}

// out = x * inv * (1 + weight), inv = 1 / sqrt(mean(x^2) + eps): row_inv_rms and k_rms_norm_from_inv in one launch.
template <typename W>
__global__ void k_rms_norm_rows(RowInvRms<uint16_t> fn, const W* weight, uint16_t* out, bool vec) {
  extern __shared__ float parts[];
  const LaneRun l = lane_run(fn);
  float in[1][kRowRun];
  fn.run(l.r, l.k0, l.n, vec, in);
  lane_reduce(fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) fn.finish(l.r, parts);
  __syncthreads();
  if (l.n == 0) return;
  const float scale = fn.inv[l.r];
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) o[i] = i < l.n ? rms_norm_element(in[0][i], scale, load_f32(weight[l.k0 + i])) : 0.0f;
  store_run8(out + l.r * fn.dim + l.k0, l.n, vec, o);
}

// out = (x - mean) * inv * weight + bias with the row's mean and inv = 1 / sqrt(mean((x - mean)^2) + eps):
// row_mean_inv_std's two reductions and k_layer_norm_from_stats in one launch.
// kApply false: the two statistics alone (the statistics' launch of two, target::kRowNormOneLaunch off).
template <typename W, bool kApply = true>
__global__ void k_layer_norm_rows(RowMean<uint16_t> mean_fn, RowCenteredInvStd<uint16_t> std_fn, const W* weight, const W* bias, uint16_t* out,
                                  bool vec) {
  extern __shared__ float parts[];
  const LaneRun l = lane_run(mean_fn);
  float in[1][kRowRun];
  mean_fn.run(l.r, l.k0, l.n, vec, in);
  lane_reduce(mean_fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) mean_fn.finish(l.r, parts);
  __syncthreads();
  lane_reduce(std_fn, l, in, parts);
  __syncthreads();
  if (threadIdx.x == 0) std_fn.finish(l.r, parts);
  if constexpr (!kApply) return;
  __syncthreads();
  if (l.n == 0) return;
  const float mean = mean_fn.mean[l.r], inv = std_fn.inv[l.r];
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i)
    o[i] = i < l.n ? layer_norm_element(in[0][i], mean, inv, load_f32(weight[l.k0 + i]), load_f32(bias[l.k0 + i])) : 0.0f;
  store_run8(out + l.r * mean_fn.dim + l.k0, l.n, vec, o);
}

// The same two statistics in the lane form (k_row_reduce_lane's arithmetic, one trip): a lane per chunk, which keeps
// its chunk's elements for the centered pass.
__global__ void k_row_mean_inv_std_lane(RowMean<uint16_t> mean_fn, RowCenteredInvStd<uint16_t> std_fn, bool vec) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x, c = threadIdx.x;
  float in[kRowLanes][1][kRowRun];
  int n[kRowLanes];
  lane_load(mean_fn, r, c, vec, in, n);
  float acc[1] = {0.0f};
  lane_steps(mean_fn, r, c, in, n, acc);
  if (c < mean_fn.chunks) parts[c] = acc[0];
  __syncthreads();
  if (threadIdx.x == 0) mean_fn.finish(r, parts);
  __syncthreads();
  acc[0] = 0.0f;
  lane_steps(std_fn, r, c, in, n, acc);
  if (c < std_fn.chunks) parts[c] = acc[0];
  __syncthreads();
  if (threadIdx.x == 0) std_fn.finish(r, parts);
}

// sum over d of g * x with g = dy * (1 + s): s = weight[d] (RMSNorm, len = 0) or the row's AdaRMS scale (len > 0).
template <typename S, typename X = uint16_t, typename GO = uint16_t>
struct RowRmsGx {
  static constexpr int kOut = 1, kIn = 3;  // grad_out, scale, x
  static constexpr bool kCoop = true;
  int64_t chunks, dim, len;
  const X* x;
  const S* scale;
  const GO* grad_out;
  float* sum_gx;
  __host__ __device__ bool aligned() const { return aligned16(x) && aligned16(scale) && aligned16(grad_out); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const {
    const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
    load_run8(grad_out + r * dim + k0, n, vec, in[0]);
    load_run8(sc + k0, n, vec, in[1]);
    load_run8(x + r * dim + k0, n, vec, in[2]);
  }
  __device__ void step(int64_t, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float g = in[0][i] * (1.0f + in[1][i]);
    acc[0] = std::fma(g, in[2][i], acc[0]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
    float acc = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = load_f32(grad_out[r * dim + d]) * (1.0f + load_f32(sc[d]));
      acc = std::fma(g, load_f32(x[r * dim + d]), acc);
    }
    out[0] = acc;
  }
  __device__ void finish(int64_t r, const float* parts) const { sum_gx[r] = ordered_sum(*this, parts, 0); }
};

// LayerNorm backward sums of g and g * x_hat, g = dy * w.
template <typename X = uint16_t, typename W = uint16_t, typename GO = uint16_t>
struct RowLnSums {
  static constexpr int kOut = 2, kIn = 3;  // grad_out, weight, x
  static constexpr bool kCoop = true;
  int64_t chunks, dim;
  const X* x;
  const float* mean;
  const float* inv;
  const W* weight;
  const GO* grad_out;
  float* sum_g;
  float* sum_gx;
  __host__ __device__ bool aligned() const { return aligned16(x) && aligned16(weight) && aligned16(grad_out); }
  __device__ void run(int64_t r, int64_t k0, int n, bool vec, float (&in)[kIn][kRowRun]) const {
    load_run8(grad_out + r * dim + k0, n, vec, in[0]);
    load_run8(weight + k0, n, vec, in[1]);
    load_run8(x + r * dim + k0, n, vec, in[2]);
  }
  __device__ void step(int64_t r, int64_t, const float (&in)[kIn][kRowRun], int i, float* acc) const {
    const float g = in[0][i] * in[1][i];
    const float x_hat = (in[2][i] - mean[r]) * inv[r];
    acc[0] += g;
    acc[1] = std::fma(g, x_hat, acc[1]);
  }
  __device__ void chunk(int64_t r, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(r, c, dim);
    float sg = 0.0f, sgx = 0.0f;
    for (int64_t d = s.begin; d < s.end; ++d) {
      const float g = load_f32(grad_out[r * dim + d]) * load_f32(weight[d]);
      const float x_hat = (load_f32(x[r * dim + d]) - mean[r]) * inv[r];
      sg += g;
      sgx = std::fma(g, x_hat, sgx);
    }
    out[0] = sg;
    out[1] = sgx;
  }
  __device__ void finish(int64_t r, const float* parts) const {
    sum_g[r] = ordered_sum(*this, parts, 0);
    sum_gx[r] = ordered_sum(*this, parts, 1);
  }
};

// Column reductions over `rows` rows, in two launches: k_col_partials computes every (column, chunk of rows) partial with
// 32 adjacent columns per warp (a row read is coalesced) and a 2-D grid over column groups and chunk groups, into a
// [kOut, chunks, cols] buffer (adjacent lanes write adjacent columns); k_col_combine then adds each column's partials
// in chunk order (the arithmetic of ordered_sum; adjacent threads read adjacent columns) and finishes, or
// k_col_combine_block does the same with a block per 32 columns (target::kColCombineBlock).
// Fn::chunk(d, c, out) as above; Fn::finish(d, totals).
constexpr int kColLanes = 32, kColGroups = 8, kColBatch = 32;

template <typename Fn>
__global__ void k_col_partials(Fn fn, int64_t cols, float* parts) {
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  const int64_t d = static_cast<int64_t>(blockIdx.x) * kColLanes + lane;
  const int64_t c = static_cast<int64_t>(blockIdx.y) * kColGroups + g;
  if (d >= cols || c >= fn.chunks) return;
  float out[Fn::kOut];
  fn.chunk(d, c, out);
  for (int o = 0; o < Fn::kOut; ++o) parts[(o * fn.chunks + c) * cols + d] = out[o];
}

template <typename Fn>
__global__ void k_col_combine(Fn fn, const float* parts, int64_t cols) {
  const int64_t d = FRT_INDEX();
  if (d >= cols) return;
  float totals[Fn::kOut];
  for (int o = 0; o < Fn::kOut; ++o) {
    float acc = 0.0f;
    const float* p = parts + o * fn.chunks * cols + d;
    for (int64_t c0 = 0; c0 < fn.chunks; c0 += kColBatch) {  // kColBatch independent loads in flight, then the adds in order
      float v[kColBatch];
#pragma unroll
      for (int i = 0; i < kColBatch; ++i) v[i] = c0 + i < fn.chunks ? p[(c0 + i) * cols] : 0.0f;
#pragma unroll
      for (int i = 0; i < kColBatch; ++i)
        if (c0 + i < fn.chunks) acc += v[i];
    }
    totals[o] = acc;
  }
  fn.finish(d, totals);
}

// k_col_combine's sums with the loads spread over a block: a block per kColLanes adjacent columns, whose kColGroups
// warps stage tiles of kColTile chunks of those columns' partials in shared memory (a warp's load is a coalesced row
// of the [kOut, chunks, cols] buffer), after which warp o's lane for column d adds output o's partials from the tile
// in chunk order, carrying its sum from tile to tile. The same additions in the same order as k_col_combine
// (FRT_TRAIN_COL_COMBINE=block).
constexpr int kColTile = 128;

template <typename Fn>
__global__ void k_col_combine_block(Fn fn, const float* parts, int64_t cols) {
  static_assert(Fn::kOut <= kColGroups, "a warp adds each output");
  __shared__ float tile[Fn::kOut][kColTile][kColLanes];
  __shared__ float totals[Fn::kOut][kColLanes];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t d = static_cast<int64_t>(blockIdx.x) * kColLanes + lane;
  float acc = 0.0f;
  for (int64_t c0 = 0; c0 < fn.chunks; c0 += kColTile) {
    const int64_t n = fn.chunks - c0 < kColTile ? fn.chunks - c0 : kColTile;
    for (int o = 0; o < Fn::kOut; ++o) {
      const float* p = parts + (o * fn.chunks + c0) * cols + d;
#pragma unroll
      for (int k = 0; k < kColTile / kColGroups; ++k) {
        const int i = k * kColGroups + warp;
        if (i < n) tile[o][i][lane] = d < cols ? p[i * cols] : 0.0f;
      }
    }
    __syncthreads();
    if (warp < Fn::kOut)
      for (int i = 0; i < n; ++i) acc += tile[warp][i][lane];
    __syncthreads();
  }
  if (warp < Fn::kOut) totals[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && d < cols) {
    float t[Fn::kOut];
    for (int o = 0; o < Fn::kOut; ++o) t[o] = totals[o][lane];
    fn.finish(d, t);
  }
}

template <typename T>
struct ColSumAccumulate {  // accum[d] += sum over rows of grad[r, d]
  static constexpr int kOut = 1;
  int64_t chunks, rows, cols;
  const T* grad;
  T* accum;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc += load_f32(grad[r * cols + d]);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    accum[d] = accumulate ? store_as<T>(load_f32(accum[d]) + totals[0]) : store_as<T>(totals[0]);
  }
};

// dw[d] += sum over rows of dy * x * inv (Gemma RMSNorm weight gradient, accumulated in the weight's dtype).
template <typename G, typename X = uint16_t, typename GO = uint16_t>
struct RmsDwAccumulate {
  static constexpr int kOut = 1;
  int64_t chunks, rows, dim;
  const X* x;
  const float* inv;
  const GO* grad_out;
  G* grad_weight;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float acc = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) acc = std::fma(load_f32(grad_out[r * dim + d]), load_f32(x[r * dim + d]) * inv[r], acc);
    out[0] = acc;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    grad_weight[d] = accumulate ? store_as<G>(load_f32(grad_weight[d]) + totals[0]) : store_as<G>(totals[0]);
  }
};

// LayerNorm weight and bias gradients: dw[d] += sum dy * x_hat, db[d] += sum dy.
template <typename X = uint16_t, typename GO = uint16_t, typename G = uint16_t>
struct LnWbAccumulate {
  static constexpr int kOut = 2;
  int64_t chunks, rows, dim;
  const X* x;
  const float* mean;
  const float* inv;
  const GO* grad_out;
  G* grad_weight;
  G* grad_bias;
  bool accumulate;
  __device__ void chunk(int64_t d, int64_t c, float* out) const {
    const ChunkSpan s = chunk_of(d, c, rows);
    float dw = 0.0f, db = 0.0f;
    for (int64_t r = s.begin; r < s.end; ++r) {
      const float dy = load_f32(grad_out[r * dim + d]);
      dw = std::fma(dy, (load_f32(x[r * dim + d]) - mean[r]) * inv[r], dw);
      db += dy;
    }
    out[0] = dw;
    out[1] = db;
  }
  __device__ void finish(int64_t d, const float* totals) const {
    grad_weight[d] = accumulate ? store_as<G>(load_f32(grad_weight[d]) + totals[0]) : store_as<G>(totals[0]);
    grad_bias[d] = accumulate ? store_as<G>(load_f32(grad_bias[d]) + totals[1]) : store_as<G>(totals[1]);
  }
};

// Elementwise outputs from precomputed per-row statistics (identical arithmetic to the row kernels above).
template <typename W, typename X = uint16_t>
__global__ void k_rms_norm_from_inv(const X* x, const float* inv, const W* weight, uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  out[i] = bf16_store(rms_norm_element(load_f32(x[i]), inv[i / dim], load_f32(weight[i % dim])));
}

// bf16 x and weight by 16-byte vectors (dim % 8 == 0).
__global__ void k_rms_norm_from_inv_vec(const uint16_t* x, const float* inv, const uint16_t* weight, uint16_t* out, int64_t dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const float scale = inv[i / dim];
  float v[8], w[8];
  Vec16<uint16_t>::load(x + i, v);
  Vec16<uint16_t>::load(weight + i % dim, w);
  for (int k = 0; k < 8; ++k) v[k] = rms_norm_element(v[k], scale, w[k]);
  Vec16<uint16_t>::store(out + i, v);
}

template <typename M>
__global__ void k_ada_rms_norm_from_inv(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, int64_t len,
                                        int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const M* mod = modulation + (r / len) * 3 * dim;
  out[i] = bf16_store(ada_rms_norm_element(bf16_load(x[i]), inv[r], load_f32(mod[d]), load_f32(mod[dim + d])));
}

template <typename X = uint16_t, typename W = uint16_t>
__global__ void k_layer_norm_from_stats(const X* x, const float* mean, const float* inv, const W* weight, const W* bias, uint16_t* out,
                                        int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  out[i] = bf16_store(layer_norm_element(load_f32(x[i]), mean[r], inv[r], load_f32(weight[d]), load_f32(bias[d])));
}

// The gate in the activation dtype (bf16); a bf16 modulation's gate is copied, an f32 one rounded.
template <typename M>
__global__ void k_ada_gate(const M* modulation, uint16_t* gate_out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) {
    const int64_t b = i / dim;
    gate_out[i] = bf16_store(load_f32(modulation[b * 3 * dim + 2 * dim + i % dim]));
  }
}

// dx = r * g - (r^3 / D) * x * sum(g * x), g = dy * (1 + s); s = weight[d] (len = 0) or the row's AdaRMS scale.
// sum_gx comes from the RowRmsGx reduction. grad_x may alias grad_out.
template <typename S, typename X = uint16_t, typename GO = uint16_t, typename GX = uint16_t>
__global__ void k_rms_bwd_dx(const X* x, const float* inv, const S* scale, const GO* grad_out, const float* sum_gx,
                             GX* grad_x, const uint16_t* residual, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
  const float rr = inv[r];
  float v = rms_backward_element(load_f32(x[i]), load_f32(grad_out[i]), load_f32(sc[d]), rr, rms_backward_coef(rr, sum_gx[r], dim));
  if (residual) v = plus_residual(v, bf16_load(residual[i]));
  grad_x[i] = store_as<GX>(v);
}

// d scale = sum_l dy * x_hat, d shift = sum_l dy, d gate = grad_gate
template <typename M>
__global__ void k_ada_bwd_mod(const uint16_t* x, const float* inv, const uint16_t* grad_out, const uint16_t* grad_gate,
                              M* grad_modulation, int64_t len, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  float d_scale = 0.0f, d_shift = 0.0f;
  for (int64_t l = 0; l < len; ++l) {
    const int64_t r = b * len + l;
    const float dy = bf16_load(grad_out[r * dim + d]);
    d_scale += dy * (bf16_load(x[r * dim + d]) * inv[r]);
    d_shift += dy;
  }
  grad_modulation[b * 3 * dim + d] = store_as<M>(d_scale);
  grad_modulation[b * 3 * dim + dim + d] = store_as<M>(d_shift);
  grad_modulation[b * 3 * dim + 2 * dim + d] = store_as<M>(bf16_load(grad_gate[b * dim + d]));
}

// dx = inv * (g - mean(g) - x_hat * mean(g * x_hat)), g = dy * w; sums from the RowLnSums reduction.
// grad_x may alias grad_out.
template <typename X = uint16_t, typename W = uint16_t, typename GO = uint16_t, typename GX = uint16_t>
__global__ void k_ln_bwd_dx(const X* x, const float* mean, const float* inv, const W* weight, const GO* grad_out,
                            const float* sum_g, const float* sum_gx, GX* grad_x, const uint16_t* residual, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const float mean_g = __fdiv_rn(sum_g[r], static_cast<float>(dim)), mean_gx = __fdiv_rn(sum_gx[r], static_cast<float>(dim));
  float v = layer_norm_backward_element(load_f32(x[i]), load_f32(grad_out[i]), load_f32(weight[d]), mean[r], inv[r], mean_g, mean_gx);
  if (residual) v = plus_residual(v, bf16_load(residual[i]));
  grad_x[i] = store_as<GX>(v);
}

// ---- the elementwise halves 8 elements a thread (target::kNormVectors) ----
// A block per row, thread t on the row's elements 8t .. 8t + 7 (no division of an element index): the scalar kernels'
// element functions on 16-byte loads and stores. Taken where vector8_rows holds.
template <typename... Ptrs>
bool vector8_rows(int64_t rows, int64_t dim, Ptrs... ptrs) {
  return norm_vectors_setting() && dim > 0 && dim % 8 == 0 && dim / 8 <= 1024 && rows > 0 && rows <= 0x7fffffff && (aligned_to(ptrs, 16) && ...);
}

template <typename Kernel, typename... Args>
void launch_rows8(const char* name, Kernel kernel, int64_t rows, int64_t dim, Args... args) {
  const unsigned threads = static_cast<unsigned>((dim / 8 + 31) / 32 * 32);
  const ::flashrt_train::profile::Scope scope("op:", name, rows * dim);
  kernel<<<static_cast<unsigned>(rows), threads, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}

template <typename X, typename W>
__global__ void k_rms_norm_from_inv8(const X* x, const float* inv, const W* weight, uint16_t* out, int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  float v[8], w[8];
  load8(x + r * dim + d, v);
  load8(weight + d, w);
  const float scale = inv[r];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = rms_norm_element(v[k], scale, w[k]);
  store8(out + r * dim + d, v);
}

// The gate of a sample's modulation in the activation dtype, k_ada_gate's values, written by the sample's first row's
// threads of an 8-wide apply (gate_out null: by k_ada_gate).
template <typename M>
__device__ __forceinline__ void ada_gate8(const M* mod, uint16_t* gate_out, int64_t r, int64_t len, int64_t dim, int64_t d) {
  if (!gate_out || r % len != 0) return;
  float g[8];
  load8(mod + 2 * dim + d, g);
  store8(gate_out + (r / len) * dim + d, g);
}

template <typename M>
__global__ void k_ada_rms_norm_from_inv8(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, uint16_t* gate_out, int64_t len,
                                         int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  const M* mod = modulation + (r / len) * 3 * dim;
  float v[8], scale[8], shift[8];
  load8(x + r * dim + d, v);
  load8(mod + d, scale);
  load8(mod + dim + d, shift);
  const float s = inv[r];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = ada_rms_norm_element(v[k], s, scale[k], shift[k]);
  store8(out + r * dim + d, v);
  ada_gate8(mod, gate_out, r, len, dim, d);
}

template <typename X, typename W>
__global__ void k_layer_norm_from_stats8(const X* x, const float* mean, const float* inv, const W* weight, const W* bias, uint16_t* out, int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  float v[8], w[8], b[8];
  load8(x + r * dim + d, v);
  load8(weight + d, w);
  load8(bias + d, b);
  const float m = mean[r], s = inv[r];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = layer_norm_element(v[k], m, s, w[k], b[k]);
  store8(out + r * dim + d, v);
}

template <typename S, typename X, typename GO, typename GX>
__global__ void k_rms_bwd_dx8(const X* x, const float* inv, const S* scale, const GO* grad_out, const float* sum_gx, GX* grad_x,
                              const uint16_t* residual, int64_t len, int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  const S* sc = len > 0 ? scale + (r / len) * 3 * dim : scale;
  float v[8], dy[8], s[8];
  load8(x + r * dim + d, v);
  load8(grad_out + r * dim + d, dy);
  load8(sc + d, s);
  const float rr = inv[r], coef = rms_backward_coef(rr, sum_gx[r], dim);
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = rms_backward_element(v[k], dy[k], s[k], rr, coef);
  if (residual) {
    float res[8];
    load8(residual + r * dim + d, res);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = plus_residual(v[k], res[k]);
  }
  store8(grad_x + r * dim + d, v);
}

template <typename X, typename W, typename GO, typename GX>
__global__ void k_ln_bwd_dx8(const X* x, const float* mean, const float* inv, const W* weight, const GO* grad_out, const float* sum_g,
                             const float* sum_gx, GX* grad_x, const uint16_t* residual, int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  float v[8], dy[8], w[8];
  load8(x + r * dim + d, v);
  load8(grad_out + r * dim + d, dy);
  load8(weight + d, w);
  const float m = mean[r], s = inv[r];
  const float mean_g = __fdiv_rn(sum_g[r], static_cast<float>(dim)), mean_gx = __fdiv_rn(sum_gx[r], static_cast<float>(dim));
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = layer_norm_backward_element(v[k], dy[k], w[k], m, s, mean_g, mean_gx);
  if (residual) {
    float res[8];
    load8(residual + r * dim + d, res);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = plus_residual(v[k], res[k]);
  }
  store8(grad_x + r * dim + d, v);
}

// Column reduction over `cols` columns: partials into scratch, combined in chunk order.
template <typename Fn>
void col_reduce(const char* name, int64_t cols, const Fn& fn) {
  if (cols <= 0 || fn.chunks <= 0) return;
  float* parts = scratch(kColParts, static_cast<int64_t>(Fn::kOut) * cols * fn.chunks);
  {
    const ::flashrt_train::profile::Scope scope("op:", name, cols * fn.chunks);
    const dim3 grid(static_cast<unsigned>((cols + kColLanes - 1) / kColLanes), static_cast<unsigned>((fn.chunks + kColGroups - 1) / kColGroups));
    k_col_partials<Fn><<<grid, kColLanes * kColGroups, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn, cols, parts);
    check_launch(name);
  }
  if (col_combine_block_setting()) {
    const ::flashrt_train::profile::Scope scope("op:", "col_combine_block", cols * fn.chunks);
    k_col_combine_block<Fn><<<static_cast<unsigned>((cols + kColLanes - 1) / kColLanes), kColLanes * kColGroups, 0,
                              static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(fn, parts, cols);
    check_launch(name);
    return;
  }
  FRT_LAUNCH((k_col_combine<Fn>), cols, fn, parts);
}

}  // namespace

void row_inv_rms(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim) {
  row_reduce("row_inv_rms", rows, RowInvRms<uint16_t>{reduce_chunks(dim), dim, x, inv, eps});
}

void row_inv_rms_f32(const float* x, float* inv, float eps, int64_t rows, int64_t dim) {
  row_reduce("row_inv_rms", rows, RowInvRms<float>{reduce_chunks(dim), dim, x, inv, eps});
}

namespace {

template <typename W, typename G, typename X, typename GO, typename GX>
void rms_norm_backward_impl(const X* x, const float* inv, const W* weight, const GO* grad_out, GX* grad_x, G* grad_weight,
                            int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual = nullptr) {
  col_reduce("rms_norm.dw", dim, RmsDwAccumulate<G, X, GO>{reduce_chunks(rows), rows, dim, x, inv, grad_out, grad_weight, accumulate});
  float* sum_gx = scratch(kRowA, rows);
  row_reduce("rms_norm.gx", rows, RowRmsGx<W, X, GO>{reduce_chunks(dim), dim, 0, x, weight, grad_out, sum_gx});
  if (vector8_rows(rows, dim, x, weight, grad_out, grad_x, residual)) {
    launch_rows8("rms_norm.dx8", k_rms_bwd_dx8<W, X, GO, GX>, rows, dim, x, inv, weight, grad_out, sum_gx, grad_x, residual, int64_t{0}, dim);
  } else {
    FRT_LAUNCH((k_rms_bwd_dx<W, X, GO, GX>), rows * dim, x, inv, weight, grad_out, sum_gx, grad_x, residual, int64_t{0}, dim);
  }
}

template <typename X, typename W, typename GO, typename GX, typename G>
void layer_norm_backward_impl(const X* x, const float* mean, const float* inv, const W* weight, const GO* grad_out, GX* grad_x, G* grad_weight,
                              G* grad_bias, int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual = nullptr) {
  col_reduce("layer_norm.dw_db", dim, LnWbAccumulate<X, GO, G>{reduce_chunks(rows), rows, dim, x, mean, inv, grad_out, grad_weight, grad_bias, accumulate});
  float* sum_g = scratch(kRowA, rows);
  float* sum_gx = scratch(kRowB, rows);
  row_reduce("layer_norm.sums", rows, RowLnSums<X, W, GO>{reduce_chunks(dim), dim, x, mean, inv, weight, grad_out, sum_g, sum_gx});
  if (vector8_rows(rows, dim, x, weight, grad_out, grad_x, residual)) {
    launch_rows8("layer_norm.dx8", k_ln_bwd_dx8<X, W, GO, GX>, rows, dim, x, mean, inv, weight, grad_out, sum_g, sum_gx, grad_x, residual, dim);
  } else {
    FRT_LAUNCH((k_ln_bwd_dx<X, W, GO, GX>), rows * dim, x, mean, inv, weight, grad_out, sum_g, sum_gx, grad_x, residual, dim);
  }
}

template <typename M>
void ada_rms_norm_backward_impl(const uint16_t* x, const float* inv, const M* modulation, const uint16_t* grad_out, const uint16_t* grad_gate,
                                uint16_t* grad_x, M* grad_modulation, int64_t batch, int64_t len, int64_t dim) {
  FRT_LAUNCH(k_ada_bwd_mod<M>, batch * dim, x, inv, grad_out, grad_gate, grad_modulation, len, dim);
  const int64_t rows = batch * len;
  float* sum_gx = scratch(kRowA, rows);
  row_reduce("ada_rms_norm.gx", rows, RowRmsGx<M>{reduce_chunks(dim), dim, len, x, modulation, grad_out, sum_gx});
  if (vector8_rows(rows, dim, x, modulation, grad_out, grad_x)) {
    launch_rows8("ada_rms_norm.dx8", k_rms_bwd_dx8<M, uint16_t, uint16_t, uint16_t>, rows, dim, x, inv, modulation, grad_out, sum_gx, grad_x,
                 static_cast<const uint16_t*>(nullptr), len, dim);
  } else {
    FRT_LAUNCH(k_rms_bwd_dx<M>, rows * dim, x, inv, modulation, grad_out, sum_gx, grad_x, static_cast<const uint16_t*>(nullptr), len, dim);
  }
}

}  // namespace

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, const uint16_t* grad_out,
                            uint16_t* grad_x, uint16_t* grad_weight, int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  rms_norm_backward_impl(x, inv, weight, grad_out, grad_x, grad_weight, rows, dim, accumulate, residual);
}

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& weight, const uint16_t* grad_out, uint16_t* grad_x,
                            const DTensor& grad_weight, int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  require_param_dtype(weight, "rms_norm weight");
  if (grad_weight.dtype != weight.dtype) throw std::runtime_error("rms_norm_backward: grad_weight dtype must match the weight");
  if (weight.dtype == DType::F32) {
    rms_norm_backward_impl(x, inv, weight.as<float>(), grad_out, grad_x, grad_weight.as<float>(), rows, dim, accumulate, residual);
  } else {
    rms_norm_backward_impl(x, inv, weight.as<uint16_t>(), grad_out, grad_x, grad_weight.as<uint16_t>(), rows, dim, accumulate, residual);
  }
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, uint16_t* grad_modulation, int64_t batch,
                                int64_t len, int64_t dim) {
  ada_rms_norm_backward_impl(x, inv, modulation, grad_out, grad_gate, grad_x, grad_modulation, batch, len, dim);
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, const uint16_t* grad_out,
                                const uint16_t* grad_gate, uint16_t* grad_x, const DTensor& grad_modulation, int64_t batch, int64_t len,
                                int64_t dim) {
  require_param_dtype(modulation, "ada_rms_norm modulation");
  if (grad_modulation.dtype != modulation.dtype) throw std::runtime_error("ada_rms_norm_backward: grad_modulation dtype must match");
  if (modulation.dtype == DType::F32) {
    ada_rms_norm_backward_impl(x, inv, modulation.as<float>(), grad_out, grad_gate, grad_x, grad_modulation.as<float>(), batch, len, dim);
  } else {
    ada_rms_norm_backward_impl(x, inv, modulation.as<uint16_t>(), grad_out, grad_gate, grad_x, grad_modulation.as<uint16_t>(), batch, len,
                               dim);
  }
}

void row_mean_inv_std(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  row_reduce("row_mean", rows, RowMean<uint16_t>{chunks, dim, x, mean});
  row_reduce("row_centered_inv_std", rows, RowCenteredInvStd<uint16_t>{chunks, dim, x, mean, inv, eps});
}

void row_mean_inv_std_f32(const float* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim) {
  const int64_t chunks = reduce_chunks(dim);
  row_reduce("row_mean", rows, RowMean<float>{chunks, dim, x, mean});
  row_reduce("row_centered_inv_std", rows, RowCenteredInvStd<float>{chunks, dim, x, mean, inv, eps});
}

void layer_norm_backward_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight,
                              const uint16_t* grad_out, uint16_t* grad_x, uint16_t* grad_weight, uint16_t* grad_bias,
                              int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  layer_norm_backward_impl(x, mean, inv, weight, grad_out, grad_x, grad_weight, grad_bias, rows, dim, accumulate, residual);
}

void layer_norm_backward_f32(const float* x, const float* mean, const float* inv, const float* weight, const float* grad_out, float* grad_x,
                             float* grad_weight, float* grad_bias, int64_t rows, int64_t dim, bool accumulate) {
  layer_norm_backward_impl(x, mean, inv, weight, grad_out, grad_x, grad_weight, grad_bias, rows, dim, accumulate);
}

void rms_norm_backward_f32(const float* x, const float* inv, const float* weight, const float* grad_out, float* grad_x, float* grad_weight,
                           int64_t rows, int64_t dim, bool accumulate) {
  rms_norm_backward_impl(x, inv, weight, grad_out, grad_x, grad_weight, rows, dim, accumulate);
}

namespace {

template <typename T>
void sum_rows_accumulate_impl(const T* grad, T* accum, int64_t rows, int64_t cols, bool accumulate) {
  col_reduce("sum_rows_accumulate", cols, ColSumAccumulate<T>{reduce_chunks(rows), rows, cols, grad, accum, accumulate});
}

}  // namespace

void sum_rows_accumulate_bf16(const uint16_t* grad, uint16_t* accum, int64_t rows, int64_t cols, bool accumulate) {
  sum_rows_accumulate_impl(grad, accum, rows, cols, accumulate);
}

void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols, bool accumulate) {
  require_param_dtype(grad, "sum_rows_accumulate grad");
  if (accum.dtype != grad.dtype) throw std::runtime_error("sum_rows_accumulate: accum dtype must match grad");
  if (grad.dtype == DType::F32) {
    sum_rows_accumulate_impl(grad.as<float>(), accum.as<float>(), rows, cols, accumulate);
  } else {
    sum_rows_accumulate_impl(grad.as<uint16_t>(), accum.as<uint16_t>(), rows, cols, accumulate);
  }
}

void rms_norm_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* inv = scratch(kStatsA, rows);
  row_inv_rms(x, inv, eps, rows, dim);
  rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
}

void rms_norm_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* inv = scratch(kStatsA, rows);
  row_inv_rms(x, inv, eps, rows, dim);
  rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
}

void ada_rms_norm_bf16(const uint16_t* x, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out, float eps,
                       int64_t batch, int64_t len, int64_t dim) {
  float* inv = scratch(kStatsA, batch * len);
  row_inv_rms(x, inv, eps, batch * len, dim);
  ada_rms_norm_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
}

void ada_rms_norm_bf16(const uint16_t* x, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, float eps, int64_t batch, int64_t len,
                       int64_t dim) {
  float* inv = scratch(kStatsA, batch * len);
  row_inv_rms(x, inv, eps, batch * len, dim);
  ada_rms_norm_from_inv_bf16(x, inv, modulation, out, gate_out, batch, len, dim);
}

void layer_norm_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float eps,
                     int64_t rows, int64_t dim) {
  float* mean = scratch(kStatsA, rows);
  float* inv = scratch(kStatsB, rows);
  row_mean_inv_std(x, mean, inv, eps, rows, dim);
  layer_norm_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, uint16_t* out, int64_t rows, int64_t dim) {
  if (vector8_rows(rows, dim, x, weight, out)) {
    launch_rows8("rms_norm_from_inv8", k_rms_norm_from_inv8<uint16_t, uint16_t>, rows, dim, x, inv, weight, out, dim);
    return;
  }
  if (dim % 8 == 0 && aligned_to(x, 16) && aligned_to(weight, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_rms_norm_from_inv_vec, rows * dim / 8, x, inv, weight, out, dim);
    return;
  }
  FRT_LAUNCH(k_rms_norm_from_inv<uint16_t>, rows * dim, x, inv, weight, out, dim);
}

void rms_norm_from_inv_f32_to_bf16(const float* x, const float* inv, const float* weight, uint16_t* out, int64_t rows, int64_t dim) {
  if (vector8_rows(rows, dim, x, weight, out)) {
    launch_rows8("rms_norm_from_inv8", k_rms_norm_from_inv8<float, float>, rows, dim, x, inv, weight, out, dim);
    return;
  }
  FRT_LAUNCH((k_rms_norm_from_inv<float, float>), rows * dim, x, inv, weight, out, dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& weight, uint16_t* out, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (weight.dtype == DType::F32) {
    if (vector8_rows(rows, dim, x, weight.data, out)) {
      launch_rows8("rms_norm_from_inv8", k_rms_norm_from_inv8<uint16_t, float>, rows, dim, x, inv, weight.as<const float>(), out, dim);
      return;
    }
    FRT_LAUNCH(k_rms_norm_from_inv<float>, rows * dim, x, inv, weight.as<float>(), out, dim);
  } else {
    rms_norm_from_inv_bf16(x, inv, weight.as<const uint16_t>(), out, rows, dim);  // the vector path when the shapes allow
  }
}

namespace {

template <typename M>
void ada_rms_norm_apply(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, uint16_t* gate_out, int64_t batch, int64_t len,
                        int64_t dim) {
  if (len > 0 && vector8_rows(batch * len, dim, x, modulation, out, gate_out)) {  // the gate in the same launch
    launch_rows8("ada_rms_norm_from_inv8", k_ada_rms_norm_from_inv8<M>, batch * len, dim, x, inv, modulation, out, gate_out, len, dim);
    return;
  }
  FRT_LAUNCH(k_ada_rms_norm_from_inv<M>, batch * len * dim, x, inv, modulation, out, len, dim);
  FRT_LAUNCH(k_ada_gate<M>, batch * dim, modulation, gate_out, dim);
}

}  // namespace

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* modulation, uint16_t* out, uint16_t* gate_out,
                                int64_t batch, int64_t len, int64_t dim) {
  ada_rms_norm_apply(x, inv, modulation, out, gate_out, batch, len, dim);
}

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch,
                                int64_t len, int64_t dim) {
  require_param_dtype(modulation, "ada_rms_norm modulation");
  if (modulation.dtype == DType::F32) {
    ada_rms_norm_apply(x, inv, modulation.as<const float>(), out, gate_out, batch, len, dim);
  } else {
    ada_rms_norm_apply(x, inv, modulation.as<const uint16_t>(), out, gate_out, batch, len, dim);
  }
}

void layer_norm_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                uint16_t* out, int64_t rows, int64_t dim) {
  if (vector8_rows(rows, dim, x, weight, bias, out)) {
    launch_rows8("layer_norm_from_stats8", k_layer_norm_from_stats8<uint16_t, uint16_t>, rows, dim, x, mean, inv, weight, bias, out, dim);
    return;
  }
  FRT_LAUNCH((k_layer_norm_from_stats<uint16_t, uint16_t>), rows * dim, x, mean, inv, weight, bias, out, dim);
}

bool row_norm_fits(int64_t dim) { return reduce_chunks(dim) * kRowLanes <= 1024; }

namespace {

// A block per row, a lane per run of kRowRun elements; shared memory: a partial per chunk.
template <typename Kernel, typename... Args>
void launch_row_norm(const char* name, Kernel kernel, int64_t rows, int64_t dim, Args... args) {
  const int64_t chunks = reduce_chunks(dim);
  const unsigned threads = static_cast<unsigned>((chunks * kRowLanes + 31) / 32 * 32);
  const size_t shared = static_cast<size_t>(chunks) * sizeof(float);
  const ::flashrt_train::profile::Scope scope("op:", name, rows * chunks);
  kernel<<<static_cast<unsigned>(rows), threads, shared, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}

}  // namespace

void rms_norm_rows_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim) {
  require_param_dtype(weight, "rms_norm weight");
  if (rows <= 0) return;
  if (!row_norm_fits(dim) || !row_norm_one_launch_setting()) {  // the two launches
    row_inv_rms(x, inv, eps, rows, dim);
    rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
    return;
  }
  const RowInvRms<uint16_t> fn{reduce_chunks(dim), dim, x, inv, eps};
  const bool vec = dim % kRowRun == 0 && aligned_to(x, 16) && aligned_to(out, 16);
  if (weight.dtype == DType::F32) {
    launch_row_norm("rms_norm_rows", k_rms_norm_rows<float>, rows, dim, fn, weight.as<const float>(), out, vec);
  } else {
    launch_row_norm("rms_norm_rows", k_rms_norm_rows<uint16_t>, rows, dim, fn, weight.as<const uint16_t>(), out, vec);
  }
}

void layer_norm_rows_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                          int64_t rows, int64_t dim) {
  if (rows <= 0) return;
  if (!row_norm_fits(dim)) {  // the three launches
    row_mean_inv_std(x, mean, inv, eps, rows, dim);
    layer_norm_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
    return;
  }
  const int64_t chunks = reduce_chunks(dim);
  const RowMean<uint16_t> mean_fn{chunks, dim, x, mean};
  const RowCenteredInvStd<uint16_t> std_fn{chunks, dim, x, mean, inv, eps};
  if (!row_norm_one_launch_setting()) {  // the statistics' launch, then the apply's
    const bool vec = dim % kRowRun == 0 && aligned_to(x, 16);
    if (row_reduce_lane_setting()) {
      const unsigned threads = static_cast<unsigned>((chunks + 31) / 32 * 32);
      const ::flashrt_train::profile::Scope scope("op:", "row_mean_inv_std_lane", rows * chunks);
      k_row_mean_inv_std_lane<<<static_cast<unsigned>(rows), threads, static_cast<size_t>(chunks) * sizeof(float),
                                static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(mean_fn, std_fn, vec);
      check_launch("row_mean_inv_std_lane");
    } else {
      launch_row_norm("row_mean_inv_std_rows", k_layer_norm_rows<uint16_t, false>, rows, dim, mean_fn, std_fn, static_cast<const uint16_t*>(nullptr),
                      static_cast<const uint16_t*>(nullptr), static_cast<uint16_t*>(nullptr), vec);
    }
    layer_norm_from_stats_bf16(x, mean, inv, weight, bias, out, rows, dim);
    return;
  }
  const bool vec = dim % kRowRun == 0 && aligned_to(x, 16) && aligned_to(out, 16);
  launch_row_norm("layer_norm_rows", k_layer_norm_rows<uint16_t>, rows, dim, mean_fn, std_fn, weight, bias, out, vec);
}

void layer_norm_from_stats_f32_to_bf16(const float* x, const float* mean, const float* inv, const float* weight, const float* bias, uint16_t* out,
                                       int64_t rows, int64_t dim) {
  if (vector8_rows(rows, dim, x, weight, bias, out)) {
    launch_rows8("layer_norm_from_stats8", k_layer_norm_from_stats8<float, float>, rows, dim, x, mean, inv, weight, bias, out, dim);
    return;
  }
  FRT_LAUNCH((k_layer_norm_from_stats<float, float>), rows * dim, x, mean, inv, weight, bias, out, dim);
}

void layer_norm_f32_to_bf16(const float* x, const float* weight, const float* bias, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  float* mean = scratch(kStatsA, rows);
  float* inv = scratch(kStatsB, rows);
  row_mean_inv_std_f32(x, mean, inv, eps, rows, dim);
  layer_norm_from_stats_f32_to_bf16(x, mean, inv, weight, bias, out, rows, dim);
}
// ---- row statistics in the order of a 256-lane tree ---------------------------------------------------------------
// The form a native inference pipeline's norms compute. One block of 256 lanes per row. The row is cut into runs of
// `run` elements; run i belongs to lane i mod 256, and a lane adds the terms of a run together before it adds them to
// its partial, its runs in ascending order. The lanes' partials are summed as a tree: within a warp lane i takes lane
// i + 16, then i + 8, i + 4, i + 2 and i + 1, and the eight warp sums are summed the same way. The mean of a sum is
// the device's approximate reciprocal of dim / 4 times a quarter of the sum, and the inverse deviation the device's
// approximate reciprocal square root, with eps fused into its argument. Every operation is flush-to-zero. A row's
// result depends on that row alone.
namespace {

constexpr int kTreeLanes = 256, kTreeWarps = kTreeLanes / 32;

__device__ __forceinline__ float tree_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int step = 16; step > 0; step >>= 1) v = add_ftz(v, __shfl_down_sync(0xffffffffu, v, step));
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  v = threadIdx.x < kTreeWarps ? shared[threadIdx.x] : 0.0f;
  if (warp == 0)
    for (int step = 16; step > 0; step >>= 1) v = add_ftz(v, __shfl_down_sync(0xffffffffu, v, step));
  if (threadIdx.x == 0) shared[kTreeWarps] = v;
  __syncthreads();
  return shared[kTreeWarps];
}

// The same sum computed by one warp for a row (target::kTreeRowWarp; LayerNorm's two sums, where it is faster than a
// block a row at the model's shapes; the RMS sums keep the block form): thread t holds the partials of the block form's
// lanes t + 32 w, w = 0 .. 7, and runs the eight warps' shuffle trees side by side (the same adds in the same order);
// then every thread evaluates the block form's second stage, warp 0's tree over [S_0 .. S_7, 0 x 24] in which lane j
// adds lane j + step's value, or its own past lane 31 (a shuffle's value out of range), as those instructions do.
__device__ __forceinline__ float tree_sum_warp(float (&p)[kTreeWarps]) {
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
#pragma unroll
    for (int w = 0; w < kTreeWarps; ++w) p[w] = add_ftz(p[w], __shfl_down_sync(0xffffffffu, p[w], step));
  float v[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) v[j] = j < kTreeWarps ? __shfl_sync(0xffffffffu, p[j < kTreeWarps ? j : 0], 0) : 0.0f;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
#pragma unroll
    for (int j = 0; j < 32; ++j) v[j] = add_ftz(v[j], j + step < 32 ? v[j + step] : v[j]);
  return v[0];
}

constexpr int kTreeRowsPerBlock = 8;  // the warp form: a row a warp
// Below this many rows a block a row fills the device better than a warp a row (the setting takes the warp form above).
constexpr int64_t kTreeWarpMinRows = 4096;

// Elements 2 i and 2 i + 1 of a row: one 4-byte load where the row is 4-byte aligned, else two (the same values).
__device__ __forceinline__ void load_pair(const uint16_t* row, int i, bool word, float& a, float& b) {
  if (word) {
    const uint32_t w = reinterpret_cast<const uint32_t*>(row)[i];
    a = bf16_load(static_cast<uint16_t>(w & 0xffffu));
    b = bf16_load(static_cast<uint16_t>(w >> 16));
  } else {
    a = bf16_load(row[2 * i]);
    b = bf16_load(row[2 * i + 1]);
  }
}

__device__ __forceinline__ int64_t tree_row() { return static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x; }

// inv = rsqrt(mean(x^2) + eps). A run's term: the first element's square, then fma(e, e, term) for the others.
__global__ void k_row_inv_rms_tree(const uint16_t* x, float* inv, float* sums, float eps, int64_t rows, int64_t dim, int run) {
  __shared__ float shared[kTreeWarps + 1];
  const int64_t r = tree_row();
  if (r >= rows) return;
  const uint16_t* row = x + r * dim;
  const int runs = static_cast<int>(dim / run);
  float partial = 0.0f;
  if (run == 2 && (reinterpret_cast<uintptr_t>(row) & 3u) == 0) {  // a run as one 4-byte load: the same two elements
    const uint32_t* pairs = reinterpret_cast<const uint32_t*>(row);
    for (int i = threadIdx.x; i < runs; i += kTreeLanes) {
      const uint32_t w = pairs[i];
      const float first = bf16_load(static_cast<uint16_t>(w & 0xffffu)), e = bf16_load(static_cast<uint16_t>(w >> 16));
      partial = add_ftz(partial, fma_ftz(e, e, mul_ftz(first, first)));
    }
  } else {
    for (int i = threadIdx.x; i < runs; i += kTreeLanes) {
      const float first = bf16_load(row[static_cast<int64_t>(i) * run]);
      float term = mul_ftz(first, first);
      for (int k = 1; k < run; ++k) {
        const float e = bf16_load(row[static_cast<int64_t>(i) * run + k]);
        term = fma_ftz(e, e, term);
      }
      partial = add_ftz(partial, term);
    }
  }
  const float sum = tree_sum(partial, shared);
  if (threadIdx.x == 0) {
    const float rcp = rcp_approx_ftz(mul_ftz(static_cast<float>(dim), 0.25f));
    inv[r] = rsqrt_approx_ftz(fma_ftz(rcp, mul_ftz(sum, 0.25f), eps));
    if (sums) sums[r] = sum;
  }
}

// mean and inv = rsqrt(mean((x - mean)^2) + eps) over pairs of elements: a pair's sum, and for the centered squares
// fma(d0, d0, d1 * d1) with d = x - mean.
__global__ void k_row_mean_inv_std_tree(const uint16_t* x, float* mean, float* inv, float* sums, float eps, int64_t rows, int64_t dim) {
  __shared__ float shared[kTreeWarps + 1];
  const int64_t r = tree_row();
  if (r >= rows) return;
  const uint16_t* row = x + r * dim;
  const int pairs = static_cast<int>(dim / 2);
  float partial = 0.0f;
  const bool word = (reinterpret_cast<uintptr_t>(row) & 3u) == 0;
  for (int i = threadIdx.x; i < pairs; i += kTreeLanes) {
    float a, b;
    load_pair(row, i, word, a, b);
    partial = add_ftz(partial, add_ftz(a, b));
  }
  const float sum = tree_sum(partial, shared);
  const float rcp = rcp_approx_ftz(mul_ftz(static_cast<float>(dim), 0.25f));
  const float m = mul_ftz(rcp, mul_ftz(sum, 0.25f));
  float centered = 0.0f;
  for (int i = threadIdx.x; i < pairs; i += kTreeLanes) {
    float a, b;
    load_pair(row, i, word, a, b);
    const float d0 = sub_ftz(a, m), d1 = sub_ftz(b, m);
    centered = add_ftz(centered, fma_ftz(d0, d0, mul_ftz(d1, d1)));
  }
  const float centered_sum = tree_sum(centered, shared);
  if (threadIdx.x == 0) {
    mean[r] = m;
    inv[r] = rsqrt_approx_ftz(fma_ftz(rcp, mul_ftz(centered_sum, 0.25f), eps));
    if (sums) {
      sums[2 * r] = sum;
      sums[2 * r + 1] = centered_sum;
    }
  }
}

// The applies of this form, an element each (shared by the scalar and the 8-wide kernels; every operation an instruction):
// LayerNorm fma(inv * (x - mean), weight, bias), the adaptive norm fma(x * inv, 1 + scale, shift).
__device__ __forceinline__ float layer_norm_fma_element(float x, float mean, float inv, float w, float b) {
  return fma_ftz(mul_ftz(inv, sub_ftz(x, mean)), w, b);
}
__device__ __forceinline__ float ada_rms_norm_fma_element(float x, float inv, float scale, float shift) {
  return fma_ftz(mul_ftz(x, inv), add_ftz(1.0f, scale), shift);
}

// out = fma(inv * (x - mean), weight, bias), one rounding to bf16.
__global__ void k_layer_norm_fma_from_stats(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                            uint16_t* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  out[i] = bf16_store(layer_norm_fma_element(bf16_load(x[i]), mean[r], inv[r], bf16_load(weight[d]), bf16_load(bias[d])));
}

// out = fma(x * inv, 1 + scale, shift), one rounding to bf16; the modulation's rows are [scale | shift | gate].
template <typename M>
__global__ void k_ada_rms_norm_fma_from_inv(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, int64_t len, int64_t dim,
                                            int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / dim, d = i % dim;
  const M* mod = modulation + (r / len) * 3 * dim;
  out[i] = bf16_store(ada_rms_norm_fma_element(bf16_load(x[i]), inv[r], load_f32(mod[d]), load_f32(mod[dim + d])));
}

// The same by rows of 8-wide threads (vector8_rows), the adaptive one with the gate in the same launch.
__global__ void k_layer_norm_fma_from_stats8(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                             uint16_t* out, int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  float v[8], w[8], b[8];
  load8(x + r * dim + d, v);
  load8(weight + d, w);
  load8(bias + d, b);
  const float m = mean[r], s = inv[r];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = layer_norm_fma_element(v[k], m, s, w[k], b[k]);
  store8(out + r * dim + d, v);
}

template <typename M>
__global__ void k_ada_rms_norm_fma_from_inv8(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, uint16_t* gate_out, int64_t len,
                                             int64_t dim) {
  const int64_t r = blockIdx.x, d = 8 * static_cast<int64_t>(threadIdx.x);
  if (d >= dim) return;
  const M* mod = modulation + (r / len) * 3 * dim;
  float v[8], scale[8], shift[8];
  load8(x + r * dim + d, v);
  load8(mod + d, scale);
  load8(mod + dim + d, shift);
  const float s = inv[r];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = ada_rms_norm_fma_element(v[k], s, scale[k], shift[k]);
  store8(out + r * dim + d, v);
  ada_gate8(mod, gate_out, r, len, dim, d);
}

template <typename M>
void ada_rms_norm_fma_apply(const uint16_t* x, const float* inv, const M* modulation, uint16_t* out, uint16_t* gate_out, int64_t batch, int64_t len,
                            int64_t dim) {
  if (len > 0 && vector8_rows(batch * len, dim, x, modulation, out, gate_out)) {
    launch_rows8("ada_rms_norm_fma_from_inv8", k_ada_rms_norm_fma_from_inv8<M>, batch * len, dim, x, inv, modulation, out, gate_out, len, dim);
    return;
  }
  FRT_LAUNCH(k_ada_rms_norm_fma_from_inv<M>, batch * len * dim, x, inv, modulation, out, len, dim);
  FRT_LAUNCH(k_ada_gate<M>, batch * dim, modulation, gate_out, dim);
}

// The warp form of k_row_mean_inv_std_tree.
__global__ void k_row_mean_inv_std_tree_warp(const uint16_t* x, float* mean, float* inv, float* sums, float eps, int64_t rows, int64_t dim) {
  const int t = threadIdx.x & 31;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * kTreeRowsPerBlock + (threadIdx.x >> 5);
  if (r >= rows) return;
  const uint16_t* row = x + r * dim;
  const int pairs = static_cast<int>(dim / 2);
  float p[kTreeWarps];
#pragma unroll
  for (int w = 0; w < kTreeWarps; ++w) p[w] = 0.0f;
  for (int i0 = t; i0 < pairs; i0 += kTreeLanes)
#pragma unroll
    for (int w = 0; w < kTreeWarps; ++w) {
      const int i = i0 + 32 * w;
      if (i < pairs) p[w] = add_ftz(p[w], add_ftz(bf16_load(row[2 * i]), bf16_load(row[2 * i + 1])));
    }
  const float sum = tree_sum_warp(p);
  const float rcp = rcp_approx_ftz(mul_ftz(static_cast<float>(dim), 0.25f));
  const float m = mul_ftz(rcp, mul_ftz(sum, 0.25f));
#pragma unroll
  for (int w = 0; w < kTreeWarps; ++w) p[w] = 0.0f;
  for (int i0 = t; i0 < pairs; i0 += kTreeLanes)
#pragma unroll
    for (int w = 0; w < kTreeWarps; ++w) {
      const int i = i0 + 32 * w;
      if (i < pairs) {
        const float d0 = sub_ftz(bf16_load(row[2 * i]), m), d1 = sub_ftz(bf16_load(row[2 * i + 1]), m);
        p[w] = add_ftz(p[w], fma_ftz(d0, d0, mul_ftz(d1, d1)));
      }
    }
  const float centered_sum = tree_sum_warp(p);
  if (t == 0) {
    mean[r] = m;
    inv[r] = rsqrt_approx_ftz(fma_ftz(rcp, mul_ftz(centered_sum, 0.25f), eps));
    if (sums) {
      sums[2 * r] = sum;
      sums[2 * r + 1] = centered_sum;
    }
  }
}

// A warp-form launch: kTreeRowsPerBlock rows a block.
template <typename Kernel, typename... Args>
void launch_tree_warp(const char* name, Kernel kernel, int64_t rows, int64_t dim, int run, Args... args) {
  if (rows <= 0) return;
  if (dim <= 0 || run <= 0 || dim % run != 0) throw std::runtime_error(std::string(name) + ": the row must be whole runs");
  const int64_t blocks = (rows + kTreeRowsPerBlock - 1) / kTreeRowsPerBlock;
  if (blocks > 0x7fffffffLL) throw std::runtime_error(std::string(name) + ": too many rows");
  const ::flashrt_train::profile::Scope scope("op:", name, rows * dim);
  kernel<<<static_cast<unsigned>(blocks), kTreeRowsPerBlock * 32, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}

// The policy schedule's fused boundary in the tree form: one block of 256 lanes a token row. The gated residual
// x + bf16(y * gate) into `res` as k_policy_ada_norm forms it (y null: the row is x as it is), 1 / rms of that row as
// k_row_inv_rms_tree computes it (runs of `run`, a lane's runs ascending, the lanes' tree), and the row's adaptive norm
// into `out` as k_ada_rms_norm_fma_from_inv forms it. The same bits as those three launches.
template <typename M, typename G, bool kOneRounding>
__global__ void k_policy_ada_norm_tree(const uint16_t* x, const uint16_t* y, const G* gate_mod, uint16_t* res, const M* mod, uint16_t* out, float eps,
                                       int64_t rows, int64_t len, int64_t dim, int run) {
  __shared__ float shared[kTreeWarps + 1];
  const int64_t r = tree_row();
  if (r >= rows) return;
  const int64_t b = r / len;
  const uint16_t* row = (y ? res : x) + r * dim;  // the row the statistic and the norm read
  const int runs = static_cast<int>(dim / run);
  if (y) {  // the residual first: a lane forms the elements of its own runs (it reads them back below)
    const G* g = gate_mod + b * 3 * dim + 2 * dim;
    for (int i = threadIdx.x; i < runs; i += kTreeLanes)
      for (int k = 0; k < run; ++k) {
        const int64_t e = static_cast<int64_t>(i) * run + k;
        const float xv = bf16_load(x[r * dim + e]), yv = bf16_load(y[r * dim + e]), gv = bf16_load(bf16_store(load_f32(g[e])));
        float v;
        if constexpr (kOneRounding) {
          v = bf16_load(bf16_store(std::fma(yv, gv, xv)));
        } else {
          v = bf16_load(bf16_store(xv + bf16_load(bf16_store(yv * gv))));
        }
        res[r * dim + e] = bf16_store(v);
      }
  }
  float partial = 0.0f;
  for (int i = threadIdx.x; i < runs; i += kTreeLanes) {
    const float first = bf16_load(row[static_cast<int64_t>(i) * run]);
    float term = mul_ftz(first, first);
    for (int k = 1; k < run; ++k) {
      const float e = bf16_load(row[static_cast<int64_t>(i) * run + k]);
      term = fma_ftz(e, e, term);
    }
    partial = add_ftz(partial, term);
  }
  const float sum = tree_sum(partial, shared);
  const float rcp = rcp_approx_ftz(mul_ftz(static_cast<float>(dim), 0.25f));
  const float inv = rsqrt_approx_ftz(fma_ftz(rcp, mul_ftz(sum, 0.25f), eps));
  const M* m = mod + b * 3 * dim;
  for (int i = threadIdx.x; i < runs; i += kTreeLanes)
    for (int k = 0; k < run; ++k) {
      const int64_t d = static_cast<int64_t>(i) * run + k;
      out[r * dim + d] = bf16_store(fma_ftz(mul_ftz(bf16_load(row[d]), inv), add_ftz(1.0f, load_f32(m[d])), load_f32(m[dim + d])));
    }
}

template <typename Kernel, typename... Args>
void launch_tree(const char* name, Kernel kernel, int64_t rows, int64_t dim, int run, Args... args) {
  if (rows <= 0) return;
  if (dim <= 0 || run <= 0 || dim % run != 0) throw std::runtime_error(std::string(name) + ": the row must be whole runs");
  const int64_t grid_y = (rows + kMaxGrid - 1) / kMaxGrid;
  const ::flashrt_train::profile::Scope scope("op:", name, rows * dim);
  kernel<<<dim3(static_cast<unsigned>(std::min<int64_t>(rows, kMaxGrid)), static_cast<unsigned>(grid_y)), kTreeLanes, 0,
           static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}

}  // namespace

void row_inv_rms_tree(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim, int run, float* sums) {
  launch_tree("row_inv_rms_tree", k_row_inv_rms_tree, rows, dim, run, x, inv, sums, eps, rows, dim, run);
}

void row_mean_inv_std_tree(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim, float* sums) {
  if (tree_row_warp_setting() && rows >= kTreeWarpMinRows) {
    launch_tree_warp("row_mean_inv_std_tree_warp", k_row_mean_inv_std_tree_warp, rows, dim, 2, x, mean, inv, sums, eps, rows, dim);
    return;
  }
  launch_tree("row_mean_inv_std_tree", k_row_mean_inv_std_tree, rows, dim, 2, x, mean, inv, sums, eps, rows, dim);
}

void layer_norm_fma_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                    uint16_t* out, int64_t rows, int64_t dim) {
  if (vector8_rows(rows, dim, x, weight, bias, out)) {
    launch_rows8("layer_norm_fma_from_stats8", k_layer_norm_fma_from_stats8, rows, dim, x, mean, inv, weight, bias, out, dim);
    return;
  }
  FRT_LAUNCH(k_layer_norm_fma_from_stats, rows * dim, x, mean, inv, weight, bias, out, dim);
}

void policy_ada_norm_tree_bf16(const uint16_t* x, const uint16_t* y, const DTensor* gate_modulation, uint16_t* res, const DTensor& modulation,
                               uint16_t* out, float eps, int64_t batch, int64_t len, int64_t dim, bool residual_one_rounding, int run) {
  require_param_dtype(modulation, "policy_ada_norm_tree modulation");
  const int64_t rows = batch * len;
  if (y && (!gate_modulation || !res)) throw std::runtime_error("policy_ada_norm_tree_bf16: a residual needs its gate and its output");
  if (y) require_param_dtype(*gate_modulation, "policy_ada_norm_tree gate modulation");
  const bool mod_f32 = modulation.dtype == DType::F32, gate_f32 = y && gate_modulation->dtype == DType::F32;
  if (y && mod_f32 != gate_f32) throw std::runtime_error("policy_ada_norm_tree_bf16: the two modulations must share a dtype");
  const auto launch = [&](auto mod_ptr, auto gate_ptr) {
    if (residual_one_rounding) {
      launch_tree("policy_ada_norm_tree", k_policy_ada_norm_tree<std::remove_cv_t<std::remove_pointer_t<decltype(mod_ptr)>>,
                                                                 std::remove_cv_t<std::remove_pointer_t<decltype(gate_ptr)>>, true>,
                  rows, dim, run, x, y, gate_ptr, res, mod_ptr, out, eps, rows, len, dim, run);
    } else {
      launch_tree("policy_ada_norm_tree", k_policy_ada_norm_tree<std::remove_cv_t<std::remove_pointer_t<decltype(mod_ptr)>>,
                                                                 std::remove_cv_t<std::remove_pointer_t<decltype(gate_ptr)>>, false>,
                  rows, dim, run, x, y, gate_ptr, res, mod_ptr, out, eps, rows, len, dim, run);
    }
  };
  if (mod_f32) {
    launch(modulation.as<float>(), y ? gate_modulation->as<float>() : static_cast<const float*>(nullptr));
  } else {
    launch(modulation.as<uint16_t>(), y ? gate_modulation->as<uint16_t>() : static_cast<const uint16_t*>(nullptr));
  }
}

void ada_rms_norm_fma_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch,
                                    int64_t len, int64_t dim) {
  require_param_dtype(modulation, "ada_rms_norm modulation");
  if (modulation.dtype == DType::F32) {
    ada_rms_norm_fma_apply(x, inv, modulation.as<const float>(), out, gate_out, batch, len, dim);
  } else {
    ada_rms_norm_fma_apply(x, inv, modulation.as<const uint16_t>(), out, gate_out, batch, len, dim);
  }
}

}  // namespace flashrt_train::kernels
