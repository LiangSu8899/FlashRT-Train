// The kernels of stated arithmetic (kernels/shared_arith) behind the engine's launch conventions.
#include "kernels/kernels.h"

#include "core/cuda_buffer.h"
#include "core/profile.h"
#include "kernels/shared_arith/linear.cuh"
#include "targets/target.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flashrt_train::kernels {

namespace {

cudaStream_t stream() { return static_cast<cudaStream_t>(::flashrt_train::compute_stream()); }

void check(cudaError_t err, const char* name) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorName(err));
}

// The ordered linears' own schedules (the list kernel for 32 lanes over 1024 columns, the tiled chain for short rows)
// in place of shared_arith's launches: the same instructions per output element (FRT_TRAIN_ORDERED_SCHEDULE=own|shared).
bool ordered_schedules_setting() {
  static const bool on = [] {
    const char* env = std::getenv("FRT_TRAIN_ORDERED_SCHEDULE");
    if (!env) return target::kOrderedSchedules;
    if (std::string(env) == "own") return true;
    if (std::string(env) == "shared") return false;
    throw std::runtime_error("FRT_TRAIN_ORDERED_SCHEDULE must be own or shared");
  }();
  return on;
}

// ---- several 32-lane ordered linears over one input in one launch ----
// out_l[r, o] = the 32-lane sum of shared_arith::linear_ordered for linear l: lane c's chain p = fma(x[r, k], w_l[o, k], p)
// from +0 over k = c, c + 32, ... in ascending order (fma_rn), the lanes added by the xor butterfly of steps 1, 2, 4, 8,
// 16 (add_rn: lane c's partner's sum added to its own, as k_linear_lanes does), then the bias (add_rn). The
// instructions are that kernel's, so the bits are its bits; only the schedule differs: a block stages kListRows rows of
// x in shared memory, each of its warps keeps one output feature's weight row in registers (its lane's 32 columns,
// in_features = 1024) and runs the chains of the block's rows four at a time (independent chains interleaved, each in
// its own order); the weights are read once per kListRows rows instead of once per four.
constexpr int kListMax = 40, kListRows = 8, kListWarps = 8, kListColumns = 32;

template <typename XT>
struct OrderedList {
  const XT* x;
  const float* w[kListMax];
  const float* bias[kListMax];
  float* out[kListMax];
};

template <typename XT>
__global__ void __launch_bounds__(kListWarps * 32) k_linear_ordered_list(OrderedList<XT> list, int rows, int out_features, int features_per_warp) {
  constexpr int kIn = shared_arith::kLanes * kListColumns;
  __shared__ float xs[kListRows][kIn];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, l = blockIdx.z;
  const int r0 = blockIdx.y * kListRows, n = rows - r0 < kListRows ? rows - r0 : kListRows;
  for (int i = threadIdx.x; i < n * kIn; i += blockDim.x) xs[i / kIn][i % kIn] = shared_arith::operand(list.x[static_cast<size_t>(r0) * kIn + i]);
  __syncthreads();
  const float* const bias = list.bias[l];
  float* const out = list.out[l];
  for (int f = 0; f < features_per_warp; ++f) {
    const int o = (blockIdx.x * kListWarps + warp) * features_per_warp + f;
    if (o >= out_features) return;
    const float* wr = list.w[l] + static_cast<size_t>(o) * kIn + lane;
    float w[kListColumns];
#pragma unroll
    for (int c = 0; c < kListColumns; ++c) w[c] = wr[c * shared_arith::kLanes];
    const float b = bias ? bias[o] : 0.0f;
    for (int j0 = 0; j0 < n; j0 += 4) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int c = 0; c < kListColumns; ++c)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = shared_arith::fma_rn(xs[j0 + j < n ? j0 + j : 0][lane + c * shared_arith::kLanes], w[c], acc[j]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float sum = acc[j];
#pragma unroll
        for (int step = 1; step < shared_arith::kLanes; step <<= 1) sum = shared_arith::add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
        if (bias) sum = shared_arith::add_rn(sum, b);
        if (lane == 0 && j0 + j < n) out[static_cast<size_t>(r0 + j0 + j) * out_features + o] = sum;
      }
    }
  }
}

bool list_shape(int64_t in_features, int count) { return in_features == shared_arith::kLanes * kListColumns && count >= 1 && count <= kListMax; }

template <typename XT>
void launch_ordered_list(const XT* x, const float* const* w, const float* const* bias, float* const* out, int count, int64_t rows, int64_t out_features) {
  OrderedList<XT> list{};
  list.x = x;
  for (int i = 0; i < count; ++i) {
    list.w[i] = w[i];
    list.bias[i] = bias ? bias[i] : nullptr;
    list.out[i] = out[i];
  }
  // a warp's features: enough warps to fill the device at few rows, fewer weight-row loads per warp otherwise
  const int per_warp = rows <= kListRows ? 1 : 4;
  const dim3 grid(static_cast<unsigned>((out_features + kListWarps * per_warp - 1) / (kListWarps * per_warp)),
                  static_cast<unsigned>((rows + kListRows - 1) / kListRows), static_cast<unsigned>(count));
  k_linear_ordered_list<XT><<<grid, kListWarps * 32, 0, stream()>>>(list, static_cast<int>(rows), static_cast<int>(out_features), per_warp);
  check(cudaGetLastError(), "linear_ordered_list_f32");
}

// ---- the one-chain sum over a short inner dimension ----
// out[r, o] = the chain p = fma(x[r, k], w[o, k], p) from +0 over k = 0 .. in - 1 in ascending order (fma_rn), then
// the bias (add_rn): shared_arith::linear_ordered's one-lane sum, its instructions. The schedule: a block takes
// kChainRows rows and kChainOut output features, both tiles in shared memory, and a thread runs the chains of one
// feature for several rows (the weight row read from shared memory instead of a 128-byte stride a thread).
constexpr int kChainMaxIn = 64, kChainRows = 32, kChainOut = 32;

template <typename XT>
__global__ void __launch_bounds__(256) k_linear_chain_tiled(const XT* x, const float* w, const float* bias, float* out, int rows, int in_features,
                                                            int out_features) {
  __shared__ float xs[kChainRows][kChainMaxIn + 1];
  __shared__ float ws[kChainOut][kChainMaxIn + 1];
  const int r0 = blockIdx.y * kChainRows, o0 = blockIdx.x * kChainOut;
  for (int i = threadIdx.x; i < kChainRows * in_features; i += blockDim.x) {
    const int j = i / in_features, k = i % in_features;
    xs[j][k] = r0 + j < rows ? shared_arith::operand(x[static_cast<size_t>(r0 + j) * in_features + k]) : 0.0f;
  }
  for (int i = threadIdx.x; i < kChainOut * in_features; i += blockDim.x) {
    const int j = i / in_features, k = i % in_features;
    ws[j][k] = o0 + j < out_features ? w[static_cast<size_t>(o0 + j) * in_features + k] : 0.0f;
  }
  __syncthreads();
  const int o = threadIdx.x % kChainOut, j0 = threadIdx.x / kChainOut;  // 8 row groups: rows j0, j0 + 8, ...
  if (o0 + o >= out_features) return;
  const float b = bias ? bias[o0 + o] : 0.0f;
  for (int j = j0; j < kChainRows; j += 256 / kChainOut) {
    if (r0 + j >= rows) break;
    float acc = 0.0f;
    for (int k = 0; k < in_features; ++k) acc = shared_arith::fma_rn(xs[j][k], ws[o][k], acc);
    out[static_cast<size_t>(r0 + j) * out_features + o0 + o] = bias ? shared_arith::add_rn(acc, b) : acc;
  }
}

}  // namespace

bool linear_ordered_list_fits(int64_t in_features, int count) {
  return ordered_schedules_setting() && list_shape(in_features, count);
}

void linear_ordered_list_f32(const DTensor& x, const float* const* weight, const float* const* bias, float* const* out, int count, int64_t rows,
                             int64_t in_features, int64_t out_features) {
  if (!list_shape(in_features, count)) throw std::runtime_error("linear_ordered_list_f32: in_features 1024 and 1 to 40 linears");
  if (x.numel() != rows * in_features) throw std::runtime_error("linear_ordered_list_f32: x must be [rows, in_features]");
  if (rows <= 0 || out_features <= 0) return;
  if (rows > 65535LL * kListRows) throw std::runtime_error("linear_ordered_list_f32: too many rows");
  const ::flashrt_train::profile::Scope scope("op:", "linear_ordered_list_f32", rows * out_features * count);
  if (x.dtype == DType::F32) {
    launch_ordered_list(x.as<float>(), weight, bias, out, count, rows, out_features);
  } else if (x.dtype == DType::BF16) {
    launch_ordered_list(x.as<uint16_t>(), weight, bias, out, count, rows, out_features);
  } else {
    throw std::runtime_error("linear_ordered_list_f32: x must be f32 or bf16");
  }
}

void linear_ordered_f32(const DTensor& x, const float* weight, const float* bias, float* out, int64_t rows, int64_t in_features, int64_t out_features,
                        int lanes) {
  if (x.numel() != rows * in_features) throw std::runtime_error("linear_ordered_f32: x must be [rows, in_features]");
  const ::flashrt_train::profile::Scope scope("op:", "linear_ordered_f32", rows * out_features);
  // the same sums by the schedules above where they take the shapes (a speed setting: target::kOrderedSchedules)
  if (ordered_schedules_setting() && rows > 0 && out_features > 0 && rows <= 65535LL * kListRows) {
    if (lanes == shared_arith::kLanes && list_shape(in_features, 1)) {
      const float* w[1] = {weight};
      const float* b[1] = {bias};
      float* o[1] = {out};
      if (x.dtype == DType::F32) launch_ordered_list(x.as<float>(), w, b, o, 1, rows, out_features);
      if (x.dtype == DType::BF16) launch_ordered_list(x.as<uint16_t>(), w, b, o, 1, rows, out_features);
      if (x.dtype == DType::F32 || x.dtype == DType::BF16) return;
    }
    if (lanes == 1 && in_features <= kChainMaxIn && (x.dtype == DType::F32 || x.dtype == DType::BF16)) {
      const dim3 grid(static_cast<unsigned>((out_features + kChainOut - 1) / kChainOut), static_cast<unsigned>((rows + kChainRows - 1) / kChainRows));
      if (x.dtype == DType::F32) {
        k_linear_chain_tiled<float><<<grid, 256, 0, stream()>>>(x.as<float>(), weight, bias, out, static_cast<int>(rows), static_cast<int>(in_features),
                                                                static_cast<int>(out_features));
      } else {
        k_linear_chain_tiled<uint16_t><<<grid, 256, 0, stream()>>>(x.as<uint16_t>(), weight, bias, out, static_cast<int>(rows),
                                                                   static_cast<int>(in_features), static_cast<int>(out_features));
      }
      check(cudaGetLastError(), "linear_ordered_f32");
      return;
    }
  }
  if (x.dtype == DType::F32) {
    check(shared_arith::linear_ordered(x.as<float>(), weight, bias, out, rows, static_cast<int>(in_features), static_cast<int>(out_features), lanes,
                                       stream()),
          "linear_ordered_f32");
  } else if (x.dtype == DType::BF16) {
    check(shared_arith::linear_ordered(x.as<uint16_t>(), weight, bias, out, rows, static_cast<int>(in_features), static_cast<int>(out_features),
                                       lanes, stream()),
          "linear_ordered_f32");
  } else {
    throw std::runtime_error("linear_ordered_f32: x must be f32 or bf16");
  }
}

}  // namespace flashrt_train::kernels
