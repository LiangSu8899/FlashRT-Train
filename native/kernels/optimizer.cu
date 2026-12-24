// The optimizer: sums of squares for the clip, AdamW in the host's rounding sequences, fp32 masters and bf16 shadows.
#include <cstdlib>

#include "kernels/common.cuh"

namespace flashrt_train::kernels {

namespace {

// ---- optimizer -----------------------------------------------------------------------------------------
constexpr int kReduceBlock = 256;

// Sum of squares over [begin[t], end[t]) by one block per task: threads stride over the range in 16-byte vectors
// (coalesced), accumulate in fp64, and reduce through shared memory. Ranges start on 16-byte boundaries (parameters are
// 64-byte aligned, tasks are multiples of 4096 elements); a tail shorter than a vector is read element by element.
template <typename T>
__global__ void k_range_sum_squares(const T* x, const int64_t* begin, const int64_t* end, double* out) {
  constexpr int kN = Vec16<T>::kN;
  const int64_t t = blockIdx.x, b = begin[t], e = end[t];
  const int64_t vectors = (e - b) / kN;
  double acc = 0.0;
  for (int64_t j = threadIdx.x; j < vectors; j += blockDim.x) {
    float v[kN];
    Vec16<T>::load(x + b + j * kN, v);
    for (int i = 0; i < kN; ++i) acc += static_cast<double>(v[i]) * v[i];
  }
  for (int64_t i = b + vectors * kN + threadIdx.x; i < e; i += blockDim.x) {
    const double v = load_f32(x[i]);
    acc += v * v;
  }
  __shared__ double sh[kReduceBlock];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kReduceBlock / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[t] = sh[0];
}

__global__ void k_range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges) {
  const int64_t r = FRT_INDEX();
  if (r >= ranges) return;
  double acc = 0.0;
  for (int64_t i = first[r]; i < last[r]; ++i) acc += values[i];
  out[r] = acc;
}

// Mirrors ATen adam_math (torch 2.8) for bf16 parameters: opmath_t = float; lr, betas, weight_decay and eps are double;
// the bias corrections are computed in double and enter the update as opmath_t (float), so sqrt(v) / bc2_sqrt is a
// float division. Loop-invariant subexpressions (lr * weight_decay, 1 - beta, lr / bias_correction1) are evaluated on
// the host with the same types and order. grad_scale applies the clip coefficient exactly as an in-place bf16
// `grad *= coefficient` would (bf16 round trip, exact for 1).
// decay = false when lr * weight_decay < 2^-27: for finite p the exact p - lr * wd * p lies within 2^-27 |p| of p,
// less than half the float spacing around p, so the float result is p itself; `p + 0.0f` keeps ATen's -0 -> +0.
// The moment updates spell out the multiply-add contraction torch's build uses (the second product fused with the
// add; tools/adamw_contraction_probe.cpp: 0 mismatches vs torch, the other forms differ where m nearly cancels), so
// the result does not depend on how this compiler would contract the expression.
struct FusedAdamW {
  float grad_scale;
  bool decay;
  double lr_weight_decay, beta1, one_minus_beta1, beta2, one_minus_beta2, eps;
  float step_size, bias_correction2_sqrt;
  bool scale_in_f32 = false;  // the scaled gradient stays fp32 (an fp32 gradient copy), else it is a bf16 tensor
  // p, m, v: the element's current values (fp32 of the bf16 codes), updated in place; g_raw the unscaled gradient.
  __device__ __forceinline__ void operator()(float& p, float g_raw, float& m, float& v) const {
    const float g = scale_in_f32 ? g_raw * grad_scale : bf16_load(bf16_store(g_raw * grad_scale));
    if (decay) {
      p -= lr_weight_decay * p;
    } else {
      p = p + 0.0f;
    }
    m = std::fma(one_minus_beta1, static_cast<double>(g), beta1 * m);
    v = std::fma(one_minus_beta2 * g, static_cast<double>(g), beta2 * v);
    const float denom = (std::sqrt(v) / bias_correction2_sqrt) + eps;
    p -= step_size * m / denom;
  }
};

// A bf16 parameter with an fp32 master copy and fp32 moments (a ZeRO-style optimizer over a bf16 model): the gradient
// is the bf16 one widened, the fused fp32 math runs on the master, and the parameter is the master rounded to bf16.
// One 16-byte vector of the bf16 gradient / parameter (8 elements) and two of each fp32 buffer per thread.
template <typename Update>
__global__ void k_adamw_master_vec(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, Update update,
                                   int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * 8;
  float p[8], g[8], m[8], v[8];
  Vec16<uint16_t>::load(grad + o, g);
  Vec16<float>::load(master + o, p);
  Vec16<float>::load(master + o + 4, p + 4);
  Vec16<float>::load(exp_avg + o, m);
  Vec16<float>::load(exp_avg + o + 4, m + 4);
  Vec16<float>::load(exp_avg_sq + o, v);
  Vec16<float>::load(exp_avg_sq + o + 4, v + 4);
  for (int i = 0; i < 8; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<float>::store(master + o, p);
  Vec16<float>::store(master + o + 4, p + 4);
  Vec16<float>::store(exp_avg + o, m);
  Vec16<float>::store(exp_avg + o + 4, m + 4);
  Vec16<float>::store(exp_avg_sq + o, v);
  Vec16<float>::store(exp_avg_sq + o + 4, v + 4);
  Vec16<uint16_t>::store(param + o, p);
}

template <typename Update>
__global__ void k_adamw_master_elem(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, Update update,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = master[i], m = exp_avg[i], v = exp_avg_sq[i];
  update(p, bf16_load(grad[i]), m, v);
  master[i] = p;
  exp_avg[i] = m;
  exp_avg_sq[i] = v;
  param[i] = bf16_store(p);
}

// An fp32 parameter under the fp32-master optimizer: the parameter is its own master (no rounding on the store), the
// gradient fp32, the same fused math. One 16-byte vector (4 elements) of each buffer per thread.
template <typename Update>
__global__ void k_adamw_master_f32_vec(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, Update update, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * 4;
  float p[4], g[4], m[4], v[4];
  Vec16<float>::load(param + o, p);
  Vec16<float>::load(grad + o, g);
  Vec16<float>::load(exp_avg + o, m);
  Vec16<float>::load(exp_avg_sq + o, v);
  for (int i = 0; i < 4; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<float>::store(param + o, p);
  Vec16<float>::store(exp_avg + o, m);
  Vec16<float>::store(exp_avg_sq + o, v);
}

template <typename Update>
__global__ void k_adamw_master_f32_elem(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, Update update, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = param[i], m = exp_avg[i], v = exp_avg_sq[i];
  update(p, grad[i], m, v);
  param[i] = p;
  exp_avg[i] = m;
  exp_avg_sq[i] = v;
}

// Element-wise update of a flat run: one 16-byte vector of each of param / grad / exp_avg / exp_avg_sq per thread, the
// per-element math in `Update` (FusedAdamW or ForeachAdamW<T>); results round to T on the store.
template <typename T, typename Update>
__global__ void k_adamw_vec(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, Update update, int64_t vectors) {
  constexpr int kN = Vec16<T>::kN;
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t o = j * kN;
  float p[kN], g[kN], m[kN], v[kN];
  Vec16<T>::load(param + o, p);
  Vec16<T>::load(grad + o, g);
  Vec16<T>::load(exp_avg + o, m);
  Vec16<T>::load(exp_avg_sq + o, v);
  for (int i = 0; i < kN; ++i) update(p[i], g[i], m[i], v[i]);
  Vec16<T>::store(param + o, p);
  Vec16<T>::store(exp_avg + o, m);
  Vec16<T>::store(exp_avg_sq + o, v);
}

// The same, one element per thread (the tail of a run).
template <typename T, typename Update>
__global__ void k_adamw_elem(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, Update update, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  float p = load_f32(param[i]), m = load_f32(exp_avg[i]), v = load_f32(exp_avg_sq[i]);
  update(p, load_f32(grad[i]), m, v);
  param[i] = store_as<T>(p);
  exp_avg[i] = store_as<T>(m);
  exp_avg_sq[i] = store_as<T>(v);
}

// torch's foreach AdamW (torch/optim/adam.py _multi_tensor_adam, non-capturable) as a sequence of list ops, each in
// fp32 opmath and rounded to the tensor dtype T; the scalars enter as opmath_t (float). The multiply-adds are written
// as the fused form nvcc produces for ATen's `a + scalar * op(b, c)` and `self + weight * (end - self)`.
template <typename T>
struct ForeachAdamW {
  float grad_scale;
  bool decay;
  float decay_factor, lerp_weight, beta2, one_minus_beta2, bias_correction2_sqrt, eps, step_size;
  __device__ __forceinline__ void operator()(float& p, float g_raw, float& m, float& v) const {
    const auto round = [](float x) { return load_f32(store_as<T>(x)); };
    const float g = round(g_raw * grad_scale);
    if (decay) p = round(p * decay_factor);
    m = round(std::fma(lerp_weight, g - m, m));
    v = round(v * beta2);
    v = round(std::fma(one_minus_beta2, g * g, v));
    float denom = round(std::sqrt(v));
    denom = round(denom / bias_correction2_sqrt);
    denom = round(denom + eps);
    p = std::fma(step_size, m / denom, p);  // rounds to T on the store
  }
};

// A run of n elements of T: the 16-byte-vector kernel over the aligned part, the element kernel over the tail.
template <typename T, typename Update>
void adamw_run(T* param, const T* grad, T* exp_avg, T* exp_avg_sq, int64_t n, const Update& update) {
  constexpr int kN = Vec16<T>::kN;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(exp_avg) |
                        reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / kN : 0;
  FRT_LAUNCH((k_adamw_vec<T, Update>), vectors, param, grad, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * kN;
  FRT_LAUNCH((k_adamw_elem<T, Update>), n - done, param + done, grad + done, exp_avg + done, exp_avg_sq + done, update);
}

// One block per task on the compute stream (the norm reduction; tasks may exceed the 1-D grid FRT_LAUNCH tiles).
template <typename K, typename... Args>
void launch_blocks(const char* name, int64_t blocks, K kernel, Args... args) {
  if (blocks <= 0) return;
  const ::flashrt_train::profile::Scope scope("op:", name, blocks);
  kernel<<<static_cast<unsigned>(blocks), kReduceBlock, 0, static_cast<cudaStream_t>(::flashrt_train::compute_stream())>>>(args...);
  check_launch(name);
}


// ---- the weights after a step ---------------------------------------------------------------------------
// The host's bf16 code of an fp32 value (core/tensor.cpp f32_to_bf16): nearest, ties to even; an inf or a nan keeps
// its top bits (no rounding).
__device__ __forceinline__ uint32_t host_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t exponent = (bits >> 23) & 0xffu, mantissa = bits & 0x7fffffu;
  uint32_t out = ((bits >> 31) << 15) | (exponent << 7) | (mantissa >> 16);
  if (exponent != 0xffu) {
    const uint32_t remainder = mantissa & 0xffffu;
    if (remainder > 0x8000u || (remainder == 0x8000u && (out & 1u))) ++out;
  }
  return out & 0xffffu;
}

// A block a piece of `grain` elements, a tile of kAfterTile elements at a time: every thread its elements of the tile
// (the codes and values written, each changed element's product kept in shared memory, a warp's changes as a mask),
// then the first thread adds the tile's products in element order, those of the elements that changed only: the host
// loop's sum (the other threads go on with the next tile meanwhile, in the other half of the shared arrays).
// Of 32 elements with at least `dense` changed it adds all 32 products, an unchanged element's being +0: the sum starts
// at +0 and rounds to nearest, so it is never -0 and adding a zero leaves its bits. An fp32 parameter changes nearly
// everywhere, and looking for each changed element took most of the kernel's time there.
constexpr int kAfterBlock = 256;
constexpr int kAfterTile = kAfterBlock * 4;
__global__ void __launch_bounds__(kAfterBlock) k_weights_after_step(const float* before, const float* after, const float* grad, uint16_t* halves, float* values,
                                                                    int64_t n, bool rounded, int64_t grain, double* sums, int64_t* counts, int dense) {
  __shared__ double products[2][kAfterTile];
  __shared__ unsigned masks[2][kAfterTile / 32];
  const int t = threadIdx.x, lane = t & 31;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * grain, last = min(n, first + grain);
  double sum = 0.0;
  int64_t count = 0;
  int buffer = 0;
  for (int64_t base = first; base < last; base += kAfterTile, buffer ^= 1) {
    // element base + k * kAfterBlock + t of the tile is its (k * kAfterBlock + t)-th: a warp's 32 in a row, coalesced
#pragma unroll
    for (int k = 0; k < kAfterTile / kAfterBlock; ++k) {
      const int at = k * kAfterBlock + t;
      const int64_t i = base + at;
      bool changed = false;
      double product = 0.0;
      if (i < last) {
        const float a = after[i], b = before[i];
        const uint32_t h = host_bf16(a);
        if (halves != nullptr) halves[i] = static_cast<uint16_t>(h);
        const float now = rounded ? __uint_as_float(h << 16) : a;
        const float was = rounded ? __uint_as_float(host_bf16(b) << 16) : b;
        if (values != nullptr) values[i] = now;
        changed = now != was;
        if (changed) product = __dmul_rn(static_cast<double>(grad[i]), __dsub_rn(static_cast<double>(now), static_cast<double>(was)));
      }
      products[buffer][at] = product;
      const unsigned mask = __ballot_sync(0xffffffffu, changed);
      if (lane == 0) masks[buffer][at >> 5] = mask;
    }
    // the tile's products and masks whole; the sum over the other buffer (two tiles back) over: thread 0 reaches this
    // barrier only after it
    __syncthreads();
    if (t == 0) {
      for (int m = 0; m < kAfterTile / 32; ++m) {
        unsigned mask = masks[buffer][m];
        const int changes = __popc(mask);
        count += changes;
        if (changes >= dense) {
          const double* const p = products[buffer] + m * 32;
#pragma unroll
          for (int g = 0; g < 32; g += 8) {
            double x[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = p[g + k];
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = __dadd_rn(sum, x[k]);
          }
          continue;
        }
        while (mask != 0u) {
          const int k = __ffs(static_cast<int>(mask)) - 1;
          sum = __dadd_rn(sum, products[buffer][m * 32 + k]);
          mask &= mask - 1u;
        }
      }
    }
  }
  if (t == 0) {
    sums[blockIdx.x] = sum;
    counts[blockIdx.x] = count;
  }
}

}  // namespace

void weights_after_step_f32(const float* before, const float* after, const float* grad, uint16_t* halves, float* values, int64_t n, bool rounded,
                            int64_t grain, double* sums, int64_t* counts) {
  if (n <= 0) return;
  if (grain <= 0) throw std::runtime_error("weights_after_step_f32: a piece of no elements");
  const int64_t pieces = (n + grain - 1) / grain;
  if (pieces > kMaxGrid) throw std::runtime_error("weights_after_step_f32: too many pieces");
  // (FRT_TRAIN_LM_AFTER_DENSE, default 8: from how many changed of 32 on all are added; 0: never. The same bits)
  static const int dense = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_AFTER_DENSE");
    const int from = how == nullptr ? 8 : std::atoi(how);
    return from > 0 ? from : 33;
  }();
  const ::flashrt_train::profile::Scope scope("op:", "k_weights_after_step", n);
  k_weights_after_step<<<static_cast<unsigned>(pieces), kAfterBlock, 0, static_cast<cudaStream_t>(compute_stream())>>>(before, after, grad, halves, values, n,
                                                                                                                      rounded, grain, sums, counts, dense);
  check_launch("k_weights_after_step");
}

void range_sum_squares_bf16(const uint16_t* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  launch_blocks("k_range_sum_squares<uint16_t>", tasks, k_range_sum_squares<uint16_t>, x, begin, end, out);
}

void range_sum_squares_f32(const float* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  launch_blocks("k_range_sum_squares<float>", tasks, k_range_sum_squares<float>, x, begin, end, out);
}

void adamw_step_foreach(DType dtype, void* param, const void* grad, void* exp_avg, void* exp_avg_sq, int64_t n, float grad_scale, double lr,
                        double beta1, double beta2, double eps, double weight_decay, int64_t step) {
  // python-float hyperparameters as the list ops receive them (opmath float); bias corrections from double like the host
  const double bias_correction1 = 1.0 - std::pow(beta1, static_cast<double>(step));
  const double bias_correction2 = 1.0 - std::pow(beta2, static_cast<double>(step));
  const float step_size = static_cast<float>((lr / bias_correction1) * -1.0);
  const float bc2_sqrt = static_cast<float>(std::pow(bias_correction2, 0.5));
  const bool decay = weight_decay != 0.0;
  const float decay_factor = static_cast<float>(1.0 - lr * weight_decay);
  const float lerp_weight = static_cast<float>(1.0 - beta1), beta2_f = static_cast<float>(beta2), omb2 = static_cast<float>(1.0 - beta2);
  const float eps_f = static_cast<float>(eps);
  if (dtype == DType::F32) {
    const ForeachAdamW<float> update{grad_scale, decay, decay_factor, lerp_weight, beta2_f, omb2, bc2_sqrt, eps_f, step_size};
    adamw_run(static_cast<float*>(param), static_cast<const float*>(grad), static_cast<float*>(exp_avg), static_cast<float*>(exp_avg_sq), n, update);
  } else if (dtype == DType::BF16) {
    // clip_grad_norm_'s in-place multiply of a bf16 gradient by its 0-dim f32 coefficient computes in bf16: the
    // coefficient is rounded to bf16 first (a bf16 coefficient, the all-bf16 case, is unchanged).
    const float scale_bf16 = bf16_to_f32(f32_to_bf16(grad_scale));
    const ForeachAdamW<uint16_t> update{scale_bf16, decay, decay_factor, lerp_weight, beta2_f, omb2, bc2_sqrt, eps_f, step_size};
    adamw_run(static_cast<uint16_t*>(param), static_cast<const uint16_t*>(grad), static_cast<uint16_t*>(exp_avg), static_cast<uint16_t*>(exp_avg_sq), n,
              update);
  } else {
    throw std::runtime_error("adamw_step_foreach: dtype must be bf16 or f32");
  }
}

void range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges) {
  FRT_LAUNCH(k_range_sum_f64, ranges, values, first, last, out);
}

void adamw_step_bf16(uint16_t* param, const uint16_t* grad, uint16_t* exp_avg, uint16_t* exp_avg_sq, int64_t n, float grad_scale, double lr,
                     double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                     double bias_correction2_sqrt) {
  // FusedAdamMathFunctor hands the double bias corrections to adam_math as opmath_t (float).
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  const FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  adamw_run(param, grad, exp_avg, exp_avg_sq, n, update);
}

void adamw_step_fused_master(uint16_t* param, const uint16_t* grad, float* master, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale,
                             double lr, double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                             double bias_correction2_sqrt) {
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  update.scale_in_f32 = true;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(master) |
                        reinterpret_cast<uintptr_t>(exp_avg) | reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / 8 : 0;
  FRT_LAUNCH((k_adamw_master_vec<FusedAdamW>), vectors, param, grad, master, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * 8;
  FRT_LAUNCH((k_adamw_master_elem<FusedAdamW>), n - done, param + done, grad + done, master + done, exp_avg + done, exp_avg_sq + done, update);
}

void adamw_step_fused_master_f32(float* param, const float* grad, float* exp_avg, float* exp_avg_sq, int64_t n, float grad_scale, double lr,
                                 double beta1, double beta2, double eps, double weight_decay, double bias_correction1,
                                 double bias_correction2_sqrt) {
  const float bc1 = static_cast<float>(bias_correction1), bc2_sqrt = static_cast<float>(bias_correction2_sqrt);
  const float step_size = static_cast<float>(lr / bc1);
  const double lr_weight_decay = lr * weight_decay;
  const bool decay = !(std::fabs(lr_weight_decay) < 0x1p-27);
  FusedAdamW update{grad_scale, decay, lr_weight_decay, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt};
  update.scale_in_f32 = true;
  const bool aligned = (reinterpret_cast<uintptr_t>(param) | reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(exp_avg) |
                        reinterpret_cast<uintptr_t>(exp_avg_sq)) % 16 == 0;
  const int64_t vectors = aligned ? n / 4 : 0;
  FRT_LAUNCH((k_adamw_master_f32_vec<FusedAdamW>), vectors, param, grad, exp_avg, exp_avg_sq, update);
  const int64_t done = vectors * 4;
  FRT_LAUNCH((k_adamw_master_f32_elem<FusedAdamW>), n - done, param + done, grad + done, exp_avg + done, exp_avg_sq + done, update);
}
}  // namespace flashrt_train::kernels
