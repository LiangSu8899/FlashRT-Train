// The policy schedule's boundaries as one launch each (docs/POLICY.md): the elementwise work between two of the
// action expert's products, and the rotary embedding with the copies behind the prefix's keys and values.
#include "kernels/common.cuh"

namespace flashrt_train::kernels {

namespace {

// One block per token row, a thread per 16-byte vector of it, four threads per chunk of the row statistic (the lanes
// of k_row_reduce_coop): the gated residual x + bf16(y * gate) into `res` (y null: the row is x as it is), 1 / rms of
// that row, and its adaptive norm into `out`. The gate is the third part of `gate_mod`'s rows, in bf16 as the
// unfused form stores it.
template <typename M, typename G, bool kOneRounding>
__global__ void k_policy_ada_norm(const uint16_t* x, const uint16_t* y, const G* gate_mod, uint16_t* res, const M* mod, uint16_t* out, float eps,
                                  int64_t len, int64_t dim) {
  extern __shared__ float parts[];
  const int64_t r = blockIdx.x, b = r / len;
  const int t = threadIdx.x, lane = t & 31, sub = t & (kRowLanes - 1);
  const int64_t k0 = static_cast<int64_t>(t) * kRowRun, chunks = dim / kReduceChunk;
  float v[kRowRun];
  Vec16<uint16_t>::load(x + r * dim + k0, v);
  if (y) {
    float yv[kRowRun];
    Vec16<uint16_t>::load(y + r * dim + k0, yv);
    const G* g = gate_mod + b * 3 * dim + 2 * dim + k0;
#pragma unroll
    for (int i = 0; i < kRowRun; ++i) {
      if constexpr (kOneRounding) {  // gated_residual_fma_bf16's sum
        v[i] = bf16_load(bf16_store(std::fma(yv[i], bf16_load(bf16_store(load_f32(g[i]))), v[i])));
      } else {
        const float gated = bf16_load(bf16_store(yv[i] * bf16_load(bf16_store(load_f32(g[i])))));
        v[i] = bf16_load(bf16_store(v[i] + gated));
      }
    }
    Vec16<uint16_t>::store(res + r * dim + k0, v);
  }
  float acc = 0.0f;
#pragma unroll
  for (int l = 0; l < kRowLanes; ++l) {
    if (l > 0) acc = __shfl_sync(0xffffffffu, acc, (lane & ~(kRowLanes - 1)) + l - 1);
    if (sub == l)
      for (int i = 0; i < kRowRun; ++i) acc = std::fma(v[i], v[i], acc);
  }
  if (sub == kRowLanes - 1) parts[t / kRowLanes] = acc;
  __syncthreads();
  if (t == 0) {
    float sum = 0.0f;
    for (int64_t c = 0; c < chunks; ++c) sum += parts[c];
    parts[chunks] = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = parts[chunks];
  const M* m = mod + b * 3 * dim;
  float o[kRowRun];
#pragma unroll
  for (int i = 0; i < kRowRun; ++i) {
    const float normed = v[i] * inv;
    o[i] = normed * (1.0f + load_f32(m[k0 + i])) + load_f32(m[dim + k0 + i]);
  }
  Vec16<uint16_t>::store(out + r * dim + k0, o);
}

// A thread per 16-byte vector of a token's projections: its heads' queries rotated into `q_rot`, its key rotated and
// its value copied into the token's row behind the prefix's (`key_pos`) in the layer's keys and values.
__global__ void k_policy_rope_keys(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* cos, const uint16_t* sin, uint16_t* q_rot,
                                   uint16_t* k_all, uint16_t* v_all, int64_t len, int64_t heads, int64_t head_dim, int64_t key_rows, int64_t key_pos,
                                   int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per = (heads + 2) * head_dim / 8;
  const int64_t row = j / per, e = (j % per) * 8, b = row / len, l = row % len;
  const int64_t half = head_dim / 2, d = e % head_dim;
  const int64_t dst_row = (b * key_rows + key_pos + l) * head_dim;
  if (e >= (heads + 1) * head_dim) {
    *reinterpret_cast<uint4*>(v_all + dst_row + d) = *reinterpret_cast<const uint4*>(v + row * head_dim + d);
    return;
  }
  const bool key = e >= heads * head_dim;
  const uint16_t* src = key ? k + row * head_dim : q + row * heads * head_dim + (e - d);
  uint16_t* dst = key ? k_all + dst_row : q_rot + row * heads * head_dim + (e - d);
  const int64_t t = row * head_dim + d;
  float x[8], r[8], c[8], s[8];
  Vec16<uint16_t>::load(src + d, x);
  Vec16<uint16_t>::load(src + (d < half ? d + half : d - half), r);
  Vec16<uint16_t>::load(cos + t, c);
  Vec16<uint16_t>::load(sin + t, s);
  for (int i = 0; i < 8; ++i) x[i] = x[i] * c[i] + (d < half ? -r[i] : r[i]) * s[i];
  Vec16<uint16_t>::store(dst + d, x);
}

template <typename M, typename G>
void launch_policy_ada_norm(const uint16_t* x, const uint16_t* y, const G* gate_mod, uint16_t* res, const M* mod, uint16_t* out, float eps,
                            int64_t rows, int64_t len, int64_t dim, bool one_rounding) {
  const ::flashrt_train::profile::Scope scope("op:", "k_policy_ada_norm", rows * dim);
  const unsigned threads = static_cast<unsigned>(dim / kRowRun);
  const size_t shared = static_cast<size_t>(dim / kReduceChunk + 1) * sizeof(float);
  const auto stream = static_cast<cudaStream_t>(::flashrt_train::compute_stream());
  if (one_rounding) {
    k_policy_ada_norm<M, G, true><<<static_cast<unsigned>(rows), threads, shared, stream>>>(x, y, gate_mod, res, mod, out, eps, len, dim);
  } else {
    k_policy_ada_norm<M, G, false><<<static_cast<unsigned>(rows), threads, shared, stream>>>(x, y, gate_mod, res, mod, out, eps, len, dim);
  }
  check_launch("k_policy_ada_norm");
}

}  // namespace

bool policy_fused_fits(int64_t rows, int64_t dim, int64_t head_dim) {
  // a block of whole warps with a thread per vector of the row; a vector and its rotated partner within a half head
  return rows > 0 && rows <= kMaxGrid && dim % (32 * kRowRun) == 0 && dim / kRowRun <= 1024 && head_dim % 16 == 0;
}

void policy_ada_norm_bf16(const uint16_t* x, const uint16_t* y, const DTensor* gate_modulation, uint16_t* res, const DTensor& modulation,
                          uint16_t* out, float eps, int64_t batch, int64_t len, int64_t dim, bool residual_one_rounding) {
  require_param_dtype(modulation, "policy_ada_norm modulation");
  const int64_t rows = batch * len;
  if (!policy_fused_fits(rows, dim, 16) || !aligned_to(x, 16) || !aligned_to(out, 16) || !aligned_to(modulation.data, 16) ||
      (y && (!gate_modulation || !res || !aligned_to(y, 16) || !aligned_to(res, 16) || !aligned_to(gate_modulation->data, 16)))) {
    throw std::runtime_error("policy_ada_norm_bf16: rows of whole 512-byte pieces at 16-byte alignment required (policy_fused_fits)");
  }
  if (y) require_param_dtype(*gate_modulation, "policy_ada_norm gate modulation");
  const bool mod_f32 = modulation.dtype == DType::F32, gate_f32 = y && gate_modulation->dtype == DType::F32;
  if (mod_f32 && (!y || gate_f32)) {
    launch_policy_ada_norm(x, y, y ? gate_modulation->as<float>() : nullptr, res, modulation.as<float>(), out, eps, rows, len, dim, residual_one_rounding);
  } else if (!mod_f32 && (!y || !gate_f32)) {
    launch_policy_ada_norm(x, y, y ? gate_modulation->as<uint16_t>() : nullptr, res, modulation.as<uint16_t>(), out, eps, rows, len, dim, residual_one_rounding);
  } else {
    throw std::runtime_error("policy_ada_norm_bf16: the two modulations must share a dtype");
  }
}

void policy_rope_keys_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* cos, const uint16_t* sin, uint16_t* q_rot,
                           uint16_t* k_all, uint16_t* v_all, int64_t batch, int64_t len, int64_t heads, int64_t head_dim, int64_t key_rows,
                           int64_t key_pos) {
  if (head_dim % 16 != 0 || !aligned_to(q, 16) || !aligned_to(k, 16) || !aligned_to(v, 16) || !aligned_to(cos, 16) || !aligned_to(sin, 16) ||
      !aligned_to(q_rot, 16) || !aligned_to(k_all, 16) || !aligned_to(v_all, 16)) {
    throw std::runtime_error("policy_rope_keys_bf16: 16-byte head rows required (policy_fused_fits)");
  }
  FRT_LAUNCH(k_policy_rope_keys, batch * len * (heads + 2) * head_dim / 8, q, k, v, cos, sin, q_rot, k_all, v_all, len, heads, head_dim, key_rows,
             key_pos);
}
}  // namespace flashrt_train::kernels
