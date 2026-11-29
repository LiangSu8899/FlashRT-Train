// Inputs and the objective: patches and embeddings, the image history's tables and orders, the flow-matching blend,
// the squared error and its backward.
#include "kernels/common.cuh"

namespace flashrt_train::kernels {

namespace {

// ---- inputs --------------------------------------------------------------------------------------
template <typename T>
__global__ void k_embedding_gather(const T* table, const int64_t* ids, T* out, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i < n) out[i] = table[ids[i / dim] * dim + i % dim];
}

// The same patches with the channel last: element (ky * patch + kx) * channels + c of a patch's row. The values are the
// images' (a copy).
__global__ void k_im2col_channels_last(const uint16_t* images, uint16_t* out, int64_t channels, int64_t size, int64_t patch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t grid = size / patch;
  const int64_t patch_elems = channels * patch * patch;
  const int64_t e = i % patch_elems;
  const int64_t p = (i / patch_elems) % (grid * grid);
  const int64_t b = i / (patch_elems * grid * grid);
  const int64_t c = e % channels;
  const int64_t kx = (e / channels) % patch;
  const int64_t ky = e / (channels * patch);
  const int64_t py = p / grid, px = p % grid;
  out[i] = images[((b * channels + c) * size + (py * patch + ky)) * size + (px * patch + kx)];
}

// A convolution's fp32 weight [filters, channels, patch, patch] as bf16 rows in that element order (rounded to nearest
// even): the operand of the product over channel-last patches.
__global__ void k_conv_weight_channels_last(const float* weight, uint16_t* out, int64_t channels, int64_t patch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t patch_elems = channels * patch * patch;
  const int64_t o = i / patch_elems, e = i % patch_elems;
  const int64_t c = e % channels, kx = (e / channels) % patch, ky = e / (channels * patch);
  out[i] = bf16_store(weight[((o * channels + c) * patch + ky) * patch + kx]);
}

template <typename In, typename Out>
__global__ void k_im2col(const In* images, Out* out, int64_t channels, int64_t size, int64_t patch, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t grid = size / patch;
  const int64_t patch_elems = channels * patch * patch;
  const int64_t e = i % patch_elems;
  const int64_t p = (i / patch_elems) % (grid * grid);
  const int64_t b = i / (patch_elems * grid * grid);
  const int64_t kx = e % patch;
  const int64_t ky = (e / patch) % patch;
  const int64_t c = e / (patch * patch);
  const int64_t py = p / grid, px = p % grid;
  out[i] = store_as<Out>(load_f32(images[((b * channels + c) * size + (py * patch + ky)) * size + (px * patch + kx)]));
}

template <typename A, typename O>
__global__ void k_blend_actions_noise(const A* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                                      O* out, int64_t per_sample, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float t = time ? time[i / per_sample] : 1.0f;
  const float alpha = a0 + a1 * t, beta = n0 + n1 * t;
  if constexpr (std::is_same_v<O, float>) {
    // Kept in fp32: the two products and the sum round separately, as the host's three tensor ops do.
    out[i] = __fadd_rn(__fmul_rn(beta, noise[i]), __fmul_rn(alpha, load_f32(actions[i])));
  } else {
    out[i] = bf16_store(alpha * load_f32(actions[i]) + beta * noise[i]);
  }
}

template <typename A, typename P>
__global__ void k_squared_error(const P* pi, const A* actions, const float* noise, int target, bool accumulate, float* out,
                                int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  const float d = load_f32(pi[i]) - ref;
  out[i] = accumulate ? out[i] + d * d : d * d;
}

template <typename T>
__global__ void k_embedding_bwd(const T* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                const int64_t* unique_count, T* table_grad, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t u = i / dim, d = i % dim;
  if (u >= unique_count[0]) return;
  double acc = 0.0;
  for (int64_t j = offsets[u]; j < offsets[u + 1]; ++j) acc += load_f32(grad[order[j] * dim + d]);
  const int64_t e = unique_ids[u] * dim + d;
  table_grad[e] = store_as<T>(static_cast<float>(load_f32(table_grad[e]) + acc));
}

template <typename A, typename P>
__global__ void k_squared_error_bwd(const P* pi, const A* actions, const float* noise, int target, float scale, P* grad,
                                    int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  grad[i] = store_as<P>(scale * (load_f32(pi[i]) - ref));
}

// Weighted: d (sum(l * w) / count) / d pi = 2 * (w / count) * (pi - target), the host's (1 / mask.sum()) * mask then
// the squared error's backward.
template <typename P, typename A, typename W>
__global__ void k_squared_error_bwd_w(const P* pi, const A* actions, const float* noise, int target, const float* count, const W* w, P* grad,
                                      int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float a = load_f32(actions[i]);
  const float ref = target == 0 ? a : noise[i] - a;
  const float g = load_f32(w[i]) / count[0];
  grad[i] = store_as<P>((2.0f * g) * (load_f32(pi[i]) - ref));
}

// count[0] = max(bf16(sum(w)), 1) by one block: the mask's sum is exact in fp32 for 0/1 weights, then rounds to bf16 as
// the host's bf16 tensor sum does.
template <typename W>
__global__ void k_loss_mask_count(const W* w, int64_t n, float* count) {
  __shared__ float part[256];
  float acc = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += 256) acc += load_f32(w[i]);
  part[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float rounded = bf16_load(bf16_store(part[0]));
    count[0] = rounded < 1.0f ? 1.0f : rounded;
  }
}

}  // namespace

void embedding_backward_accumulate_bf16(const uint16_t* grad, const int64_t* unique_ids, const int64_t* offsets,
                                        const int64_t* order, uint16_t* table_grad, const int64_t* unique_count, int64_t max_unique,
                                        int64_t dim) {
  FRT_LAUNCH(k_embedding_bwd<uint16_t>, max_unique * dim, grad, unique_ids, offsets, order, unique_count, table_grad, dim);
}

void embedding_backward_accumulate_f32(const float* grad, const int64_t* unique_ids, const int64_t* offsets, const int64_t* order,
                                       float* table_grad, const int64_t* unique_count, int64_t max_unique, int64_t dim) {
  FRT_LAUNCH(k_embedding_bwd<float>, max_unique * dim, grad, unique_ids, offsets, order, unique_count, table_grad, dim);
}

void embedding_gather_bf16(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t count, int64_t dim) {
  FRT_LAUNCH(k_embedding_gather<uint16_t>, count * dim, table, ids, out, dim);
}

void embedding_gather_f32(const float* table, const int64_t* ids, float* out, int64_t count, int64_t dim) {
  FRT_LAUNCH(k_embedding_gather<float>, count * dim, table, ids, out, dim);
}

void im2col_patches_channels_last_bf16(const uint16_t* images, uint16_t* out, int64_t batch, int64_t channels, int64_t size, int64_t patch) {
  const int64_t grid = size / patch;
  FRT_LAUNCH(k_im2col_channels_last, batch * grid * grid * channels * patch * patch, images, out, channels, size, patch);
}

void conv_weight_channels_last_bf16(const float* weight, uint16_t* out, int64_t filters, int64_t channels, int64_t patch) {
  FRT_LAUNCH(k_conv_weight_channels_last, filters * channels * patch * patch, weight, out, channels, patch);
}

void im2col_patches_bf16(const uint16_t* images, uint16_t* out, int64_t batch, int64_t channels, int64_t size,
                         int64_t patch) {
  const int64_t grid = size / patch;
  FRT_LAUNCH((k_im2col<uint16_t, uint16_t>), batch * grid * grid * channels * patch * patch, images, out, channels, size, patch);
}

void im2col_patches(const DTensor& images, const DTensor& out, int64_t batch, int64_t channels, int64_t size, int64_t patch) {
  require_param_dtype(images, "im2col images");
  require_param_dtype(out, "im2col patches");
  const int64_t grid = size / patch, n = batch * grid * grid * channels * patch * patch;
  if (images.dtype == DType::F32 && out.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<float, float>), n, images.as<float>(), out.as<float>(), channels, size, patch);
  } else if (images.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<float, uint16_t>), n, images.as<float>(), out.as<uint16_t>(), channels, size, patch);
  } else if (out.dtype == DType::F32) {
    FRT_LAUNCH((k_im2col<uint16_t, float>), n, images.as<uint16_t>(), out.as<float>(), channels, size, patch);
  } else {
    FRT_LAUNCH((k_im2col<uint16_t, uint16_t>), n, images.as<uint16_t>(), out.as<uint16_t>(), channels, size, patch);
  }
}

void blend_actions_noise_bf16(const uint16_t* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                              uint16_t* out, int64_t per_sample, int64_t n) {
  FRT_LAUNCH((k_blend_actions_noise<uint16_t, uint16_t>), n, actions, noise, time, a0, a1, n0, n1, out, per_sample);
}

void blend_actions_noise_f32(const float* actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                             uint16_t* out, int64_t per_sample, int64_t n) {
  FRT_LAUNCH((k_blend_actions_noise<float, uint16_t>), n, actions, noise, time, a0, a1, n0, n1, out, per_sample);
}

void blend_actions_noise(const DTensor& actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                         const DTensor& out, int64_t per_sample) {
  require_param_dtype(actions, "blend actions");
  require_param_dtype(out, "blend output");
  const int64_t n = out.numel();
  if (actions.dtype == DType::F32 && out.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<float, float>), n, actions.as<float>(), noise, time, a0, a1, n0, n1, out.as<float>(), per_sample);
  } else if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<float, uint16_t>), n, actions.as<float>(), noise, time, a0, a1, n0, n1, out.as<uint16_t>(), per_sample);
  } else if (out.dtype == DType::F32) {
    FRT_LAUNCH((k_blend_actions_noise<uint16_t, float>), n, actions.as<uint16_t>(), noise, time, a0, a1, n0, n1, out.as<float>(), per_sample);
  } else {
    FRT_LAUNCH((k_blend_actions_noise<uint16_t, uint16_t>), n, actions.as<uint16_t>(), noise, time, a0, a1, n0, n1, out.as<uint16_t>(),
               per_sample);
  }
}

namespace {

template <typename P>
void squared_error_impl(const P* pi, const DTensor& actions, const float* noise, int target, bool accumulate, float* out, int64_t n) {
  if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error<float, P>), n, pi, actions.as<float>(), noise, target, accumulate, out);
  } else {
    FRT_LAUNCH((k_squared_error<uint16_t, P>), n, pi, actions.as<uint16_t>(), noise, target, accumulate, out);
  }
}

template <typename P>
void squared_error_backward_impl(const P* pi, const DTensor& actions, const float* noise, int target, float scale, P* grad, int64_t n) {
  if (actions.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error_bwd<float, P>), n, pi, actions.as<float>(), noise, target, scale, grad);
  } else {
    FRT_LAUNCH((k_squared_error_bwd<uint16_t, P>), n, pi, actions.as<uint16_t>(), noise, target, scale, grad);
  }
}

template <typename P, typename A>
void squared_error_backward_w_impl2(const P* pi, const A* actions, const float* noise, int target, const DTensor& weights, const float* count, P* grad,
                                    int64_t n) {
  if (weights.numel() != n) throw std::runtime_error("squared_error_backward: weights must match the loss elements");
  if (weights.dtype == DType::F32) {
    FRT_LAUNCH((k_squared_error_bwd_w<P, A, float>), n, pi, actions, noise, target, count, weights.as<float>(), grad);
  } else if (weights.dtype == DType::BF16) {
    FRT_LAUNCH((k_squared_error_bwd_w<P, A, uint16_t>), n, pi, actions, noise, target, count, weights.as<uint16_t>(), grad);
  } else {
    throw std::runtime_error("squared_error_backward: weights must be bf16 or f32");
  }
}

template <typename P>
void squared_error_backward_w_impl(const P* pi, const DTensor& actions, const float* noise, int target, const DTensor& weights, const float* count, P* grad,
                                   int64_t n) {
  if (actions.dtype == DType::F32) {
    squared_error_backward_w_impl2<P, float>(pi, actions.as<float>(), noise, target, weights, count, grad, n);
  } else {
    squared_error_backward_w_impl2<P, uint16_t>(pi, actions.as<uint16_t>(), noise, target, weights, count, grad, n);
  }
}

}  // namespace

void squared_error_f32(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out,
                       int64_t n) {
  squared_error_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, accumulate, out, n);
}

void squared_error_f32(const DTensor& pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out) {
  require_param_dtype(pi, "squared_error pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_impl(pi.as<float>(), actions, noise, t, accumulate, out, pi.numel());
  } else {
    squared_error_impl(pi.as<uint16_t>(), actions, noise, t, accumulate, out, pi.numel());
  }
}

void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, float scale,
                                 uint16_t* grad, int64_t n) {
  squared_error_backward_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, scale, grad, n);
}

void squared_error_backward_bf16(const uint16_t* pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights,
                                 const float* count, uint16_t* grad, int64_t n) {
  squared_error_backward_w_impl(pi, actions, noise, target == Target::kActions ? 0 : 1, weights, count, grad, n);
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, const DTensor& weights, const float* count,
                            const DTensor& grad) {
  require_param_dtype(pi, "squared_error pi");
  if (grad.dtype != pi.dtype) throw std::runtime_error("squared_error_backward: grad dtype must match pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_backward_w_impl(pi.as<float>(), actions, noise, t, weights, count, grad.as<float>(), pi.numel());
  } else {
    squared_error_backward_w_impl(pi.as<uint16_t>(), actions, noise, t, weights, count, grad.as<uint16_t>(), pi.numel());
  }
}

void loss_mask_count(const DTensor& weights, float* count) {
  cudaStream_t stream = static_cast<cudaStream_t>(compute_stream());
  if (weights.dtype == DType::F32) {
    k_loss_mask_count<float><<<1, 256, 0, stream>>>(weights.as<float>(), weights.numel(), count);
  } else if (weights.dtype == DType::BF16) {
    k_loss_mask_count<uint16_t><<<1, 256, 0, stream>>>(weights.as<uint16_t>(), weights.numel(), count);
  } else {
    throw std::runtime_error("loss_mask_count: weights must be bf16 or f32");
  }
  check_launch("loss_mask_count");
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, float scale, const DTensor& grad) {
  require_param_dtype(pi, "squared_error pi");
  if (grad.dtype != pi.dtype) throw std::runtime_error("squared_error_backward: grad dtype must match pi");
  const int t = target == Target::kActions ? 0 : 1;
  if (pi.dtype == DType::F32) {
    squared_error_backward_impl(pi.as<float>(), actions, noise, t, scale, grad.as<float>(), pi.numel());
  } else {
    squared_error_backward_impl(pi.as<uint16_t>(), actions, noise, t, scale, grad.as<uint16_t>(), pi.numel());
  }
}

namespace {

__global__ void k_temporal_posemb_bf16(uint16_t* out, int64_t frames, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % dim, f = i / dim, half = dim / 2;
  const int64_t j = d < half ? d : d - half;
  // the host: omega = 1 / temperature ** (arange(half) / half), angles = outer(t, omega), [sin, cos] - [sin 0, cos 0]
  const float omega = 1.0f / powf(10000.0f, static_cast<float>(j) / static_cast<float>(half));
  const float angle = static_cast<float>(f - (frames - 1)) * omega;
  out[i] = bf16_store(d < half ? sinf(angle) : cosf(angle) - 1.0f);
}

__global__ void k_add_frame_table_bf16(uint16_t* x, const uint16_t* pe, int64_t frames, int64_t tokens, int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % dim, f = (i / (dim * tokens)) % frames;
  x[i] = bf16_store(bf16_load(x[i]) + bf16_load(pe[f * dim + d]));
}

// pieces of 8 bf16 (16 bytes) along the head dimension
__global__ void k_frames_to_time_major_vec(const uint4* in, uint4* out, int64_t frames, int64_t tokens, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [(s, t, h), f, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t f = (i / pieces) % frames;
  const int64_t h = (i / (pieces * frames)) % heads;
  const int64_t t = (i / (pieces * frames * heads)) % tokens;
  const int64_t s = i / (pieces * frames * heads * tokens);
  out[i] = in[(((s * frames + f) * tokens + t) * heads + h) * pieces + p];
}

__global__ void k_time_major_to_frames_vec(const uint4* in, uint4* out, int64_t frames, int64_t tokens, int64_t heads, int64_t pieces, int64_t n) {
  const int64_t i = FRT_INDEX();  // piece index in the [s, f, t, h, p] output
  if (i >= n) return;
  const int64_t p = i % pieces;
  const int64_t h = (i / pieces) % heads;
  const int64_t t = (i / (pieces * heads)) % tokens;
  const int64_t f = (i / (pieces * heads * tokens)) % frames;
  const int64_t s = i / (pieces * heads * tokens * frames);
  out[i] = in[(((s * tokens + t) * heads + h) * frames + f) * pieces + p];
}

__global__ void k_causal_mask(uint8_t* allowed, int64_t len, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t k = i % len, q = (i / len) % len;
  allowed[i] = k <= q ? 1 : 0;
}

}  // namespace

void temporal_posemb_bf16(uint16_t* out, int64_t frames, int64_t dim) {
  if (dim % 2 != 0) throw std::runtime_error("temporal_posemb_bf16: dim must be even");
  FRT_LAUNCH(k_temporal_posemb_bf16, frames * dim, out, frames, dim);
}

void add_frame_table_bf16(uint16_t* x, const uint16_t* pe, int64_t sequences, int64_t frames, int64_t tokens, int64_t dim) {
  FRT_LAUNCH(k_add_frame_table_bf16, sequences * frames * tokens * dim, x, pe, frames, tokens, dim);
}

void frames_to_time_major_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 != 0 || !aligned_to(in, 16) || !aligned_to(out, 16)) throw std::runtime_error("frames_to_time_major_bf16: 16-byte head rows required");
  const int64_t pieces = head_dim / 8;
  FRT_LAUNCH(k_frames_to_time_major_vec, sequences * frames * tokens * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out),
             frames, tokens, heads, pieces);
}

void time_major_to_frames_bf16(const uint16_t* in, uint16_t* out, int64_t sequences, int64_t frames, int64_t tokens, int64_t heads,
                               int64_t head_dim) {
  if (head_dim % 8 != 0 || !aligned_to(in, 16) || !aligned_to(out, 16)) throw std::runtime_error("time_major_to_frames_bf16: 16-byte head rows required");
  const int64_t pieces = head_dim / 8;
  FRT_LAUNCH(k_time_major_to_frames_vec, sequences * frames * tokens * heads * pieces, reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out),
             frames, tokens, heads, pieces);
}

void causal_mask(uint8_t* allowed, int64_t batch, int64_t len) { FRT_LAUNCH(k_causal_mask, batch * len * len, allowed, len); }
}  // namespace flashrt_train::kernels
