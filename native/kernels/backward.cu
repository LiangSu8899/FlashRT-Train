// Backward kernels of the elementwise and attention operators: activations, GeGLU, strided rows, rotary embedding.
#include "kernels/common.cuh"

namespace flashrt_train::kernels {

namespace {

// ---- backward --------------------------------------------------------------------------------------
constexpr float kGeluBeta = 0.7978845608028654f;  // sqrt(2 / pi)

constexpr float kGeluKappa = 0.044715f;

__device__ __forceinline__ float gelu_tanh_bwd_elem(float v, float grad_out) {
  const float x_sq = v * v;
  const float t = std::tanh(kGeluBeta * (v + kGeluKappa * x_sq * v));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * v * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  return grad_out * (left_derivative + right_derivative);
}

__global__ void k_gelu_tanh_bwd(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  grad_in[i] = bf16_store(gelu_tanh_bwd_elem(bf16_load(x[i]), bf16_load(grad_out[i])));
}

// The same by 16-byte vectors (n % 8 == 0, aligned bases); grad_in may alias grad_out.
__global__ void k_gelu_tanh_bwd_vec(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float v[8], d[8];
  Vec16<uint16_t>::load(x + j * 8, v);
  Vec16<uint16_t>::load(grad_out + j * 8, d);
  for (int i = 0; i < 8; ++i) v[i] = gelu_tanh_bwd_elem(v[i], d[i]);
  Vec16<uint16_t>::store(grad_in + j * 8, v);
}

// gelu_tanh_bf16's element (kernels/elementwise.cu, the same expression) and the backward writing it in its pass:
// act = bf16(gelu(x)) for the product that follows it, grad_in = gelu_tanh_bwd_elem's value, from one read of x.
__device__ __forceinline__ float gelu_tanh_act_elem(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  return 0.5f * x * (1.0f + std::tanh(inner));
}

__global__ void k_gelu_tanh_bwd_act_vec(const uint16_t* x, const uint16_t* grad_out, uint16_t* act, uint16_t* grad_in, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float v[8], d[8], a[8];
  Vec16<uint16_t>::load(x + j * 8, v);
  Vec16<uint16_t>::load(grad_out + j * 8, d);
  for (int i = 0; i < 8; ++i) {
    a[i] = gelu_tanh_act_elem(v[i]);
    v[i] = gelu_tanh_bwd_elem(v[i], d[i]);
  }
  Vec16<uint16_t>::store(act + j * 8, a);
  Vec16<uint16_t>::store(grad_in + j * 8, v);
}

__global__ void k_gelu_tanh_bwd_act(const uint16_t* x, const uint16_t* grad_out, uint16_t* act, uint16_t* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float v = bf16_load(x[i]), d = bf16_load(grad_out[i]);
  act[i] = bf16_store(gelu_tanh_act_elem(v));
  grad_in[i] = bf16_store(gelu_tanh_bwd_elem(v, d));
}

// GeGLU product gelu_tanh(gate) * up and its backward in one pass each, with exactly the per-element arithmetic and
// bf16 rounding points of gelu_tanh_bf16 -> mul_bf16 (forward) and mul_bf16, mul_bf16 -> gelu_tanh_backward_bf16
// (backward), so no gelu output tensor is kept.
__device__ __forceinline__ float geglu_elem(float x, float u) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  return bf16_load(act) * u;
}

__global__ void k_geglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  out[i] = bf16_store(geglu_elem(bf16_load(gate[i]), bf16_load(up[i])));
}

__global__ void k_geglu_vec(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], u[8];
  Vec16<uint16_t>::load(gate + j * 8, x);
  Vec16<uint16_t>::load(up + j * 8, u);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(geglu_elem(x[i], u[i])));
  Vec16<uint16_t>::store(out + j * 8, x);
}

// grad_up = d * gelu(x) and grad_gate = gelu'(x) * (d * u), with the forward's rounding points.
__device__ __forceinline__ void geglu_bwd_elem(float x, float u, float d, float& g_up, float& g_gate) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  const uint16_t act = bf16_store(0.5f * x * (1.0f + std::tanh(inner)));
  g_up = d * bf16_load(act);
  const uint16_t d_act = bf16_store(d * u);
  const float x_sq = x * x;
  const float t = std::tanh(kGeluBeta * (x + kGeluKappa * x_sq * x));
  const float left_derivative = 0.5f * (1.0f + t);
  const float right_derivative = 0.5f * x * (1.0f - t * t) * kGeluBeta * (1.0f + 3.0f * kGeluKappa * x_sq);
  g_gate = bf16_load(d_act) * (left_derivative + right_derivative);
}

__global__ void k_geglu_bwd(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                            int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  // All inputs are read before any output is written, so grad_up may alias up and grad_gate may alias gate or grad_out.
  float g_up, g_gate;
  geglu_bwd_elem(bf16_load(gate[i]), bf16_load(up[i]), bf16_load(grad_out[i]), g_up, g_gate);
  grad_up[i] = bf16_store(g_up);
  grad_gate[i] = bf16_store(g_gate);
}

__global__ void k_geglu_bwd_vec(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                                int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  float x[8], u[8], d[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + j * 8, x);
  Vec16<uint16_t>::load(up + j * 8, u);
  Vec16<uint16_t>::load(grad_out + j * 8, d);
  for (int i = 0; i < 8; ++i) geglu_bwd_elem(x[i], u[i], d[i], g_up[i], g_gate[i]);
  Vec16<uint16_t>::store(grad_up + j * 8, g_up);
  Vec16<uint16_t>::store(grad_gate + j * 8, g_gate);
}

// Strided-row forms: rows of `width` (elements or 16-byte vectors) with their own strides.
__global__ void k_geglu_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  out[r * out_stride + c] = bf16_store(geglu_elem(bf16_load(gate[at]), bf16_load(up[at])));
}

__global__ void k_geglu_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t vec_width,
                                 int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  for (int i = 0; i < 8; ++i) x[i] = bf16_load(bf16_store(geglu_elem(x[i], u[i])));
  Vec16<uint16_t>::store(out + r * out_stride + c, x);
}

__global__ void k_geglu_bwd_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                 uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t width, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  float g_up, g_gate;
  geglu_bwd_elem(bf16_load(gate[at]), bf16_load(up[at]), bf16_load(grad_out[r * grad_out_stride + c]), g_up, g_gate);
  grad_up[r * grad_stride + c] = bf16_store(g_up);
  grad_gate[r * grad_stride + c] = bf16_store(g_gate);
}

__global__ void k_geglu_bwd_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                     uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t vec_width, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8], d[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  Vec16<uint16_t>::load(grad_out + r * grad_out_stride + c, d);
  for (int i = 0; i < 8; ++i) geglu_bwd_elem(x[i], u[i], d[i], g_up[i], g_gate[i]);
  Vec16<uint16_t>::store(grad_up + r * grad_stride + c, g_up);
  Vec16<uint16_t>::store(grad_gate + r * grad_stride + c, g_gate);
}

template <typename T>
__global__ void k_silu_bwd(const T* x, const T* grad_out, T* grad_in, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const float v = load_f32(x[i]);
  const float sigmoid = 1.0f / (1.0f + std::exp(-v));
  grad_in[i] = store_as<T>(load_f32(grad_out[i]) * sigmoid * (1.0f + v * (1.0f - sigmoid)));
}

// dx_d = dy_d cos_d + (d < half ? dy_{d+half} sin_{d+half} : -dy_{d-half} sin_{d-half})
__global__ void k_rope_bwd(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                           int64_t heads, int64_t head_dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const float direct = bf16_load(grad_out[i]) * bf16_load(cos[t + d]);
  const float rotated = d < half ? bf16_load(grad_out[i + half]) * bf16_load(sin[t + d + half])
                                 : -bf16_load(grad_out[i - half]) * bf16_load(sin[t + d - half]);
  grad_in[i] = bf16_store(direct + rotated);
}

__global__ void k_rope_bwd_vec(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                               int64_t heads, int64_t head_dim, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t i = j * 8;
  const int64_t d = i % head_dim;
  const int64_t l = (i / (head_dim * heads)) % len;
  const int64_t b = i / (head_dim * heads * len);
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const bool low = d < half;
  float g[8], gr[8], c[8], s[8];
  Vec16<uint16_t>::load(grad_out + i, g);
  Vec16<uint16_t>::load(grad_out + (low ? i + half : i - half), gr);
  Vec16<uint16_t>::load(cos + t + d, c);
  Vec16<uint16_t>::load(sin + t + (low ? d + half : d - half), s);
  for (int k = 0; k < 8; ++k) {
    const float direct = g[k] * c[k];
    const float rotated = low ? gr[k] * s[k] : -gr[k] * s[k];
    g[k] = direct + rotated;
  }
  Vec16<uint16_t>::store(grad_in + i, g);
}

// k_rope_bwd_vec over `count` tokens of every sample of a [batch, in_len] layout from token in_first (the table rows of
// those tokens), written to tokens out_first.. of a [batch, out_len] layout: the same loads, products and sum per element.
__global__ void k_rope_bwd_rows_vec(const uint16_t* grad_out, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin,
                                    uint16_t* grad_in, int64_t out_len, int64_t out_first, int64_t count, int64_t heads, int64_t head_dim,
                                    int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per_token = heads * head_dim, per_sample = count * per_token;
  const int64_t b = (j * 8) / per_sample, within = (j * 8) % per_sample, l = within / per_token, e = within % per_token;
  const int64_t i = (b * in_len + in_first + l) * per_token + e, o = (b * out_len + out_first + l) * per_token + e;
  const int64_t d = e % head_dim;
  const int64_t half = head_dim / 2;
  const int64_t t = (b * in_len + in_first + l) * head_dim;
  const bool low = d < half;
  float g[8], gr[8], c[8], s[8];
  Vec16<uint16_t>::load(grad_out + i, g);
  Vec16<uint16_t>::load(grad_out + (low ? i + half : i - half), gr);
  Vec16<uint16_t>::load(cos + t + d, c);
  Vec16<uint16_t>::load(sin + t + (low ? d + half : d - half), s);
  for (int k = 0; k < 8; ++k) {
    const float direct = g[k] * c[k];
    const float rotated = low ? gr[k] * s[k] : -gr[k] * s[k];
    g[k] = direct + rotated;
  }
  Vec16<uint16_t>::store(grad_in + o, g);
}

// k_rope_bwd_vec over tokens [first, first + count) of every sample (the same loads, products and sum per element)
__global__ void k_rope_bwd_tokens_vec(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t len,
                                      int64_t heads, int64_t head_dim, int64_t first, int64_t count, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t per_token = heads * head_dim, per_sample = count * per_token;
  const int64_t b = (j * 8) / per_sample, within = (j * 8) % per_sample;
  const int64_t l = first + within / per_token;
  const int64_t i = (b * len + l) * per_token + within % per_token;
  const int64_t d = i % head_dim;
  const int64_t half = head_dim / 2;
  const int64_t t = (b * len + l) * head_dim;
  const bool low = d < half;
  float g[8], gr[8], c[8], s[8];
  Vec16<uint16_t>::load(grad_out + i, g);
  Vec16<uint16_t>::load(grad_out + (low ? i + half : i - half), gr);
  Vec16<uint16_t>::load(cos + t + d, c);
  Vec16<uint16_t>::load(sin + t + (low ? d + half : d - half), s);
  for (int k = 0; k < 8; ++k) {
    const float direct = g[k] * c[k];
    const float rotated = low ? gr[k] * s[k] : -gr[k] * s[k];
    g[k] = direct + rotated;
  }
  Vec16<uint16_t>::store(grad_in + i, g);
}

// d gate = sum over the sequence of (grad_out * y): the host forms the bf16 product tensor and reduces it, so each
// product rounds to bf16 before the sum (the sum accumulates in fp32 there; in double here, below bf16 resolution).
__global__ void k_gated_residual_bwd_gate(const uint16_t* grad_out, const uint16_t* y, uint16_t* grad_gate, int64_t len,
                                          int64_t dim, int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / dim, d = i % dim;
  double acc = 0.0;
  for (int64_t l = 0; l < len; ++l) {
    const int64_t e = (b * len + l) * dim + d;
    acc += bf16_load(bf16_store(bf16_load(grad_out[e]) * bf16_load(y[e])));
  }
  grad_gate[i] = bf16_store(static_cast<float>(acc));
}

__global__ void k_gated_residual_bwd_y(const uint16_t* grad_out, const uint16_t* gate, uint16_t* grad_y, int64_t len, int64_t dim,
                                       int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t b = i / (len * dim), d = i % dim;
  grad_y[i] = bf16_store(bf16_load(grad_out[i]) * bf16_load(gate[b * dim + d]));
}

// ---- GeGLU in the logistic form ------------------------------------------------------------------------------
constexpr float kGeluTwoBeta = 1.5957691216057308f;  // 2 sqrt(2 / pi)
constexpr float kGeluThreeKappa = 3.0f * kGeluKappa;

// 1 + exp(-2 beta x (1 + kappa x^2)): the denominator of the logistic, the exponent's inner sum as one fma.
__device__ __forceinline__ float gelu_logistic_denominator(float x) {
  const float inner = fma_ftz(mul_ftz(kGeluKappa, x), x, 1.0f);
  return add_ftz(1.0f, std::exp(mul_ftz(mul_ftz(-kGeluTwoBeta, x), inner)));
}

// gelu(x) * u with gelu(x) = x / (1 + exp(-2 beta x (1 + kappa x^2))), the tanh approximation written as a logistic:
// the quotient by the approximate division, the product not rounded to bf16 before it is multiplied (one rounding, at
// the store).
__device__ __forceinline__ float geglu_logistic_elem(float x, float u) { return mul_ftz(div_full_ftz(x, gelu_logistic_denominator(x)), u); }

// grad_up = d * gelu(x), the forward's gelu; grad_gate = (d * u) * gelu'(x) with
// gelu'(x) = s + (x s (1 - s)) * 2 beta (1 + 3 kappa x^2), s = 1 / (1 + e) the logistic of the forward's exponent.
// Every product and sum is rounded on its own where it is not written as an fma; each gradient is rounded to bf16 once.
__device__ __forceinline__ void geglu_logistic_bwd_elem(float x, float u, float d, float& g_up, float& g_gate) {
  const float den = gelu_logistic_denominator(x);
  g_up = __fmul_rn(d, div_full_ftz(x, den));
  const float s = __fdiv_rn(1.0f, den);
  const float slope = __fmul_rn(kGeluTwoBeta, std::fma(__fmul_rn(kGeluThreeKappa, x), x, 1.0f));
  const float derivative = std::fma(__fmul_rn(__fmul_rn(x, s), __fsub_rn(1.0f, s)), slope, s);
  g_gate = __fmul_rn(__fmul_rn(d, u), derivative);
}

// Rows of `width` elements with their own strides; the packed form is one row.
__global__ void k_geglu_logistic_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t width,
                                      int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  out[r * out_stride + c] = bf16_store(geglu_logistic_elem(bf16_load(gate[at]), bf16_load(up[at])));
}

__global__ void k_geglu_logistic_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride,
                                          int64_t vec_width, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  for (int i = 0; i < 8; ++i) x[i] = geglu_logistic_elem(x[i], u[i]);
  Vec16<uint16_t>::store(out + r * out_stride + c, x);
}

__global__ void k_geglu_logistic_bwd_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                          int64_t grad_out_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t width,
                                          int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  // every input is read before an output is written: grad_up may be `up`, grad_gate may be `gate` or `grad_out`
  float g_up, g_gate;
  geglu_logistic_bwd_elem(bf16_load(gate[at]), bf16_load(up[at]), bf16_load(grad_out[r * grad_out_stride + c]), g_up, g_gate);
  grad_up[r * grad_stride + c] = bf16_store(g_up);
  grad_gate[r * grad_stride + c] = bf16_store(g_gate);
}

__global__ void k_geglu_logistic_bwd_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                              int64_t grad_out_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t vec_width,
                                              int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8], d[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  Vec16<uint16_t>::load(grad_out + r * grad_out_stride + c, d);
  for (int i = 0; i < 8; ++i) geglu_logistic_bwd_elem(x[i], u[i], d[i], g_up[i], g_gate[i]);
  Vec16<uint16_t>::store(grad_up + r * grad_stride + c, g_up);
  Vec16<uint16_t>::store(grad_gate + r * grad_stride + c, g_gate);
}

// ---- GeGLU backward writing the product ------------------------------------------------------------
// One pass over gate, up and grad_out (the product's gradient) that writes the product, as the forward writes it, and
// both gradients: per element the device functions of the forward and backward kernels of the form, so the same
// instructions and rounding points, each output rounded to bf16 once at its store.
struct GegluTanhForm {
  __device__ static float product(float x, float u) { return geglu_elem(x, u); }
  __device__ static void gradients(float x, float u, float d, float& g_up, float& g_gate) { geglu_bwd_elem(x, u, d, g_up, g_gate); }
};

struct GegluLogisticForm {
  __device__ static float product(float x, float u) { return geglu_logistic_elem(x, u); }
  __device__ static void gradients(float x, float u, float d, float& g_up, float& g_gate) { geglu_logistic_bwd_elem(x, u, d, g_up, g_gate); }
};

// Every input of an element is read before its outputs are written: grad_up may be `up`, grad_gate may be `gate`; prod
// is its own tensor.
template <typename Form>
__global__ void k_geglu_bwd_product_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                         uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t width,
                                         int64_t n) {
  const int64_t i = FRT_INDEX();
  if (i >= n) return;
  const int64_t r = i / width, c = i % width, at = r * in_stride + c;
  const float x = bf16_load(gate[at]), u = bf16_load(up[at]), d = bf16_load(grad_out[r * grad_out_stride + c]);
  float g_up, g_gate;
  const float p = Form::product(x, u);
  Form::gradients(x, u, d, g_up, g_gate);
  prod[r * prod_stride + c] = bf16_store(p);
  grad_up[r * grad_stride + c] = bf16_store(g_up);
  grad_gate[r * grad_stride + c] = bf16_store(g_gate);
}

template <typename Form>
__global__ void k_geglu_bwd_product_rows_vec(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                             int64_t grad_out_stride, uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate,
                                             int64_t grad_stride, int64_t vec_width, int64_t vectors) {
  const int64_t j = FRT_INDEX();
  if (j >= vectors) return;
  const int64_t r = j / vec_width, c = (j % vec_width) * 8, at = r * in_stride + c;
  float x[8], u[8], d[8], p[8], g_up[8], g_gate[8];
  Vec16<uint16_t>::load(gate + at, x);
  Vec16<uint16_t>::load(up + at, u);
  Vec16<uint16_t>::load(grad_out + r * grad_out_stride + c, d);
  for (int i = 0; i < 8; ++i) {
    p[i] = Form::product(x[i], u[i]);
    Form::gradients(x[i], u[i], d[i], g_up[i], g_gate[i]);
  }
  Vec16<uint16_t>::store(prod + r * prod_stride + c, p);
  Vec16<uint16_t>::store(grad_up + r * grad_stride + c, g_up);
  Vec16<uint16_t>::store(grad_gate + r * grad_stride + c, g_gate);
}

template <typename Form>
void geglu_backward_product_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                 uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows,
                                 int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && grad_out_stride % 8 == 0 && prod_stride % 8 == 0 && grad_stride % 8 == 0 && aligned_to(gate, 16) &&
      aligned_to(up, 16) && aligned_to(grad_out, 16) && aligned_to(prod, 16) && aligned_to(grad_up, 16) && aligned_to(grad_gate, 16)) {
    FRT_LAUNCH(k_geglu_bwd_product_rows_vec<Form>, rows * (width / 8), gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up,
               grad_gate, grad_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_bwd_product_rows<Form>, rows * width, gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up, grad_gate,
               grad_stride, width);
  }
}

}  // namespace

void geglu_backward_with_product_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                           int64_t grad_out_stride, uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate,
                                           int64_t grad_stride, int64_t rows, int64_t width) {
  geglu_backward_product_rows<GegluTanhForm>(gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up, grad_gate, grad_stride, rows,
                                             width);
}

void geglu_logistic_backward_with_product_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out,
                                                    int64_t grad_out_stride, uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate,
                                                    int64_t grad_stride, int64_t rows, int64_t width) {
  geglu_backward_product_rows<GegluLogisticForm>(gate, up, in_stride, grad_out, grad_out_stride, prod, prod_stride, grad_up, grad_gate, grad_stride,
                                                 rows, width);
}

void gelu_tanh_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  if (n % 8 == 0 && aligned_to(x, 16) && aligned_to(grad_out, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_gelu_tanh_bwd_vec, n / 8, x, grad_out, grad_in);
    return;
  }
  FRT_LAUNCH(k_gelu_tanh_bwd, n, x, grad_out, grad_in);
}

void gelu_tanh_backward_with_act_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* act, uint16_t* grad_in, int64_t n) {
  if (vectorizable<uint16_t>(n, x, grad_out, act, grad_in)) {
    FRT_LAUNCH(k_gelu_tanh_bwd_act_vec, n / 8, x, grad_out, act, grad_in);
    return;
  }
  FRT_LAUNCH(k_gelu_tanh_bwd_act, n, x, grad_out, act, grad_in);
}

void geglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  if (vectorizable<uint16_t>(n, gate, up, out)) {
    FRT_LAUNCH(k_geglu_vec, n / 8, gate, up, out);
  } else {
    FRT_LAUNCH(k_geglu, n, gate, up, out);
  }
}

void geglu_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows, int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && out_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_geglu_rows_vec, rows * (width / 8), gate, up, in_stride, out, out_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_rows, rows * width, gate, up, in_stride, out, out_stride, width);
  }
}

void geglu_backward_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                              uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && grad_out_stride % 8 == 0 && grad_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) &&
      aligned_to(grad_out, 16) && aligned_to(grad_up, 16) && aligned_to(grad_gate, 16)) {
    FRT_LAUNCH(k_geglu_bwd_rows_vec, rows * (width / 8), gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_bwd_rows, rows * width, gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, width);
  }
}

void geglu_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                         int64_t n) {
  if (vectorizable<uint16_t>(n, gate, up, grad_out, grad_up, grad_gate)) {
    FRT_LAUNCH(k_geglu_bwd_vec, n / 8, gate, up, grad_out, grad_up, grad_gate);
  } else {
    FRT_LAUNCH(k_geglu_bwd, n, gate, up, grad_out, grad_up, grad_gate);
  }
}

void geglu_logistic_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows,
                              int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && out_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) && aligned_to(out, 16)) {
    FRT_LAUNCH(k_geglu_logistic_rows_vec, rows * (width / 8), gate, up, in_stride, out, out_stride, width / 8);
  } else {
    FRT_LAUNCH(k_geglu_logistic_rows, rows * width, gate, up, in_stride, out, out_stride, width);
  }
}

void geglu_logistic_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) { geglu_logistic_rows_bf16(gate, up, n, out, n, 1, n); }

void geglu_logistic_backward_rows_bf16(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                       uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width) {
  if (width % 8 == 0 && in_stride % 8 == 0 && grad_out_stride % 8 == 0 && grad_stride % 8 == 0 && aligned_to(gate, 16) && aligned_to(up, 16) &&
      aligned_to(grad_out, 16) && aligned_to(grad_up, 16) && aligned_to(grad_gate, 16)) {
    FRT_LAUNCH(k_geglu_logistic_bwd_rows_vec, rows * (width / 8), gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride,
               width / 8);
  } else {
    FRT_LAUNCH(k_geglu_logistic_bwd_rows, rows * width, gate, up, in_stride, grad_out, grad_out_stride, grad_up, grad_gate, grad_stride, width);
  }
}

void geglu_logistic_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate,
                                  int64_t n) {
  geglu_logistic_backward_rows_bf16(gate, up, n, grad_out, n, grad_up, grad_gate, n, 1, n);
}

void silu_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  FRT_LAUNCH(k_silu_bwd<uint16_t>, n, x, grad_out, grad_in);
}

void silu_backward_f32(const float* x, const float* grad_out, float* grad_in, int64_t n) {
  FRT_LAUNCH(k_silu_bwd<float>, n, x, grad_out, grad_in);
}

void rope_backward_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch,
                        int64_t len, int64_t heads, int64_t head_dim) {
  if (head_dim % 16 == 0 && aligned_to(grad_out, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_rope_bwd_vec, batch * len * heads * head_dim / 8, grad_out, cos, sin, grad_in, len, heads, head_dim);
    return;
  }
  FRT_LAUNCH(k_rope_bwd, batch * len * heads * head_dim, grad_out, cos, sin, grad_in, len, heads, head_dim);
}

bool rope_backward_rows_bf16(const uint16_t* grad_out, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in,
                             int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t head_dim) {
  if (in_first < 0 || out_first < 0 || in_first + count > in_len || out_first + count > out_len) {
    throw std::runtime_error("rope_backward_rows_bf16: tokens outside the layouts");
  }
  if (!(head_dim % 16 == 0 && aligned_to(grad_out, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(grad_in, 16))) return false;
  FRT_LAUNCH(k_rope_bwd_rows_vec, batch * count * heads * head_dim / 8, grad_out, in_len, in_first, cos, sin, grad_in, out_len, out_first, count, heads,
             head_dim);
  return true;
}

void rope_backward_tokens_bf16(const uint16_t* grad_out, const uint16_t* cos, const uint16_t* sin, uint16_t* grad_in, int64_t batch, int64_t len,
                               int64_t heads, int64_t head_dim, int64_t first, int64_t count) {
  if (first < 0 || count < 0 || first + count > len) throw std::runtime_error("rope_backward_tokens_bf16: tokens outside the sequence");
  if (head_dim % 16 == 0 && aligned_to(grad_out, 16) && aligned_to(cos, 16) && aligned_to(sin, 16) && aligned_to(grad_in, 16)) {
    FRT_LAUNCH(k_rope_bwd_tokens_vec, batch * count * heads * head_dim / 8, grad_out, cos, sin, grad_in, len, heads, head_dim, first, count);
    return;
  }
  rope_backward_bf16(grad_out, cos, sin, grad_in, batch, len, heads, head_dim);  // every token: the ones asked for among them
}

void gated_residual_backward_bf16(const uint16_t* grad_out, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y,
                                  uint16_t* grad_gate, int64_t batch, int64_t len, int64_t dim) {
  // gate first: grad_y may alias grad_out
  FRT_LAUNCH(k_gated_residual_bwd_gate, batch * dim, grad_out, y, grad_gate, len, dim);
  FRT_LAUNCH(k_gated_residual_bwd_y, batch * len * dim, grad_out, gate, grad_y, len, dim);
}
}  // namespace flashrt_train::kernels
