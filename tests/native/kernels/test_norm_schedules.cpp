// The normalizations' and the reductions' speed settings (native/targets/<target>/target.h): each schedule of the
// kernels against a host evaluation of the stated arithmetic, bit for bit, under whatever values the environment sets
// (FRT_TRAIN_COL_COMBINE). Run it once per value: every run must pass, so every schedule gives the same bits. Each
// check has a control, a host evaluation of a neighbouring arithmetic (another order of the sums), which must differ
// from the kernel's result.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

int failures = 0;
std::mt19937 rng(23);

float L(uint16_t v) { return bf16_to_f32(v); }

std::vector<uint16_t> random_bf16(size_t n, float scale) {
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16(normal(rng));
  return out;
}

struct Dev {
  DeviceBuffer buf;
  explicit Dev(size_t bytes) : buf(bytes > 0 ? bytes : 1) {}
  template <typename T>
  T* as() { return static_cast<T*>(buf.data()); }
};

template <typename T>
Dev upload(const std::vector<T>& host) {
  Dev d(host.size() * sizeof(T));
  copy_host_to_device(d.buf.data(), host.data(), host.size() * sizeof(T));
  return d;
}

template <typename T>
std::vector<T> download(Dev& d, size_t count) {
  std::vector<T> host(count);
  copy_device_to_host(host.data(), d.buf.data(), count * sizeof(T));
  return host;
}

template <typename T>
size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}

// The kernel's result equals the stated arithmetic, and differs from the control's.
template <typename T>
void expect(const std::string& what, const std::vector<T>& got, const std::vector<T>& ref, const std::vector<T>& control) {
  const size_t bad = differing(got, ref), moved = differing(got, control);
  const bool ok = bad == 0 && moved > 0;
  std::printf("[%s] %-58s %zu of %zu differ (control: %zu differ%s)\n", ok ? "PASS" : "FAIL", what.c_str(), bad, got.size(), moved,
              moved ? "" : ", the check cannot tell");
  if (!ok) ++failures;
}

// fp32 sums over chunks of kReduceChunk terms in order, the chunks' partials summed in chunk order; `reversed` sums the
// partials from the last chunk (the control).
template <typename F>
float chunked(int64_t n, F term, bool reversed = false) {
  const int64_t chunks = (n + kernels::kReduceChunk - 1) / kernels::kReduceChunk;
  std::vector<float> parts(chunks);
  for (int64_t c = 0; c < chunks; ++c) {
    float acc = 0.0f;
    for (int64_t i = c * kernels::kReduceChunk; i < std::min(n, (c + 1) * kernels::kReduceChunk); ++i) acc = term(i, acc);
    parts[c] = acc;
  }
  float total = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) total += parts[reversed ? chunks - 1 - c : c];
  return total;
}

// ---- column reductions: the chunk partials combined in chunk order ----
// fp32 outputs (the parameters' gradients of an fp32 master copy), so an order's last bit shows.
std::vector<float> to_f32(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = L(v[i]);
  return out;
}

void test_column_sums(int64_t rows, int64_t cols) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> g(rows * cols), acc0(cols);
  for (auto& v : g) v = normal(rng);
  for (auto& v : acc0) v = normal(rng);
  Dev dg = upload(g), dacc = upload(acc0);
  kernels::sum_rows_accumulate(DTensor{dg.as<float>(), {rows, cols}, DType::F32}, DTensor{dacc.as<float>(), {cols}, DType::F32}, rows, cols);
  std::vector<float> ref(cols), control(cols);
  for (int64_t d = 0; d < cols; ++d) {
    const auto term = [&](int64_t r, float acc) { return acc + g[r * cols + d]; };
    ref[d] = acc0[d] + chunked(rows, term);
    control[d] = acc0[d] + chunked(rows, term, true);
  }
  expect("sum_rows_accumulate rows=" + std::to_string(rows) + " cols=" + std::to_string(cols), download<float>(dacc, cols), ref, control);
}

// The RMS norm's weight gradient (one output a column) and LayerNorm's weight and bias gradients (two).
void test_norm_weight_grads(int64_t rows, int64_t dim) {
  const auto xb = random_bf16(rows * dim, 2.0f), dyb = random_bf16(rows * dim, 0.3f);
  const auto x = to_f32(xb), w = to_f32(random_bf16(dim, 0.5f)), dy = to_f32(dyb);
  std::vector<float> mean(rows), inv(rows);
  for (int64_t r = 0; r < rows; ++r) {
    mean[r] = 0.01f * static_cast<float>(r % 7);
    inv[r] = 0.5f + 0.001f * static_cast<float>(r % 13);
  }
  Dev dxb = upload(xb), ddyb = upload(dyb), dx = upload(x), dw = upload(w), ddy = upload(dy), dmean = upload(mean), dinv = upload(inv);
  Dev dgxb(rows * dim * 2), dgx(rows * dim * 4), dgw(dim * 4), dgb(dim * 4), dgr(dim * 4);
  const std::string shape = " rows=" + std::to_string(rows) + " dim=" + std::to_string(dim);

  kernels::rms_norm_backward_bf16(dxb.as<uint16_t>(), dinv.as<float>(), DTensor{dw.as<float>(), {dim}, DType::F32}, ddyb.as<uint16_t>(),
                                  dgxb.as<uint16_t>(), DTensor{dgr.as<float>(), {dim}, DType::F32}, rows, dim, false);
  std::vector<float> gr(dim), gr_c(dim);
  for (int64_t d = 0; d < dim; ++d) {
    const auto term = [&](int64_t r, float acc) { return std::fma(dy[r * dim + d], x[r * dim + d] * inv[r], acc); };
    gr[d] = chunked(rows, term);
    gr_c[d] = chunked(rows, term, true);
  }
  expect("rms_norm_backward dw (f32)" + shape, download<float>(dgr, dim), gr, gr_c);

  kernels::layer_norm_backward_f32(dx.as<float>(), dmean.as<float>(), dinv.as<float>(), dw.as<float>(), ddy.as<float>(), dgx.as<float>(),
                                   dgw.as<float>(), dgb.as<float>(), rows, dim, false);
  std::vector<float> gw(dim), gb(dim), gw_c(dim), gb_c(dim);
  for (int64_t d = 0; d < dim; ++d) {
    const auto dw_term = [&](int64_t r, float acc) { return std::fma(dy[r * dim + d], (x[r * dim + d] - mean[r]) * inv[r], acc); };
    const auto db_term = [&](int64_t r, float acc) { return acc + dy[r * dim + d]; };
    gw[d] = chunked(rows, dw_term);
    gb[d] = chunked(rows, db_term);
    gw_c[d] = chunked(rows, dw_term, true);
    gb_c[d] = chunked(rows, db_term, true);
  }
  expect("layer_norm_backward dw (f32)" + shape, download<float>(dgw, dim), gw, gw_c);
  expect("layer_norm_backward db (f32)" + shape, download<float>(dgb, dim), gb, gb_c);
}

}  // namespace

int main() {
  for (const char* v : {"FRT_TRAIN_COL_COMBINE"}) std::printf("%s=%s\n", v, std::getenv(v) ? std::getenv(v) : "(the target's)");
  test_column_sums(1024, 1152);
  test_column_sums(8200, 1000);  // three tiles of chunks, the last part of one; a last block of 8 columns
  test_column_sums(300, 37);
  test_norm_weight_grads(4500, 1152);
  test_norm_weight_grads(3000, 72);
  std::printf("%s\n", failures ? "FAILED" : "all passed");
  return failures ? 1 : 0;
}
