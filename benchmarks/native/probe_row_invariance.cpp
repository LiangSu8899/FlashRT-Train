// Does a row of a bf16 linear depend on how many other rows share its GEMM?
// A rollout computes a sample's rows in a GEMM of the rollout's width; a trainer recomputes them in a GEMM of its batch.
// The two are the same bits only if a row's fp32 accumulation order does not change with the row count. For every
// linear shape of the pi05 step this probe computes `unit` rows (one sample's rows) alone and inside GEMMs of 2..32
// units, three ways:
//   heuristic  each row count with cuBLASLt's own first choice for that shape (what the engine does by default)
//   unit-algo  every row count forced onto the algorithm the heuristic picks for one unit
//   wide-algo  every row count forced onto the algorithm the heuristic picks for the widest GEMM
// and counts the codes of the first unit that differ from the unit-alone result (heuristic, unit-algo) or from the
// widest GEMM's result (wide-algo); it also moves the unit to the last position of each GEMM (position independence).
// Times are the median of five launches (device events), so the cost of pinning is read next to the answer.
// The attention products (one batch element per sample and head) are read the same way against the batch count.
// Usage: probe_row_invariance [max_units=32]
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

void ok(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas status " + std::to_string(static_cast<int>(s)));
}

struct Call {  // y[n, out] = x[n, in] W[out, in]^T, row-major, as Blas::linear lays it out
  cublasLtMatmulDescOpaque_t* desc = nullptr;
  cublasLtMatrixLayoutOpaque_t *w = nullptr, *x = nullptr, *y = nullptr;
  Call(int64_t in, int64_t out, int64_t n) {
    ok(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)), "transa");
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)), "transb");
    ok(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, in, out, in), "w");
    ok(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, in, n, in), "x");
    ok(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, out, n, out), "y");
  }
  ~Call() {
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatrixLayoutDestroy(w);
    cublasLtMatrixLayoutDestroy(x);
    cublasLtMatrixLayoutDestroy(y);
  }
};

// Strided-batched C[e][m, n] = A[e][m, k] op(B[e]), row-major, as Blas::matmul lays it out (B transposed for Q K^T).
struct BatchedCall {
  cublasLtMatmulDescOpaque_t* desc = nullptr;
  cublasLtMatrixLayoutOpaque_t *first = nullptr, *second = nullptr, *out = nullptr;
  static cublasLtMatrixLayoutOpaque_t* layout(int64_t rows, int64_t cols, int64_t batch) {
    cublasLtMatrixLayoutOpaque_t* l = nullptr;
    ok(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, rows), "layout");
    const int count = static_cast<int>(batch);
    const int64_t stride = rows * cols;
    ok(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)), "batch count");
    ok(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)), "batch stride");
    return l;
  }
  // a: [m, k]; b: [n, k] when transpose_b (keys), else [k, n]
  BatchedCall(int64_t m, int64_t k, int64_t n, bool transpose_b, int64_t batch) {
    ok(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t opb = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, opn = CUBLAS_OP_N;
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opb, sizeof(opb)), "transa");
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opn, sizeof(opn)), "transb");
    first = transpose_b ? layout(k, n, batch) : layout(n, k, batch);  // B's column-major view
    second = layout(k, m, batch);                                     // A's column-major view
    out = layout(n, m, batch);
  }
  ~BatchedCall() {
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatrixLayoutDestroy(first);
    cublasLtMatrixLayoutDestroy(second);
    cublasLtMatrixLayoutDestroy(out);
  }
};

struct Ctx {
  cublasLtHandle_t handle = nullptr;
  DeviceBuffer workspace{64u << 20};
  cudaStream_t stream = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  Ctx() {
    ok(cublasLtCreate(&handle), "create");
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
  }
  cublasLtMatmulAlgo_t heuristic(const BatchedCall& c) {
    cublasLtMatmulPreferenceOpaque_t* pref = nullptr;
    ok(cublasLtMatmulPreferenceCreate(&pref), "pref");
    const size_t ws = workspace.nbytes();
    ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "ws");
    cublasLtMatmulHeuristicResult_t r{};
    int found = 0;
    ok(cublasLtMatmulAlgoGetHeuristic(handle, c.desc, c.first, c.second, c.out, c.out, pref, 1, &r, &found), "heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!found) throw std::runtime_error("no algorithm");
    return r.algo;
  }
  bool accepts(const BatchedCall& c, const cublasLtMatmulAlgo_t& algo) {
    cublasLtMatmulHeuristicResult_t r{};
    return cublasLtMatmulAlgoCheck(handle, c.desc, c.first, c.second, c.out, c.out, &algo, &r) == CUBLAS_STATUS_SUCCESS &&
           r.workspaceSize <= workspace.nbytes();
  }
  float run(const BatchedCall& c, const cublasLtMatmulAlgo_t& algo, const void* a, const void* b, void* out) {
    const float alpha = 1.0f, beta = 0.0f;
    ok(cublasLtMatmul(handle, c.desc, &alpha, b, c.first, a, c.second, &beta, out, c.out, out, c.out, &algo, workspace.data(), workspace.nbytes(),
                      stream), "batched matmul");
    std::vector<float> ms(5);
    for (float& m : ms) {
      cudaEventRecord(e0, stream);
      cublasLtMatmul(handle, c.desc, &alpha, b, c.first, a, c.second, &beta, out, c.out, out, c.out, &algo, workspace.data(), workspace.nbytes(), stream);
      cudaEventRecord(e1, stream);
      cudaEventSynchronize(e1);
      cudaEventElapsedTime(&m, e0, e1);
    }
    std::sort(ms.begin(), ms.end());
    return ms[2];
  }
  cublasLtMatmulAlgo_t heuristic(const Call& c) {
    cublasLtMatmulPreferenceOpaque_t* pref = nullptr;
    ok(cublasLtMatmulPreferenceCreate(&pref), "pref");
    const size_t ws = workspace.nbytes();
    ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "ws");
    cublasLtMatmulHeuristicResult_t r{};
    int found = 0;
    ok(cublasLtMatmulAlgoGetHeuristic(handle, c.desc, c.w, c.x, c.y, c.y, pref, 1, &r, &found), "heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!found) throw std::runtime_error("no algorithm");
    return r.algo;
  }
  bool accepts(const Call& c, const cublasLtMatmulAlgo_t& algo) {
    cublasLtMatmulHeuristicResult_t r{};
    return cublasLtMatmulAlgoCheck(handle, c.desc, c.w, c.x, c.y, c.y, &algo, &r) == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= workspace.nbytes();
  }
  // Runs the call; returns the median time of five launches in milliseconds (after one untimed launch).
  float run(const Call& c, const cublasLtMatmulAlgo_t& algo, const void* w, const void* x, void* y) {
    const float alpha = 1.0f, beta = 0.0f;
    ok(cublasLtMatmul(handle, c.desc, &alpha, w, c.w, x, c.x, &beta, y, c.y, y, c.y, &algo, workspace.data(), workspace.nbytes(), stream), "matmul");
    std::vector<float> ms(5);
    for (float& m : ms) {
      cudaEventRecord(e0, stream);
      cublasLtMatmul(handle, c.desc, &alpha, w, c.w, x, c.x, &beta, y, c.y, y, c.y, &algo, workspace.data(), workspace.nbytes(), stream);
      cudaEventRecord(e1, stream);
      cudaEventSynchronize(e1);
      cudaEventElapsedTime(&m, e0, e1);
    }
    std::sort(ms.begin(), ms.end());
    return ms[2];
  }
};

std::string describe(const cublasLtMatmulAlgo_t& algo) {
  int id = -1, tile = -1, stages = -1, splitk = -1, reduction = -1, swizzle = -1, custom = -1;
  size_t written = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof(reduction), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle, sizeof(swizzle), &written);
  cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof(custom), &written);
  char buf[96];
  std::snprintf(buf, sizeof(buf), "id%d/t%d/s%d/k%d/r%d/z%d/c%d", id, tile, stages, splitk, reduction, swizzle, custom);
  return buf;
}

std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng, float sigma) {
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f32_to_bf16(normal(rng));
  return v;
}

size_t differing(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
  return d;
}

struct Shape {
  const char* name;
  int64_t in, out, unit;
};

}  // namespace

int main(int argc, char** argv) {
  const int64_t max_units = argc > 1 ? std::atoll(argv[1]) : 32;
  const Shape shapes[] = {
      {"expert q/k/v   1024->2048", 1024, 2048, 51},  {"expert o       2048->1024", 2048, 1024, 51},
      {"expert gate/up 1024->4096", 1024, 4096, 51},  {"expert down    4096->1024", 4096, 1024, 51},
      {"vlm q/k/v/o    2048->2048", 2048, 2048, 968}, {"vlm gate/up    2048->16384", 2048, 16384, 968},
      {"vlm down       16384->2048", 16384, 2048, 968}, {"siglip q/k/v/o 1152->1152", 1152, 1152, 768},
      {"siglip fc1     1152->4304", 1152, 4304, 768}, {"siglip fc2     4304->1152", 4304, 1152, 768},
  };
  Ctx ctx;
  std::mt19937 rng(7);
  int variant = 0;
  for (const Shape& s : shapes) {
    std::vector<int64_t> counts;
    for (int64_t u = 1; u <= max_units; u *= 2) {
      if (u * s.unit * std::max(s.in, s.out) * 2 > (int64_t(6) << 30)) break;  // operand + output under 6 GiB each
      counts.push_back(u);
    }
    const int64_t widest = counts.back(), rows = widest * s.unit;
    const auto w_host = random_bf16(s.in * s.out, rng, 0.05f), x_host = random_bf16(rows * s.in, rng, 1.0f);
    DeviceBuffer w(w_host.size() * 2), x(x_host.size() * 2), x_last(x_host.size() * 2), y(rows * s.out * 2);
    copy_host_to_device(w.data(), w_host.data(), w.nbytes());
    copy_host_to_device(x.data(), x_host.data(), x.nbytes());
    const size_t unit_in = s.unit * s.in * 2, unit_out = s.unit * s.out * 2;
    auto first_unit = [&](int64_t at_unit) {  // the output rows of the unit sitting at position at_unit
      std::vector<uint16_t> h(unit_out / 2);
      copy_device_to_host(h.data(), static_cast<char*>(y.data()) + at_unit * unit_out, unit_out);
      return h;
    };
    Call unit_call(s.in, s.out, s.unit), wide_call(s.in, s.out, rows);
    const cublasLtMatmulAlgo_t unit_algo = ctx.heuristic(unit_call), wide_algo = ctx.heuristic(wide_call);
    ctx.run(unit_call, unit_algo, w.data(), x.data(), y.data());
    const auto ref_unit = first_unit(0);
    ctx.run(wide_call, wide_algo, w.data(), x.data(), y.data());
    const auto ref_wide = first_unit(0);
    std::printf("%s, unit %lld rows; unit algo %s, widest (%lld units) algo %s\n", s.name, static_cast<long long>(s.unit),
                describe(unit_algo).c_str(), static_cast<long long>(widest), describe(wide_algo).c_str());
    for (int64_t u : counts) {
      const int64_t n = u * s.unit;
      Call call(s.in, s.out, n);
      const cublasLtMatmulAlgo_t own = ctx.heuristic(call);
      // the unit moved to the last position of this GEMM, the other rows shifted up
      std::vector<uint16_t> moved(x_host.begin(), x_host.begin() + n * s.in);
      std::rotate(moved.begin(), moved.begin() + s.unit * s.in, moved.end());
      copy_host_to_device(x_last.data(), moved.data(), moved.size() * 2);
      (void)unit_in;
      struct Arm {
        const char* name;
        const cublasLtMatmulAlgo_t* algo;
        const std::vector<uint16_t>* ref;
      } arms[] = {{"heuristic", &own, &ref_unit}, {"unit-algo", &unit_algo, &ref_unit}, {"wide-algo", &wide_algo, &ref_wide}};
      std::printf("  %3lld units (%6lld rows):", static_cast<long long>(u), static_cast<long long>(n));
      for (const Arm& arm : arms) {
        if (!ctx.accepts(call, *arm.algo)) {
          std::printf("  %s n/a", arm.name);
          continue;
        }
        const float ms = ctx.run(call, *arm.algo, w.data(), x.data(), y.data());
        const size_t d_first = differing(first_unit(0), *arm.ref);
        ctx.run(call, *arm.algo, w.data(), x_last.data(), y.data());
        const size_t d_last = differing(first_unit(u - 1), *arm.ref);
        variant += d_first != 0 || d_last != 0;
        std::printf("  %s %s first %zu last %zu of %zu, %.3f ms%s", arm.name, d_first || d_last ? "DIFF" : "same", d_first, d_last, ref_unit.size(), ms,
                    arm.algo == &own ? (std::string(" [") + describe(own) + "]").c_str() : "");
      }
      std::printf("\n");
    }
  }
  // The attention products of a rollout: one batch element per (sample, head); a unit is one sample's eight heads.
  struct AttnShape {
    const char* name;
    int64_t m, k, n;
    bool transpose_b;
  };
  const int64_t H = 8, HD = 256, P = 968, S = 51, KA = P + S;
  const AttnShape attn[] = {
      {"suffix logits q k^T  51 x 256 x 1019", S, HD, KA, true},   {"suffix out    p v    51 x 1019 x 256", S, KA, HD, false},
      {"prefix logits q k^T  968 x 256 x 968", P, HD, P, true},    {"prefix out    p v    968 x 968 x 256", P, P, HD, false},
  };
  for (const AttnShape& s : attn) {
    std::vector<int64_t> counts;
    for (int64_t u = 1; u <= max_units; u *= 2) {
      if (u * H * std::max(s.m * s.k, std::max(s.k * s.n, s.m * s.n)) * 2 > (int64_t(6) << 30)) break;
      counts.push_back(u);
    }
    const int64_t widest = counts.back(), a_elem = s.m * s.k, b_elem = s.k * s.n, c_elem = s.m * s.n;
    const auto a_host = random_bf16(widest * H * a_elem, rng, 0.5f), b_host = random_bf16(widest * H * b_elem, rng, 0.5f);
    DeviceBuffer a(a_host.size() * 2), b(b_host.size() * 2), a_last(a_host.size() * 2), b_last(b_host.size() * 2), c(widest * H * c_elem * 2);
    copy_host_to_device(a.data(), a_host.data(), a.nbytes());
    copy_host_to_device(b.data(), b_host.data(), b.nbytes());
    const size_t unit_out = H * c_elem * 2;
    auto unit_at = [&](int64_t at_unit) {
      std::vector<uint16_t> h(unit_out / 2);
      copy_device_to_host(h.data(), static_cast<char*>(c.data()) + at_unit * unit_out, unit_out);
      return h;
    };
    BatchedCall unit_call(s.m, s.k, s.n, s.transpose_b, H), wide_call(s.m, s.k, s.n, s.transpose_b, widest * H);
    const cublasLtMatmulAlgo_t unit_algo = ctx.heuristic(unit_call), wide_algo = ctx.heuristic(wide_call);
    ctx.run(unit_call, unit_algo, a.data(), b.data(), c.data());
    const auto ref_unit = unit_at(0);
    ctx.run(wide_call, wide_algo, a.data(), b.data(), c.data());
    const auto ref_wide = unit_at(0);
    std::printf("%s, unit = one sample's %lld heads; unit algo %s, widest (%lld samples) algo %s\n", s.name, static_cast<long long>(H),
                describe(unit_algo).c_str(), static_cast<long long>(widest), describe(wide_algo).c_str());
    for (int64_t u : counts) {
      BatchedCall call(s.m, s.k, s.n, s.transpose_b, u * H);
      const cublasLtMatmulAlgo_t own = ctx.heuristic(call);
      std::vector<uint16_t> am(a_host.begin(), a_host.begin() + u * H * a_elem), bm(b_host.begin(), b_host.begin() + u * H * b_elem);
      std::rotate(am.begin(), am.begin() + H * a_elem, am.end());
      std::rotate(bm.begin(), bm.begin() + H * b_elem, bm.end());
      copy_host_to_device(a_last.data(), am.data(), am.size() * 2);
      copy_host_to_device(b_last.data(), bm.data(), bm.size() * 2);
      struct Arm {
        const char* name;
        const cublasLtMatmulAlgo_t* algo;
        const std::vector<uint16_t>* ref;
      } arms[] = {{"heuristic", &own, &ref_unit}, {"unit-algo", &unit_algo, &ref_unit}, {"wide-algo", &wide_algo, &ref_wide}};
      std::printf("  %3lld samples (batch %4lld):", static_cast<long long>(u), static_cast<long long>(u * H));
      for (const Arm& arm : arms) {
        if (!ctx.accepts(call, *arm.algo)) {
          std::printf("  %s n/a", arm.name);
          continue;
        }
        const float ms = ctx.run(call, *arm.algo, a.data(), b.data(), c.data());
        const size_t d_first = differing(unit_at(0), *arm.ref);
        ctx.run(call, *arm.algo, a_last.data(), b_last.data(), c.data());
        const size_t d_last = differing(unit_at(u - 1), *arm.ref);
        variant += d_first != 0 || d_last != 0;
        std::printf("  %s %s first %zu last %zu of %zu, %.3f ms%s", arm.name, d_first || d_last ? "DIFF" : "same", d_first, d_last, ref_unit.size(), ms,
                    arm.algo == &own ? (std::string(" [") + describe(own) + "]").c_str() : "");
      }
      std::printf("\n");
    }
  }
  std::printf("PROBE_ROW_INVARIANCE_DONE variant_cells %d\n", variant);
  return 0;
}
