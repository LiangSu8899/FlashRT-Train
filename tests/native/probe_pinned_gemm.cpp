// Which one algorithm should a linear be pinned to, when its calls are a few rows most of the time and a few hundred
// some of the time?
// A decoder's linears run at 1..tens of rows (decode, verify, a few sessions) and at hundreds (a turn's observation).
// Pinned to one algorithm, every row count computes a row the same way; which algorithm decides what the few-row calls
// cost. For each shape this probe collects candidates (cuBLASLt's ranked choices at a range of reference row counts),
// and for each candidate reports
//   runs      whether it accepts every row count of the list (a candidate that does not is a special case)
//   exact     whether a row computed alone, and inside every other row count, is the same codes
//   ms        the median time at each row count, over weights that do not fit the cache (copies in rotation)
// next to cuBLASLt's own first choice at each row count (what an engine that does not pin pays) and the time a pass
// over the weights takes at the device's copy rate.
// Usage: probe_pinned_gemm [shape ...]      a shape is in:out or in:out:f32 (fp32 output over bf16 operands)
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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
  Call(int64_t in, int64_t out, int64_t n, bool wide) {
    ok(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)), "transa");
    ok(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)), "transb");
    ok(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, in, out, in), "w");
    ok(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, in, n, in), "x");
    ok(cublasLtMatrixLayoutCreate(&y, wide ? CUDA_R_32F : CUDA_R_16BF, out, n, out), "y");
  }
  Call(const Call&) = delete;
  ~Call() {
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatrixLayoutDestroy(w);
    cublasLtMatrixLayoutDestroy(x);
    cublasLtMatrixLayoutDestroy(y);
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
  std::vector<cublasLtMatmulAlgo_t> ranked(const Call& c, int want) {
    cublasLtMatmulPreferenceOpaque_t* pref = nullptr;
    ok(cublasLtMatmulPreferenceCreate(&pref), "pref");
    const size_t ws = workspace.nbytes();
    ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "ws");
    std::vector<cublasLtMatmulHeuristicResult_t> r(static_cast<size_t>(want));
    int found = 0;
    const cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(handle, c.desc, c.w, c.x, c.y, c.y, pref, want, r.data(), &found);
    cublasLtMatmulPreferenceDestroy(pref);
    std::vector<cublasLtMatmulAlgo_t> out;
    if (s != CUBLAS_STATUS_SUCCESS) return out;
    for (int i = 0; i < found; ++i)
      if (r[static_cast<size_t>(i)].state == CUBLAS_STATUS_SUCCESS) out.push_back(r[static_cast<size_t>(i)].algo);
    return out;
  }
  bool accepts(const Call& c, const cublasLtMatmulAlgo_t& algo) {
    cublasLtMatmulHeuristicResult_t r{};
    return cublasLtMatmulAlgoCheck(handle, c.desc, c.w, c.x, c.y, c.y, &algo, &r) == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= workspace.nbytes();
  }
  bool launch(const Call& c, const cublasLtMatmulAlgo_t& algo, const void* w, const void* x, void* y) {
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(handle, c.desc, &alpha, w, c.w, x, c.x, &beta, y, c.y, y, c.y, &algo, workspace.data(), workspace.nbytes(), stream) ==
           CUBLAS_STATUS_SUCCESS;
  }
  // The median time in milliseconds of a launch, each over the next copy of the weights; negative if it does not run.
  float time(const Call& c, const cublasLtMatmulAlgo_t& algo, const std::vector<const void*>& weights, const void* x, void* y) {
    static size_t turn = 0;
    if (!launch(c, algo, weights[turn++ % weights.size()], x, y)) return -1.0f;
    std::vector<float> ms(9);
    for (float& m : ms) {
      const void* w = weights[turn++ % weights.size()];
      cudaEventRecord(e0, stream);
      launch(c, algo, w, x, y);
      cudaEventRecord(e1, stream);
      cudaEventSynchronize(e1);
      cudaEventElapsedTime(&m, e0, e1);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
  }
};

struct Shape {
  int64_t in = 0, out = 0;
  bool wide = false;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    std::vector<Shape> shapes;
    for (int i = 1; i < argc; ++i) {
      Shape s;
      char tail[8] = "";
      long long in = 0, out = 0;
      if (std::sscanf(argv[i], "%lld:%lld:%7s", &in, &out, tail) < 2) throw std::runtime_error(std::string("a shape is in:out or in:out:f32, not ") + argv[i]);
      s.in = in;
      s.out = out;
      s.wide = std::strcmp(tail, "f32") == 0;
      shapes.push_back(s);
    }
    if (shapes.empty()) shapes = {{5120, 17408, false}, {17408, 5120, false}, {5120, 10240, false}, {5120, 6144, false}, {6144, 5120, false},
                                  {5120, 1024, false},  {5120, 48, false}};
    const std::vector<int64_t> reference = {1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 2048};
    const std::vector<int64_t> counts = {1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 28, 32, 42, 64, 128, 256};
    const std::vector<int64_t> timed = {1, 4, 7, 24, 42, 256};
    const int64_t most = 256;
    Ctx ctx;
    std::mt19937 rng(11);
    // the device's copy rate, for the time of one pass over a weight
    double copy_gbps = 0.0;
    {
      const size_t n = size_t(1) << 30;
      DeviceBuffer a(n), b(n);
      cudaMemset(a.data(), 1, n);
      cudaMemcpy(b.data(), a.data(), n, cudaMemcpyDeviceToDevice);
      cudaDeviceSynchronize();
      std::vector<float> ms(5);
      for (float& m : ms) {
        cudaEventRecord(ctx.e0, ctx.stream);
        cudaMemcpyAsync(b.data(), a.data(), n, cudaMemcpyDeviceToDevice, ctx.stream);
        cudaEventRecord(ctx.e1, ctx.stream);
        cudaEventSynchronize(ctx.e1);
        cudaEventElapsedTime(&m, ctx.e0, ctx.e1);
      }
      std::sort(ms.begin(), ms.end());
      copy_gbps = static_cast<double>(n) / 1e9 / (ms[2] * 1e-3);
      std::printf("device copy of 1 GiB: %.2f ms (%.0f GB/s read and as much written)\n", ms[2], copy_gbps);
    }
    for (const Shape& s : shapes) {
      const size_t weight_bytes = static_cast<size_t>(s.in * s.out) * 2;
      const size_t copies = std::max<size_t>(2, (size_t(512) << 20) / weight_bytes + 1);  // rotation of at least 512 MiB
      std::vector<DeviceBuffer> weight_buffers;
      std::vector<const void*> weights;
      {
        std::vector<uint16_t> host(static_cast<size_t>(s.in * s.out));
        std::normal_distribution<float> normal(0.0f, 0.02f);
        // one random block repeated with a shift: random codes without drawing a quarter of a billion normals
        std::vector<uint16_t> block(1 << 16);
        for (auto& v : block) v = f32_to_bf16(normal(rng));
        for (size_t i = 0; i < host.size(); ++i) host[i] = block[(i * 2654435761u >> 7) & 0xffff];
        for (size_t c = 0; c < copies; ++c) {
          weight_buffers.emplace_back(weight_bytes);
          cudaMemcpy(weight_buffers.back().data(), host.data(), weight_bytes, cudaMemcpyHostToDevice);
          weights.push_back(weight_buffers.back().data());
        }
      }
      std::vector<uint16_t> x_host(static_cast<size_t>(most * s.in));
      {
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (auto& v : x_host) v = f32_to_bf16(normal(rng));
      }
      DeviceBuffer x(x_host.size() * 2), y(static_cast<size_t>(most * s.out) * 4), x_one(static_cast<size_t>(most * s.in) * 2);
      cudaMemcpy(x.data(), x_host.data(), x_host.size() * 2, cudaMemcpyHostToDevice);
      const size_t elem = s.wide ? 4 : 2;
      std::printf("\n== %lld -> %lld%s  (weight %.1f MB, a pass at the copy rate %.3f ms, %zu copies in rotation)\n", static_cast<long long>(s.in),
                  static_cast<long long>(s.out), s.wide ? " fp32 out" : "", weight_bytes / 1e6, weight_bytes / 1e9 / copy_gbps * 1e3, copies);
      // candidates: the ranked choices at each reference row count, by description
      std::map<std::string, cublasLtMatmulAlgo_t> candidates;
      std::map<std::string, std::string> from;
      std::vector<std::string> order;
      for (int64_t r : reference) {
        const Call c(s.in, s.out, r, s.wide);
        const std::vector<cublasLtMatmulAlgo_t> ranked = ctx.ranked(c, 6);
        for (size_t i = 0; i < ranked.size(); ++i) {
          const std::string d = describe(ranked[i]);
          if (!candidates.count(d)) {
            candidates[d] = ranked[i];
            order.push_back(d);
          }
          if (from[d].size() < 40) from[d] += (from[d].empty() ? "" : " ") + std::to_string(r) + "#" + std::to_string(i);
        }
      }
      // the unpinned engine: its own first choice at each timed row count
      std::printf("%-30s %5s %5s", "own first choice per row count", "", "");
      for (int64_t n : timed) {
        const Call c(s.in, s.out, n, s.wide);
        const std::vector<cublasLtMatmulAlgo_t> ranked = ctx.ranked(c, 1);
        std::printf(" %7.3f", ranked.empty() ? -1.0f : ctx.time(c, ranked[0], weights, x.data(), y.data()));
      }
      std::printf("\n%-30s %5s %5s", "candidate", "runs", "exact");
      for (int64_t n : timed) std::printf(" %5lldr ", static_cast<long long>(n));
      std::printf("  ranked at (rows#rank)\n");
      for (const std::string& d : order) {
        const cublasLtMatmulAlgo_t& algo = candidates[d];
        bool runs = true;
        for (int64_t n : counts) {
          const Call c(s.in, s.out, n, s.wide);
          runs = runs && ctx.accepts(c, algo);
        }
        std::string exact = "-";
        if (runs) {
          // the rows at the largest count are the reference; every other count computes a prefix of them, and one row
          // alone is computed from each of a few positions
          std::vector<uint8_t> ref(static_cast<size_t>(most * s.out) * elem), got(ref.size());
          const Call c(s.in, s.out, most, s.wide);
          bool launched = ctx.launch(c, algo, weights[0], x.data(), y.data());
          cudaMemcpy(ref.data(), y.data(), ref.size(), cudaMemcpyDeviceToHost);
          size_t differ = 0;
          for (int64_t n : counts) {
            if (n == most) continue;
            const Call cn(s.in, s.out, n, s.wide);
            launched = launched && ctx.launch(cn, algo, weights[0], x.data(), y.data());
            cudaMemcpy(got.data(), y.data(), static_cast<size_t>(n * s.out) * elem, cudaMemcpyDeviceToHost);
            differ += std::memcmp(got.data(), ref.data(), static_cast<size_t>(n * s.out) * elem) != 0;
          }
          for (int64_t row : {int64_t(1), int64_t(5), int64_t(17), int64_t(100), most - 1}) {
            const Call c1(s.in, s.out, 1, s.wide);
            launched = launched && ctx.launch(c1, algo, weights[0], static_cast<const uint16_t*>(x.data()) + row * s.in, y.data());
            cudaMemcpy(got.data(), y.data(), static_cast<size_t>(s.out) * elem, cudaMemcpyDeviceToHost);
            differ += std::memcmp(got.data(), ref.data() + static_cast<size_t>(row * s.out) * elem, static_cast<size_t>(s.out) * elem) != 0;
          }
          exact = !launched ? "fail" : differ == 0 ? "yes" : "NO";
        }
        std::printf("%-30s %5s %5s", d.c_str(), runs ? "all" : "some", exact.c_str());
        for (int64_t n : timed) {
          const Call c(s.in, s.out, n, s.wide);
          if (ctx.accepts(c, algo)) {
            std::printf(" %7.3f", ctx.time(c, algo, weights, x.data(), y.data()));
          } else {
            std::printf(" %7s", "-");
          }
        }
        std::printf("   %s\n", from[d].c_str());
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
