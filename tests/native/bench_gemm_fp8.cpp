// cuBLASLt matmul time on the dominant training GEMMs (VLM MLP forward, dX and dW at a batch's row count) across
// precisions: bf16 with fp32 compute (the trainer's GEMMs, torch's autocast semantics), fp16 with fp16 and fp32 compute,
// fp32, and FP8 (E4M3 weights/activations, E5M2 gradients, per-tensor scales, bf16 output; quantization passes not
// included). Operands are random finite values: only kernel time is measured.
// Usage: bench_gemm_fp8 [rows=9216] [reps=7]
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

void check_lt(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s failed: cublas status %d\n", what, static_cast<int>(status));
    std::exit(1);
  }
}

size_t elem_bytes(cudaDataType t) { return t == CUDA_R_32F ? 4 : (t == CUDA_R_16BF || t == CUDA_R_16F) ? 2 : 1; }

// Random finite values of magnitude ~[0.5, 2) in the given type.
DeviceBuffer random_values(size_t count, cudaDataType type) {
  const size_t eb = elem_bytes(type);
  std::vector<uint8_t> host(count * eb);
  uint64_t s = 0x9e3779b97f4a7c15ull ^ (count * eb);
  const auto next = [&] {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  };
  for (size_t i = 0; i < count; ++i) {
    const uint64_t r = next();
    const float u = (static_cast<float>(r >> 40) / 16777216.0f) * 1.5f + 0.5f;
    const float v = (r & 1) ? -u : u;
    if (type == CUDA_R_32F) {
      std::memcpy(&host[i * 4], &v, 4);
    } else if (type == CUDA_R_16BF) {
      const uint16_t h = f32_to_bf16(v);
      std::memcpy(&host[i * 2], &h, 2);
    } else if (type == CUDA_R_16F) {
      const uint16_t h = static_cast<uint16_t>(((r & 1) << 15) | ((14 + ((r >> 1) & 1)) << 10) | ((r >> 2) & 0x3FF));
      std::memcpy(&host[i * 2], &h, 2);
    } else {
      host[i] = static_cast<uint8_t>((r >> 8) & 0xDF);  // no inf/NaN codes in E4M3 or E5M2
    }
  }
  DeviceBuffer buffer(host.size());
  copy_host_to_device(buffer.data(), host.data(), host.size());
  return buffer;
}

struct Variant {
  const char* name;
  cudaDataType a, b, out;
  cublasComputeType_t compute;
};

// Column-major D (m x n) = A (m x k) * B (k x n). Median milliseconds, or -1 when no algorithm is available.
double time_matmul(cublasLtHandle_t lt, const Variant& v, int64_t m, int64_t k, int64_t n, int reps, void* ws, size_t ws_bytes) {
  const bool fp8 = elem_bytes(v.a) == 1;
  DeviceBuffer a = random_values(m * k, v.a), b = random_values(k * n, v.b), d(m * n * elem_bytes(v.out));
  const cudaDataType scale_type = v.compute == CUBLAS_COMPUTE_16F ? CUDA_R_16F : CUDA_R_32F;
  cublasLtMatmulDesc_t desc = nullptr;
  check_lt(cublasLtMatmulDescCreate(&desc, v.compute, scale_type), "desc");
  DeviceBuffer scale_a(sizeof(float)), scale_b(sizeof(float));
  if (fp8) {
    const float one = 1.0f;
    copy_host_to_device(scale_a.data(), &one, sizeof one);
    copy_host_to_device(scale_b.data(), &one, sizeof one);
    void* pa = scale_a.data();
    void* pb = scale_b.data();
    check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof pa), "a scale");
    check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof pb), "b scale");
  }
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  check_lt(cublasLtMatrixLayoutCreate(&la, v.a, m, k, m), "layout a");
  check_lt(cublasLtMatrixLayoutCreate(&lb, v.b, k, n, k), "layout b");
  check_lt(cublasLtMatrixLayoutCreate(&lc, v.out, m, n, m), "layout c");
  cublasLtMatmulPreference_t pref = nullptr;
  check_lt(cublasLtMatmulPreferenceCreate(&pref), "pref");
  check_lt(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes), "pref ws");
  cublasLtMatmulHeuristicResult_t heuristic{};
  int found = 0;
  const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 1, &heuristic, &found);
  double result = -1.0;
  if (hs == CUBLAS_STATUS_SUCCESS && found > 0) {
    const float alpha32 = 1.0f, beta32 = 0.0f;
    const uint16_t alpha16 = 0x3C00, beta16 = 0;
    const void* alpha = scale_type == CUDA_R_16F ? static_cast<const void*>(&alpha16) : &alpha32;
    const void* beta = scale_type == CUDA_R_16F ? static_cast<const void*>(&beta16) : &beta32;
    std::vector<double> ms;
    for (int r = 0; r < reps + 1; ++r) {
      cuda_synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      check_lt(cublasLtMatmul(lt, desc, alpha, a.data(), la, b.data(), lb, beta, d.data(), lc, d.data(), lc, &heuristic.algo, ws, ws_bytes, nullptr),
               "matmul");
      cuda_synchronize();
      if (r > 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    result = ms[ms.size() / 2];
  }
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(la);
  cublasLtMatrixLayoutDestroy(lb);
  cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulDescDestroy(desc);
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 9216;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 7;
  const int64_t D = 2048, M = 16384;
  cublasLtHandle_t lt = nullptr;
  check_lt(cublasLtCreate(&lt), "cublasLtCreate");
  const size_t ws_bytes = 64u << 20;
  DeviceBuffer ws(ws_bytes);

  struct Shape {
    const char* name;
    int64_t m, k, n;
    bool grad_first;  // FP8: which operand is the gradient (E5M2)
    bool grad_second;
  };
  const Shape shapes[] = {
      {"gate/up fwd", M, D, rows, false, false}, {"gate/up dX", D, M, rows, false, true}, {"gate/up dW", M, rows, D, true, false},
      {"down fwd", D, M, rows, false, false},    {"down dX", M, D, rows, false, true},    {"down dW", D, rows, M, true, false},
  };
  const Variant base[] = {
      {"bf16/32F", CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F},
      {"fp16/16F", CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F},
      {"fp16/32F", CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F},
      {"fp32/32F", CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F},
  };
  std::printf("rows %lld, median of %d calls (ms)\n  %-12s", static_cast<long long>(rows), reps, "shape");
  for (const Variant& v : base) std::printf(" %9s", v.name);
  std::printf(" %9s\n", "fp8");
  std::vector<double> sums(5, 0.0);
  for (const Shape& s : shapes) {
    std::printf("  %-12s", s.name);
    for (size_t i = 0; i < 4; ++i) {
      const double t = time_matmul(lt, base[i], s.m, s.k, s.n, reps, ws.data(), ws_bytes);
      std::printf(" %9.2f", t);
      sums[i] += t;
    }
    const Variant fp8{"fp8", s.grad_first ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3, s.grad_second ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3, CUDA_R_16BF,
                      CUBLAS_COMPUTE_32F};
    const double t8 = time_matmul(lt, fp8, s.m, s.k, s.n, reps, ws.data(), ws_bytes);
    std::printf(" %9.2f\n", t8);
    sums[4] += t8;
  }
  std::printf("  %-12s", "sum");
  for (double t : sums) std::printf(" %9.2f", t);
  std::printf("\n  %-12s", "vs bf16/32F");
  for (double t : sums) std::printf(" %8.2fx", sums[0] / t);
  std::printf("\n");
  cublasLtDestroy(lt);
  return 0;
}
