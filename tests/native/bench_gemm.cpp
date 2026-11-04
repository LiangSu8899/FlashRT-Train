// cuBLASLt algorithm choice for the hot training GEMMs at a given batch: times heuristic ranks 0..N-1 for each shape
// (same bf16 math with fp32 compute, different kernel and fp32 accumulation order).
// Usage: bench_gemm [batch=8] [ranks=6] [reps=5]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

DeviceBuffer random_bf16(size_t n, float scale) {
  std::vector<uint16_t> host(n);
  uint64_t state = 0x9e3779b97f4a7c15ull ^ n;
  for (auto& v : host) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    const float u = static_cast<float>(state >> 40) / 16777216.0f - 0.5f;
    v = f32_to_bf16(u * scale);
  }
  DeviceBuffer buffer(n * 2);
  copy_host_to_device(buffer.data(), host.data(), n * 2);
  return buffer;
}

struct Case {
  std::string name;
  std::function<void(Blas&)> run;
};

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int64_t B = argc > 1 ? std::atoll(argv[1]) : 8;
  const int ranks = argc > 2 ? std::atoi(argv[2]) : 6;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
  const int64_t R = 1152 * B, V = 256 * B, D = 2048, M = 16384, VD = 1152, VM = 4304, QH = 9616, K = 1202, HD = 256;

  // Buffers sized for the largest use of each role.
  DeviceBuffer x_d = random_bf16(R * D, 2.0f), x_m = random_bf16(R * M, 2.0f), dy_m = random_bf16(R * M, 1e-3f), dy_d = random_bf16(R * D, 1e-3f);
  DeviceBuffer w_md = random_bf16(M * D, 0.02f), w_dd = random_bf16(D * D, 0.02f);
  DeviceBuffer out_rm(R * M * 2), out_rd(R * D * 2), dw_md(M * D * 2), dw_dm(D * M * 2);
  DeviceBuffer q = random_bf16(B * QH * HD, 1.0f), kv = random_bf16(B * K * HD, 1.0f), probs = random_bf16(B * QH * 1208, 1e-3f);
  const int64_t KP = 1208;  // the key pitch rounded up to 8 (16-byte rows)
  DeviceBuffer logits(B * QH * KP * 2), mixed(B * QH * HD * 2), dkv(B * K * HD * 2);
  DeviceBuffer kv_pad = random_bf16(B * KP * HD, 1.0f);  // keys padded to the pitch: the K extent of P V / dS K a multiple of 8
  DeviceBuffer x_v = random_bf16(V * VD, 2.0f), w_vm = random_bf16(VM * VD, 0.02f), b_vm = random_bf16(VM, 0.02f), out_vm(V * VM * 2);
  // gate and up as one matrix (their rows are adjacent in the parameter layout): one GEMM of twice the width
  DeviceBuffer w_2md = random_bf16(2 * M * D, 0.02f), dy_2m = random_bf16(R * 2 * M, 1e-3f), out_r2m(R * 2 * M * 2), dw_2md(2 * M * D * 2);

  const std::vector<Case> cases = {
      {"vlm gate/up fwd   " + std::to_string(R) + "x2048->16384", [&](Blas& b) { b.linear_bf16(x_d.data(), w_md.data(), nullptr, out_rm.data(), R, D, M); }},
      {"vlm down fwd      " + std::to_string(R) + "x16384->2048", [&](Blas& b) { b.linear_bf16(x_m.data(), dw_dm.data(), nullptr, out_rd.data(), R, M, D); }},
      {"vlm gate/up dW acc", [&](Blas& b) { b.matmul_bf16(true, dy_m.data(), R, M, false, x_d.data(), R, D, dw_md.data(), 1, 1.0f, 1.0f); }},
      {"vlm gate/up dX acc", [&](Blas& b) { b.matmul_bf16(false, dy_m.data(), R, M, false, w_md.data(), M, D, out_rd.data(), 1, 1.0f, 1.0f); }},
      {"gate+up as one fwd ->32768", [&](Blas& b) { b.linear_bf16(x_d.data(), w_2md.data(), nullptr, out_r2m.data(), R, D, 2 * M); }},
      {"gate+up as one dW acc (M=32768)", [&](Blas& b) { b.matmul_bf16(true, dy_2m.data(), R, 2 * M, false, x_d.data(), R, D, dw_2md.data(), 1, 1.0f, 1.0f); }},
      {"gate+up as one dX (K=32768)", [&](Blas& b) { b.matmul_bf16(false, dy_2m.data(), R, 2 * M, false, w_2md.data(), 2 * M, D, out_rd.data(), 1); }},
      {"vlm down dW acc   ", [&](Blas& b) { b.matmul_bf16(true, dy_d.data(), R, D, false, x_m.data(), R, M, dw_dm.data(), 1, 1.0f, 1.0f); }},
      {"vlm down dX       ", [&](Blas& b) { b.matmul_bf16(false, dy_d.data(), R, D, false, dw_dm.data(), D, M, out_rm.data(), 1); }},
      {"vlm q_proj fwd    ", [&](Blas& b) { b.linear_bf16(x_d.data(), w_dd.data(), nullptr, out_rd.data(), R, D, D); }},
      {"attn Q K^T        ", [&](Blas& b) { b.matmul_bf16(false, q.data(), QH, HD, true, kv.data(), K, HD, logits.data(), B); }},
      {"attn P V          ", [&](Blas& b) { b.matmul_bf16(false, probs.data(), QH, K, false, kv.data(), K, HD, mixed.data(), B); }},
      {"attn Q K^T, pitch 1208", [&](Blas& b) { b.matmul(DType::BF16, false, q.data(), QH, HD, HD, QH * HD, true, kv.data(), K, HD, HD, K * HD, logits.data(), KP, QH * KP, B); }},
      {"attn P V, pitch 1208  ", [&](Blas& b) { b.matmul(DType::BF16, false, probs.data(), QH, K, KP, QH * KP, false, kv.data(), K, HD, HD, K * HD, mixed.data(), HD, QH * HD, B); }},
      {"attn dP = dO V^T      ", [&](Blas& b) { b.matmul_bf16(false, mixed.data(), QH, HD, true, kv.data(), K, HD, logits.data(), B); }},
      {"attn Q K^T, N padded 1208", [&](Blas& b) { b.matmul(DType::BF16, false, q.data(), QH, HD, HD, QH * HD, true, kv_pad.data(), KP, HD, HD, KP * HD, logits.data(), KP, QH * KP, B); }},
      {"attn dP = dO V^T, N padded", [&](Blas& b) { b.matmul(DType::BF16, false, mixed.data(), QH, HD, HD, QH * HD, true, kv_pad.data(), KP, HD, HD, KP * HD, logits.data(), KP, QH * KP, B); }},
      {"attn P V, K padded 1208", [&](Blas& b) { b.matmul(DType::BF16, false, probs.data(), QH, KP, KP, QH * KP, false, kv_pad.data(), KP, HD, HD, KP * HD, mixed.data(), HD, QH * HD, B); }},
      {"attn dQ = dS K, K 1202 ", [&](Blas& b) { b.matmul(DType::BF16, false, probs.data(), QH, K, KP, QH * KP, false, kv.data(), K, HD, HD, K * HD, mixed.data(), HD, QH * HD, B); }},
      {"attn dQ = dS K, K 1208 ", [&](Blas& b) { b.matmul(DType::BF16, false, probs.data(), QH, KP, KP, QH * KP, false, kv_pad.data(), KP, HD, HD, KP * HD, mixed.data(), HD, QH * HD, B); }},
      {"attn dV = P^T dO      ", [&](Blas& b) { b.matmul_bf16(true, probs.data(), QH, K, false, mixed.data(), QH, HD, dkv.data(), B); }},
      {"attn dV, pitch 1208   ", [&](Blas& b) { b.matmul(DType::BF16, true, probs.data(), QH, K, KP, QH * KP, false, mixed.data(), QH, HD, HD, QH * HD, dkv.data(), HD, K * HD, B); }},
      {"attn dQ = dP K        ", [&](Blas& b) { b.matmul_bf16(false, probs.data(), QH, K, false, kv.data(), K, HD, mixed.data(), B); }},
      {"attn dK = dP^T Q      ", [&](Blas& b) { b.matmul_bf16(true, probs.data(), QH, K, false, q.data(), QH, HD, dkv.data(), B); }},
      {"attn dK, pitch 1208   ", [&](Blas& b) { b.matmul(DType::BF16, true, probs.data(), QH, K, KP, QH * KP, false, q.data(), QH, HD, HD, QH * HD, dkv.data(), HD, K * HD, B); }},
      {"siglip fc1 fwd    ", [&](Blas& b) { b.linear_bf16(x_v.data(), w_vm.data(), b_vm.data(), out_vm.data(), V, VD, VM); }},
  };

  Blas blas;
  std::printf("batch %lld: median ms per call for heuristic ranks 0..%d\n", static_cast<long long>(B), ranks - 1);
  for (const Case& c : cases) {
    std::printf("%-44s", c.name.c_str());
    double best = 1e30, rank0 = 0;
    int best_rank = 0;
    for (int rank = 0; rank < ranks; ++rank) {
      blas.set_algo_rank(rank);
      c.run(blas);  // plan + warmup
      std::vector<double> ms;
      for (int r = 0; r < reps; ++r) {
        cuda_synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        c.run(blas);
        cuda_synchronize();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      std::sort(ms.begin(), ms.end());
      const double med = ms[ms.size() / 2];
      if (rank == 0) rank0 = med;
      if (med < best) {
        best = med;
        best_rank = rank;
      }
      std::printf(" %7.2f", med);
    }
    std::printf("   best rank %d: %.2fx vs rank 0\n", best_rank, rank0 / best);
  }
  return 0;
}
