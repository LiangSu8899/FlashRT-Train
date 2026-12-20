// What does a sum across the shares cost the decoder's layer loop, apart from the products around it?
// A model cut in P shares (models/qwen3_5/rollout.h) sums the shares' partial results twice a layer: each share has
// written its partial result [rows, hidden] fp32, and the add-and-norm that follows reads every share's (the
// kernels::add_norm_f32_stream_shares launch: its share's marks written into the others' memory, a wait on theirs,
// the terms read where they lie). This times that exchange in a loop shaped like the layer loop, without the
// products: on every device a kernel that stands for the product (it busies every multiprocessor for a given time
// and writes the share's partial result), then the exchange; the whole loop captured into a graph per device and
// replayed, as the decoder's steps are. Ways:
//   local    the add-and-norm of the share's own result alone (no other share): the launches' own cost
//   pull     the decoder's exchange (every share reads every share's partial result)
//   columns  the sum in two launches (each share sums its own columns, then reads the others'; the decoder's for
//            calls of many rows)
// Printed: microseconds an exchange beyond `local`, at the given rows and product time.
// Usage: bench_share_exchange [shares=4] [rows=4] [product_us=40] [exchanges=512] [devices=0,1,2,3]
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

constexpr int kHidden = 5120;

void ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorName(e));
}

// every block busy for `cycles`, then the share's partial result written (a value that changes with the exchange)
__global__ void product_kernel(float* own, int n, long long cycles, float value) {
  const long long start = clock64();
  while (clock64() - start < cycles) {
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) own[i] = value + static_cast<float>(i & 15) * 0.25f;
}

struct Share {
  int device = 0;
  void* stream = nullptr;
  DeviceBuffer own[2], x, weight, out, columns, marks;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const int P = argc > 1 ? std::atoi(argv[1]) : 4, R = argc > 2 ? std::atoi(argv[2]) : 4;
    const double product_us = argc > 3 ? std::atof(argv[3]) : 40.0;
    const int N = argc > 4 ? std::atoi(argv[4]) : 512;
    std::vector<int> devices;
    {
      std::stringstream list(argc > 5 ? argv[5] : "0,1,2,3");
      for (std::string item; std::getline(list, item, ',');) devices.push_back(std::atoi(item.c_str()));
    }
    if (P < 2 || P > kernels::kMaxShares || static_cast<int>(devices.size()) < P) throw std::runtime_error("shares: 2 to 4, a device each");
    devices.resize(static_cast<size_t>(P));
    for (int a = 0; a < P; ++a)
      for (int b = a + 1; b < P; ++b)
        if (!enable_peer_access(devices[static_cast<size_t>(a)], devices[static_cast<size_t>(b)])) throw std::runtime_error("no peer access");
    int sms = 0;
    cudaDeviceProp prop{};
    ok(cudaGetDeviceProperties(&prop, devices[0]), "properties");
    sms = prop.multiProcessorCount;
    const long long cycles = static_cast<long long>(product_us * prop.clockRate / 1000.0);  // (clockRate in kHz)
    const size_t n = static_cast<size_t>(R) * kHidden;
    std::vector<Share> shares(static_cast<size_t>(P));
    for (int s = 0; s < P; ++s) {
      Share& sh = shares[static_cast<size_t>(s)];
      sh.device = devices[static_cast<size_t>(s)];
      DeviceScope scope(sh.device);
      sh.stream = stream_create();
      for (DeviceBuffer& b : sh.own) b = DeviceBuffer(n * 4);
      sh.x = DeviceBuffer(n * 4);
      sh.weight = DeviceBuffer(kHidden * 4);
      sh.out = DeviceBuffer(n * 2);
      sh.columns = DeviceBuffer(n * 2);
      sh.marks = DeviceBuffer(64);
      zero_device(sh.x.data(), n * 4);
      zero_device(sh.weight.data(), kHidden * 4);
      cuda_synchronize();
    }
    auto cell = [&](int writer, int reader) { return static_cast<int*>(shares[static_cast<size_t>(reader)].marks.data()) + 4 + writer; };
    auto run = [&](const std::string& way) {
      for (Share& sh : shares) {
        DeviceScope scope(sh.device);
        zero_device(sh.marks.data(), 64);
        cuda_synchronize();
      }
      std::vector<void*> execs;
      for (int s = 0; s < P; ++s) {
        Share& sh = shares[static_cast<size_t>(s)];
        DeviceScope scope(sh.device);
        void* before = compute_stream();
        set_compute_stream(sh.stream);
        capture_begin(sh.stream);
        int sequence = 0;
        for (int e = 0; e < N; ++e) {
          float* own = static_cast<float*>(sh.own[e % 2].data());
          product_kernel<<<sms, 128, 0, static_cast<cudaStream_t>(sh.stream)>>>(own, static_cast<int>(n), cycles, static_cast<float>(e));
          auto terms = [&](int seq) {
            kernels::ShareTerms t;
            t.sequence = seq;
            t.late = static_cast<int*>(sh.marks.data()) + 1;
            for (int w = 0; w < P; ++w)
              if (w != s) {
                t.wait[t.waits++] = cell(w, s);
                t.mark[t.marks++] = cell(s, w);
              }
            return t;
          };
          if (way == "local") {
            kernels::ShareTerms t;
            kernels::add_norm_f32_stream_shares(t, static_cast<const uint16_t*>(sh.columns.data()), static_cast<float*>(sh.x.data()),
                                                static_cast<const float*>(sh.weight.data()), static_cast<uint16_t*>(sh.out.data()), R, kHidden, 1e-6f);
          } else if (way == "pull") {
            kernels::ShareTerms t = terms(++sequence);
            t.terms = P;
            for (int k = 0; k < P; ++k) t.term[k] = static_cast<const float*>(shares[static_cast<size_t>(k)].own[e % 2].data());
            kernels::add_norm_f32_stream_shares(t, nullptr, static_cast<float*>(sh.x.data()), static_cast<const float*>(sh.weight.data()),
                                                static_cast<uint16_t*>(sh.out.data()), R, kHidden, 1e-6f);
          } else {
            kernels::ShareTerms first = terms(++sequence);
            first.terms = P;
            for (int k = 0; k < P; ++k) first.term[k] = static_cast<const float*>(shares[static_cast<size_t>(k)].own[e % 2].data());
            kernels::sum_columns_to_bf16(first, s, static_cast<uint16_t*>(sh.columns.data()), R, kHidden);
            kernels::ShareTerms second = terms(++sequence);
            second.slices = P;
            for (int k = 0; k < P; ++k) second.slice[k] = static_cast<const uint16_t*>(shares[static_cast<size_t>(k)].columns.data());
            kernels::add_norm_f32_stream_shares(second, nullptr, static_cast<float*>(sh.x.data()), static_cast<const float*>(sh.weight.data()),
                                                static_cast<uint16_t*>(sh.out.data()), R, kHidden, 1e-6f);
          }
        }
        void* graph = capture_end(sh.stream);
        if (graph == nullptr) throw std::runtime_error("the loop did not capture");
        execs.push_back(graph_instantiate(graph));
        set_compute_stream(before);
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < P; ++s) {
        DeviceScope scope(shares[static_cast<size_t>(s)].device);
        graph_launch(execs[static_cast<size_t>(s)], shares[static_cast<size_t>(s)].stream);
      }
      for (Share& sh : shares) {
        DeviceScope scope(sh.device);
        stream_synchronize(sh.stream);
      }
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
      int late = 0;
      for (Share& sh : shares) {
        DeviceScope scope(sh.device);
        int cells[2];
        copy_device_to_host(cells, sh.marks.data(), sizeof cells);
        late += cells[1] != 0;
      }
      return std::make_pair(us, late);
    };
    run("local");  // (warm)
    const auto local = run("local");
    std::printf("shares %d on %s, %d rows, a product of %.0f us: local %.2f us an iteration\n", P, argc > 5 ? argv[5] : "0,1,2,3", R, product_us, local.first);
    for (const char* way : {"pull", "columns"}) {
      run(way);
      const auto got = run(way);
      std::printf("   %-8s %.2f us an iteration: the exchange %.2f us beyond local%s\n", way, got.first, got.first - local.first, got.second ? " (a wait ran out)" : "");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  return 0;
}
