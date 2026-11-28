// What does it cost two devices to exchange a small result?
// A model cut over two devices crosses them twice a layer: each share has computed a partial result [rows, hidden]
// fp32 and needs the other's. The step's time is then the shares' work plus the crossings, and at a hundred and more
// crossings a step their latency is the question. This times a loop shaped like the layer loop (on each device a
// kernel that writes the share's result, then the crossing, then a kernel that adds the two) for several ways to
// cross, the whole loop queued without a host wait where the way allows it:
//   none      no crossing: each device adds its own result to itself (the launches' own cost)
//   events    events and peer copies queued on the two devices' streams (cudaStreamWaitEvent, cudaMemcpyPeerAsync)
//   host      the host waits for both devices, copies both ways, and goes on
//   direct    no copy and no event: the adding kernel reads the other device's memory (peer access) after waiting,
//             on the device, for a sequence number the other device writes behind its result
// and checks the sums. `direct` rests on a device's reads of peer memory seeing what the peer's kernels wrote; the
// check and the wait's bound say whether that holds here.
// Usage: bench_device_exchange [rows=4] [crossings=2000] [device a=0] [device b=1]
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorName(e));
}

__global__ void write_kernel(float* own, float value, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) own[i] = value + static_cast<float>(i & 7);
}

__global__ void mark_kernel(int* flag, int sequence) { *flag = sequence; }

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// Waits for *flag == sequence (the peer's mark), then adds the peer's result, read where it lies.
__global__ void add_direct_kernel(const float* own, const float* peer, const volatile int* flag, int sequence, float* out, int* late, int n) {
  if (threadIdx.x == 0) {
    int spins = 0;
    while (*flag != sequence && spins < (1 << 24)) ++spins;
    if (*flag != sequence) *late = sequence;
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = own[i] + peer[i];
}

// Waits for *flag == sequence and nothing else.
__global__ void wait_kernel(const volatile int* flag, int sequence, int* late) {
  int spins = 0;
  while (*flag != sequence && spins < (1 << 24)) ++spins;
  if (*flag != sequence) *late = sequence;
}

struct Side {
  int device = 0;
  float *own = nullptr, *peer = nullptr, *out = nullptr;
  int *flag = nullptr, *late = nullptr;
  cudaEvent_t done = nullptr, copied = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 4, crossings = argc > 2 ? std::atoi(argv[2]) : 2000;
    int count = 0;
    ok(cudaGetDeviceCount(&count), "device count");
    Side side[2];
    side[0].device = argc > 3 ? std::atoi(argv[3]) : 0;
    side[1].device = argc > 4 ? std::atoi(argv[4]) : (count > 1 ? 1 : 0);
    const int n = rows * 5120;
    const size_t nbytes = static_cast<size_t>(n) * 4;
    const int threads = 256, blocks = (n + threads - 1) / threads;
    bool peers = side[0].device != side[1].device;
    if (peers) {
      int ab = 0, ba = 0;
      ok(cudaDeviceCanAccessPeer(&ab, side[0].device, side[1].device), "can access peer");
      ok(cudaDeviceCanAccessPeer(&ba, side[1].device, side[0].device), "can access peer");
      std::printf("devices %d and %d: peer access %s\n", side[0].device, side[1].device, ab && ba ? "possible" : "not possible");
      peers = ab && ba;
    } else {
      std::printf("one device (%d): the crossings are local\n", side[0].device);
    }
    for (int s = 0; s < 2; ++s) {
      ok(cudaSetDevice(side[s].device), "set device");
      if (peers) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(side[1 - s].device, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ok(e, "enable peer access");
        cudaGetLastError();
      }
      ok(cudaMalloc(&side[s].own, nbytes), "malloc");
      ok(cudaMalloc(&side[s].peer, nbytes), "malloc");
      ok(cudaMalloc(&side[s].out, nbytes), "malloc");
      ok(cudaMalloc(&side[s].flag, 64), "malloc");
      ok(cudaMalloc(&side[s].late, 64), "malloc");
      ok(cudaMemset(side[s].flag, 0, 64), "memset");
      ok(cudaMemset(side[s].late, 0, 64), "memset");
      ok(cudaEventCreateWithFlags(&side[s].done, cudaEventDisableTiming), "event");
      ok(cudaEventCreateWithFlags(&side[s].copied, cudaEventDisableTiming), "event");
    }
    auto sync = [&]() {
      for (int s = 0; s < 2; ++s) {
        ok(cudaSetDevice(side[s].device), "set device");
        ok(cudaDeviceSynchronize(), "synchronize");
      }
    };
    const bool one = side[0].device == side[1].device;
    const char* names[] = {"none", "events", "host", "direct"};
    std::printf("%d rows (%zu bytes a way), %d crossings\n%-8s %12s %10s\n", rows, nbytes, crossings, "way", "us/crossing", "check");
    for (int way = 0; way < 4; ++way) {
      if (way == 3 && !peers && !one) {
        std::printf("%-8s %12s %10s\n", names[way], "-", "no peers");
        continue;
      }
      for (int rep = 0; rep < 2; ++rep) {  // the first pass warms the path
        sync();
        const int crossings_now = rep == 0 ? std::min(crossings, 8) : crossings;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 1; k <= crossings_now; ++k) {
          for (int s = 0; s < 2; ++s) {
            ok(cudaSetDevice(side[s].device), "set device");
            write_kernel<<<blocks, threads>>>(side[s].own, static_cast<float>(k + 100 * s), n);
            if (way == 3) mark_kernel<<<1, 1>>>(side[s].flag, k + rep * crossings + way * 100000000);
            if (way == 1) ok(cudaEventRecord(side[s].done, nullptr), "record");
          }
          if (way == 2) {
            sync();
            if (!one) {
              ok(cudaMemcpyPeer(side[0].peer, side[0].device, side[1].own, side[1].device, nbytes), "peer copy");
              ok(cudaMemcpyPeer(side[1].peer, side[1].device, side[0].own, side[0].device, nbytes), "peer copy");
            }
          }
          if (way == 1 && !one) {
            for (int s = 0; s < 2; ++s) {
              ok(cudaSetDevice(side[s].device), "set device");
              ok(cudaStreamWaitEvent(nullptr, side[1 - s].done, 0), "wait");
              ok(cudaMemcpyPeerAsync(side[s].peer, side[s].device, side[1 - s].own, side[1 - s].device, nbytes, nullptr), "peer copy");
              ok(cudaEventRecord(side[s].copied, nullptr), "record");
            }
            for (int s = 0; s < 2; ++s) {
              ok(cudaSetDevice(side[s].device), "set device");
              ok(cudaStreamWaitEvent(nullptr, side[1 - s].copied, 0), "wait");
            }
          }
          for (int s = 0; s < 2; ++s) {
            ok(cudaSetDevice(side[s].device), "set device");
            if (way == 0) {
              add_kernel<<<blocks, threads>>>(side[s].own, side[s].own, side[s].out, n);
            } else if (way == 3) {
              add_direct_kernel<<<blocks, threads>>>(side[s].own, side[1 - s].own, side[1 - s].flag, k + rep * crossings + way * 100000000, side[s].out,
                                                    side[s].late, n);
              // the peer must not overwrite its result before this add has read it: the next write waits for nothing
              // here, so the loop below keeps a device from running ahead by more than this one crossing
            } else {
              add_kernel<<<blocks, threads>>>(side[s].own, one ? side[1 - s].own : side[s].peer, side[s].out, n);
            }
          }
          if (way == 3) {
            // a share goes on only when the other has read its result: the same handshake the other way round, on
            // a second sequence number written by the adding side
            for (int s = 0; s < 2; ++s) {
              ok(cudaSetDevice(side[s].device), "set device");
              mark_kernel<<<1, 1>>>(side[s].flag + 1, k + rep * crossings + way * 100000000);
            }
            for (int s = 0; s < 2; ++s) {
              ok(cudaSetDevice(side[s].device), "set device");
              wait_kernel<<<1, 1>>>(side[1 - s].flag + 1, k + rep * crossings + way * 100000000, side[s].late);
            }
          }
        }
        sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / crossings_now;
        if (rep == 0) {
          // a wait that ran to its bound in the first few crossings: the peer's marks are not seen from here
          int late = 0;
          for (int s = 0; s < 2; ++s) {
            int l = 0;
            ok(cudaSetDevice(side[s].device), "set device");
            ok(cudaMemcpy(&l, side[s].late, 4, cudaMemcpyDeviceToHost), "read");
            late |= l;
          }
          if (late != 0) {
            std::printf("%-8s %12s %10s\n", names[way], "-", "marks unseen");
            break;
          }
          continue;
        }
        // the last crossing's sums and the late marks
        bool good = true;
        for (int s = 0; s < 2; ++s) {
          ok(cudaSetDevice(side[s].device), "set device");
          std::vector<float> out(static_cast<size_t>(n));
          int late[2] = {0, 0};
          ok(cudaMemcpy(out.data(), side[s].out, nbytes, cudaMemcpyDeviceToHost), "read");
          ok(cudaMemcpy(late, side[s].late, 8, cudaMemcpyDeviceToHost), "read");
          const float own = static_cast<float>(crossings_now + 100 * s), other = static_cast<float>(crossings_now + 100 * (1 - s));
          for (int i = 0; i < n; ++i) {
            const float want = (own + static_cast<float>(i & 7)) + ((way == 0 ? own : other) + static_cast<float>(i & 7));
            good = good && out[static_cast<size_t>(i)] == want;
          }
          good = good && late[0] == 0;
        }
        std::printf("%-8s %12.1f %10s\n", names[way], us, good ? "ok" : "WRONG");
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
