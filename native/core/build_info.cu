#include "core/build_info.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

#include "build_info_gen.h"

namespace flashrt_train {
namespace {

__global__ void k_build_probe() {}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

BuildInfo build_info() {
  BuildInfo info;
  info.commit = FRT_TRAIN_BUILD_COMMIT;
  info.dirty = FRT_TRAIN_BUILD_DIRTY != 0;
  info.cuda_archs = FRT_TRAIN_BUILD_CUDA_ARCHS;
  info.target = FRT_TRAIN_BUILD_TARGET;
  info.cublaslt_version = static_cast<int>(cublasLtGetVersion());
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  info.device = prop.name;
  info.device_cc = prop.major * 10 + prop.minor;
  cudaFuncAttributes attr{};
  check(cudaFuncGetAttributes(&attr, k_build_probe), "cudaFuncGetAttributes");
  info.kernel_binary_version = attr.binaryVersion;
  info.kernel_ptx_version = attr.ptxVersion;
  return info;
}

std::string BuildInfo::header() const {
  char line[512];
  std::snprintf(line, sizeof(line),
                "engine build: commit=%s dirty=%d cuda_archs=%s target=%s cublaslt=%d device=\"%s\" cc=sm_%d sass=sm_%d ptx=%d native=%s",
                commit.c_str(), dirty ? 1 : 0, cuda_archs.c_str(), target.c_str(), cublaslt_version, device.c_str(), device_cc,
                kernel_binary_version, kernel_ptx_version, native() ? "true" : "false");
  return line;
}

}  // namespace flashrt_train
