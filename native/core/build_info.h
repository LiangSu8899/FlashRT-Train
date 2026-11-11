#pragma once
// Which engine is running: the source commit and CUDA architectures the build was made from, and what the device
// actually loaded. A binary built for another architecture runs on a newer device through forward-compatible PTX and
// looks like a slow engine; the build's architectures, the device's compute capability and the SASS version of a loaded
// kernel are three separate receipts, printed by every benchmark and test header.
#include <string>

namespace flashrt_train {

struct BuildInfo {
  std::string commit;      // source commit of the build
  bool dirty = false;      // the build had uncommitted changes under native/ or tests/
  std::string cuda_archs;  // CMAKE_CUDA_ARCHITECTURES of the build
  std::string target;      // the build's training target (FRT_TRAIN_TARGETS)
  int cublaslt_version = 0;
  std::string device;           // name of the current device
  int device_cc = 0;            // its compute capability, major * 10 + minor
  int kernel_binary_version = 0;  // SASS version of an engine kernel as loaded on this device (major * 10 + minor)
  int kernel_ptx_version = 0;     // PTX version it was compiled from
  // true when the loaded engine kernels are native code for this device (not JIT-compiled from PTX of another arch)
  bool native() const { return kernel_binary_version == device_cc; }
  std::string header() const;  // one line: "engine build: commit=... dirty=... cuda_archs=... device=... cc=... sass=..."
};

BuildInfo build_info();

}  // namespace flashrt_train
