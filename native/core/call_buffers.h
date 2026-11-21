#pragma once

#include <cstddef>
#include <vector>

#include "core/cuda_buffer.h"

namespace flashrt_train {

// The small arrays of one call on one device (indices, tables, seeds, a kernel's few outputs): pieces of a device
// block that outlives the calls, their host bytes staged in page-locked memory and copied by queued copies. A call
// then allocates and frees no device memory and never waits for the device to hand an array over: its kernels are
// queued behind the copies. Created, filled and reset with its device current.
class CallBuffers {
 public:
  CallBuffers() = default;
  CallBuffers(const CallBuffers&) = delete;
  CallBuffers& operator=(const CallBuffers&) = delete;

  // A new call: everything handed out before is void. The device must have executed what was queued on the earlier
  // pieces (a call ends with a synchronization).
  void reset();
  // Device memory holding a copy of `nbytes` at `host` (queued on the compute stream; `host` is free on return).
  void* put(const void* host, size_t nbytes);
  template <typename T>
  void* put(const std::vector<T>& host) {
    return put(host.data(), host.size() * sizeof(T));
  }
  // Device memory of the call with nothing in it.
  void* take(size_t nbytes);

 private:
  struct Block {
    DeviceBuffer device;
    PinnedBuffer host;
    size_t used = 0;
  };
  size_t place(size_t nbytes);  // the offset of `nbytes` in the last block (a new block when they do not fit)
  std::vector<Block> blocks_;
};

}  // namespace flashrt_train
