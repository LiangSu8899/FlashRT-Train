#include "core/call_buffers.h"

#include <algorithm>
#include <cstring>

namespace flashrt_train {
namespace {

constexpr size_t kFirstBlock = size_t{4} << 20, kAlign = 64;

}  // namespace

void CallBuffers::reset() {
  if (blocks_.size() > 1) {  // the call outgrew its block: one block of what it took, for the calls to come
    size_t total = 0;
    for (const Block& b : blocks_) total += b.device.nbytes();
    cuda_synchronize();
    blocks_.clear();
    Block b;
    b.device = DeviceBuffer(total);
    b.host = PinnedBuffer(total);
    blocks_.push_back(std::move(b));
  }
  for (Block& b : blocks_) b.used = 0;
}

size_t CallBuffers::place(size_t nbytes) {
  const size_t need = (std::max<size_t>(nbytes, 1) + kAlign - 1) / kAlign * kAlign;
  if (blocks_.empty() || blocks_.back().used + need > blocks_.back().device.nbytes()) {
    // the blocks before stay where they are: their pieces are in use until the next reset
    const size_t last = blocks_.empty() ? 0 : blocks_.back().device.nbytes();
    const size_t size = std::max({kFirstBlock, 2 * last, need});
    Block b;
    b.device = DeviceBuffer(size);
    b.host = PinnedBuffer(size);
    blocks_.push_back(std::move(b));
  }
  Block& b = blocks_.back();
  const size_t at = b.used;
  b.used += need;
  return at;
}

void* CallBuffers::put(const void* host, size_t nbytes) {
  const size_t at = place(nbytes);
  Block& b = blocks_.back();
  void* device = static_cast<char*>(b.device.data()) + at;
  if (nbytes > 0) {
    void* staged = static_cast<char*>(b.host.data()) + at;
    std::memcpy(staged, host, nbytes);
    copy_host_to_device_async(device, staged, nbytes);
  }
  return device;
}

void* CallBuffers::take(size_t nbytes) {
  const size_t at = place(nbytes);
  return static_cast<char*>(blocks_.back().device.data()) + at;
}

}  // namespace flashrt_train
