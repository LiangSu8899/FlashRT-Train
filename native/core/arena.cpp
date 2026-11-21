#include "core/arena.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace flashrt_train {

Arena::Arena(size_t capacity_bytes) : buffer_(capacity_bytes) {}

void* Arena::alloc(size_t nbytes, size_t alignment) {
  const size_t start = (top_ + alignment - 1) / alignment * alignment;
  if (start + nbytes > buffer_.nbytes()) {
    throw std::runtime_error("arena out of memory: need " + std::to_string(start + nbytes) + " of " +
                             std::to_string(buffer_.nbytes()) + " bytes");
  }
  top_ = start + nbytes;
  peak_ = std::max(peak_, top_);
  return static_cast<char*>(buffer_.data()) + start;
}

void Arena::release(size_t mark) {
  if (mark > top_) throw std::runtime_error("arena release above top");
  top_ = mark;
}

void Arena::seek(size_t mark) {
  if (mark > buffer_.nbytes()) throw std::runtime_error("arena seek past its capacity");
  top_ = mark;
  if (top_ > peak_) peak_ = top_;
}

void Arena::resize(size_t capacity_bytes) {
  if (top_ != 0) throw std::runtime_error("Arena::resize with live allocations");
  buffer_.reset();
  buffer_ = DeviceBuffer(capacity_bytes);
  peak_ = 0;
}

}  // namespace flashrt_train
