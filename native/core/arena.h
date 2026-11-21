#pragma once

#include <cstddef>

#include "core/cuda_buffer.h"

namespace flashrt_train {

// Bump allocator over one device allocation; mark()/release() scope per-step activations.
class Arena {
 public:
  explicit Arena(size_t capacity_bytes);

  void* alloc(size_t nbytes, size_t alignment = 64);
  size_t mark() const { return top_; }
  void release(size_t mark);
  // The top set to a mark taken after the same allocations were made before (a replayed call's buffers lie where
  // they did): the allocations up to it count as made.
  void seek(size_t mark);
  const void* base() const { return buffer_.data(); }
  size_t used() const { return top_; }
  size_t peak() const { return peak_; }
  void reset_peak() { peak_ = top_; }  // start measuring the high-water mark from here
  size_t capacity() const { return buffer_.nbytes(); }
  // A new capacity while nothing is allocated (the old buffer is freed first, so the new one may take its memory).
  void resize(size_t capacity_bytes);

 private:
  DeviceBuffer buffer_;
  size_t top_ = 0;
  size_t peak_ = 0;
};

}  // namespace flashrt_train
