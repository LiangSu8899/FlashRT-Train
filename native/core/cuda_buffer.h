#pragma once

#include <cstddef>
#include <cstdint>

namespace flashrt_train {

void check_cuda(int status, const char* what);
void cuda_synchronize();
// Stream that device work is queued on: kernel launches, cuBLASLt calls and the asynchronous copies below (a
// cudaStream_t; nullptr is the legacy default stream). Graph capture needs a non-default stream. Process-wide.
void set_compute_stream(void* stream);
void* compute_stream();
void copy_host_to_device(void* dst, const void* src, size_t nbytes);
void copy_device_to_host(void* dst, const void* src, size_t nbytes);
void copy_device_to_device(void* dst, const void* src, size_t nbytes);
// Either side in device memory or in host memory, page-locked or not (the address says which); complete on return.
void copy_bytes(void* dst, const void* src, size_t nbytes);
// `rows` runs of `width` bytes, `src_pitch` / `dst_pitch` bytes apart (one call for a strided slice of every sample).
void copy_device_to_device_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows);
// Queued host-to-device copy from page-locked memory (PinnedBuffer): the host does not wait for the device, so `src`
// must stay valid and unmodified until the device has executed the copy.
void copy_host_to_device_async(void* dst, const void* src, size_t nbytes);
void zero_device(void* dst, size_t nbytes);
size_t cuda_free_bytes();

// Owning, move-only page-locked host allocation (the source of queued uploads).
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  explicit PinnedBuffer(size_t nbytes);
  ~PinnedBuffer();
  PinnedBuffer(PinnedBuffer&& other) noexcept;
  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  void* data() const { return ptr_; }
  size_t nbytes() const { return nbytes_; }
  void reset();

 private:
  void* ptr_ = nullptr;
  size_t nbytes_ = 0;
};

// Owning, move-only device allocation.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t nbytes);
  ~DeviceBuffer();
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* data() const { return ptr_; }
  const int64_t* as_int64() const { return static_cast<const int64_t*>(ptr_); }
  size_t nbytes() const { return nbytes_; }
  void reset();

 private:
  void* ptr_ = nullptr;
  size_t nbytes_ = 0;
};

}  // namespace flashrt_train
