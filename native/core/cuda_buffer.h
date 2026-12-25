#pragma once

#include <cstddef>
#include <cstdint>

namespace flashrt_train {

void check_cuda(int status, const char* what);
void cuda_synchronize();
// Stream that device work is queued on: kernel launches, cuBLASLt calls and the asynchronous copies below (a
// cudaStream_t; nullptr is the legacy default stream). Graph capture needs a non-default stream. One per device and
// thread: the calls set and return the calling thread's for the current device.
void set_compute_stream(void* stream);
void* compute_stream();
// A graph of the work queued on a stream, for the current device: stream_create a stream to capture on (make it the
// compute stream while the work is queued), capture_begin, the work (queued, not run), capture_end (the graph;
// null when the region held something that cannot be captured), graph_instantiate, then graph_launch as often as
// wanted. The captured launches keep their arguments: the memory they name must still be the same.
void* stream_create();
// A stream that does not wait for the legacy default stream nor it for this one (work beside the compute stream,
// ordered by events only), and its release.
void* stream_create_nonblocking();
void stream_destroy(void* stream);
void capture_begin(void* stream);
void* capture_end(void* stream);
void* graph_instantiate(void* graph);
void graph_launch(void* exec, void* stream);
void graph_destroy(void* graph, void* exec);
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
// Queued device-to-host copy into page-locked memory, behind the work queued before it on the compute stream: the
// host reads `dst` only after the copy has run (an event recorded after it, waited for with event_synchronize).
void copy_device_to_host_async(void* dst, const void* src, size_t nbytes);
void zero_device(void* dst, size_t nbytes);
void zero_device_async(void* dst, size_t nbytes);  // queued on the compute stream
size_t cuda_free_bytes();
// A host array page-locked for every device (cudaHostRegisterPortable): queued copies from and into it run at the
// link's rate without a stage. host_unregister before the array is freed.
void host_register(void* data, size_t nbytes);
// The host waits for everything queued on a stream so far.
void stream_synchronize(void* stream);
void host_unregister(void* data);

// More than one device. A thread has a current device: allocations, launches on the legacy default stream and
// cuBLASLt handles belong to it. A pipeline that spans devices keeps one share of its state on each and switches
// around the work of a share; every device runs its own default stream, and the two are ordered by events.
int device_count();
int current_device();
void set_device(int device);
class DeviceScope {  // the calling thread's current device for the scope
 public:
  explicit DeviceScope(int device);
  ~DeviceScope();
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_;
};
void synchronize_device(int device);
// An event of the current device (a cudaEvent_t). event_record marks the point the current device's compute stream has
// reached; stream_wait_event makes the current device's compute stream wait for the event's last mark, whichever
// device recorded it. Neither blocks the host.
void* event_create();
void event_destroy(void* event);
void event_record(void* event);
void stream_wait_event(void* event);
void event_synchronize(void* event);  // the host waits for the event's last mark (from any thread)
// An event that keeps time (event_create's do not), and the milliseconds between two of their marks (both complete).
void* event_timed_create();
float event_elapsed_ms(void* start, void* end);
// Device memory to device memory across devices, queued on the current device's compute stream (the destination's,
// by convention); copy_peer is complete on return. enable_peer_access lets the two devices copy directly when the
// machine allows it (otherwise the driver stages the copy).
void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t nbytes);
void copy_peer(void* dst, int dst_device, const void* src, int src_device, size_t nbytes);
bool enable_peer_access(int a, int b);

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
  int device_ = -1;  // the device current at allocation: the buffer is freed there
};

}  // namespace flashrt_train
