#include "core/cuda_buffer.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace flashrt_train {

void check_cuda(int status, const char* what) {
  if (status != 0) {
    const char* name = cudaGetErrorName(static_cast<cudaError>(status));
    throw std::runtime_error(std::string(what) + " failed: " + (name ? name : "unknown cuda error"));
  }
}

void cuda_synchronize() { check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

namespace {
// One compute stream a device and a thread: the thread's current device's is the one in use (two devices can each
// capture a graph, and two threads that run two decoders on one device each queue their work on their own stream:
// a thread that sets a stream, for a capture or a side stream, does not move another's work onto it).
constexpr int kStreamDevices = 64;
thread_local cudaStream_t g_compute_streams[kStreamDevices] = {};
int stream_slot() {
  int device = 0;
  cudaGetDevice(&device);
  return device >= 0 && device < kStreamDevices ? device : 0;
}
}  // namespace

void set_compute_stream(void* stream) { g_compute_streams[stream_slot()] = static_cast<cudaStream_t>(stream); }
void* compute_stream() { return g_compute_streams[stream_slot()]; }

void* stream_create() {
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  return stream;
}
void* stream_create_nonblocking() {
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
  return stream;
}
void stream_destroy(void* stream) {
  if (stream != nullptr) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}
void capture_begin(void* stream) {
  check_cuda(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed), "cudaStreamBeginCapture");
}
void* capture_end(void* stream) {
  cudaGraph_t graph = nullptr;
  const cudaError status = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
  if (status != cudaSuccess) {
    cudaGetLastError();
    if (graph != nullptr) cudaGraphDestroy(graph);
    return nullptr;
  }
  return graph;
}
void* graph_instantiate(void* graph) {
  cudaGraphExec_t exec = nullptr;
  check_cuda(cudaGraphInstantiate(&exec, static_cast<cudaGraph_t>(graph), 0), "cudaGraphInstantiate");
  return exec;
}
void graph_launch(void* exec, void* stream) {
  check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)), "cudaGraphLaunch");
}
void graph_destroy(void* graph, void* exec) {
  if (exec != nullptr) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
  if (graph != nullptr) cudaGraphDestroy(static_cast<cudaGraph_t>(graph));
}

void copy_host_to_device(void* dst, const void* src, size_t nbytes) {
  check_cuda(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

void copy_device_to_host(void* dst, const void* src, size_t nbytes) {
  if (const cudaStream_t stream = static_cast<cudaStream_t>(compute_stream())) check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");  // work queued before the read
  check_cuda(cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

// Queued on the compute stream like every kernel and cuBLAS call (cudaMemcpy would block the host until the device
// catches up, turning each per-sample copy into a synchronization point). Host reads go through the D2H copy, which
// synchronizes.
void copy_device_to_device(void* dst, const void* src, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpyAsync D2D");
}

void copy_bytes(void* dst, const void* src, size_t nbytes) {
  if (!nbytes) return;
  check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDefault, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpyAsync");
  check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(compute_stream())), "cudaStreamSynchronize");
}

void copy_device_to_device_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) {
  if (width && rows) {
    check_cuda(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpy2DAsync D2D");
  }
}

void copy_host_to_device_async(void* dst, const void* src, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpyAsync H2D");
}

void copy_device_to_host_async(void* dst, const void* src, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpyAsync D2H");
}

void host_register(void* data, size_t nbytes) {
  if (data != nullptr && nbytes > 0) check_cuda(cudaHostRegister(data, nbytes, cudaHostRegisterPortable), "cudaHostRegister");
}

void stream_synchronize(void* stream) { check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "cudaStreamSynchronize"); }

void host_unregister(void* data) {
  if (data != nullptr) cudaHostUnregister(data);  // (at the end of the array's use: an error leaves nothing to undo)
}

void zero_device(void* dst, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemset(dst, 0, nbytes), "cudaMemset");
}

void zero_device_async(void* dst, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemsetAsync(dst, 0, nbytes, static_cast<cudaStream_t>(compute_stream())), "cudaMemsetAsync");
}

PinnedBuffer::PinnedBuffer(size_t nbytes) : nbytes_(nbytes) {
  if (nbytes_ > 0) check_cuda(cudaHostAlloc(&ptr_, nbytes_, cudaHostAllocDefault), "cudaHostAlloc");
}

PinnedBuffer::~PinnedBuffer() { reset(); }

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), nbytes_(std::exchange(other.nbytes_, 0)) {}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = std::exchange(other.ptr_, nullptr);
    nbytes_ = std::exchange(other.nbytes_, 0);
  }
  return *this;
}

void PinnedBuffer::reset() {
  if (ptr_) cudaFreeHost(ptr_);
  ptr_ = nullptr;
  nbytes_ = 0;
}

size_t cuda_free_bytes() {
  size_t free_bytes = 0, total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  return free_bytes;
}

int device_count() {
  int n = 0;
  check_cuda(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
  return n;
}

int current_device() {
  int d = 0;
  check_cuda(cudaGetDevice(&d), "cudaGetDevice");
  return d;
}

void set_device(int device) { check_cuda(cudaSetDevice(device), "cudaSetDevice"); }

DeviceScope::DeviceScope(int device) : previous_(current_device()) {
  if (device != previous_) set_device(device);
}

DeviceScope::~DeviceScope() {
  int now = previous_;
  if (cudaGetDevice(&now) == cudaSuccess && now != previous_) cudaSetDevice(previous_);
}

void synchronize_device(int device) {
  DeviceScope scope(device);
  cuda_synchronize();
}

void* event_create() {
  cudaEvent_t e = nullptr;
  check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
  return e;
}

void event_destroy(void* event) {
  if (event) cudaEventDestroy(static_cast<cudaEvent_t>(event));
}

void event_record(void* event) { check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(compute_stream())), "cudaEventRecord"); }

void stream_wait_event(void* event) { check_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream()), static_cast<cudaEvent_t>(event), 0), "cudaStreamWaitEvent"); }

void event_synchronize(void* event) { check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)), "cudaEventSynchronize"); }

void* event_timed_create() {
  cudaEvent_t e = nullptr;
  check_cuda(cudaEventCreate(&e), "cudaEventCreate");
  return e;
}

float event_elapsed_ms(void* start, void* end) {
  float ms = 0.0f;
  check_cuda(cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(end)), "cudaEventElapsedTime");
  return ms;
}

void copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, nbytes, static_cast<cudaStream_t>(compute_stream())), "cudaMemcpyPeerAsync");
}

void copy_peer(void* dst, int dst_device, const void* src, int src_device, size_t nbytes) {
  if (nbytes) check_cuda(cudaMemcpyPeer(dst, dst_device, src, src_device, nbytes), "cudaMemcpyPeer");
}

bool enable_peer_access(int a, int b) {
  if (a == b) return true;
  int ab = 0, ba = 0;
  check_cuda(cudaDeviceCanAccessPeer(&ab, a, b), "cudaDeviceCanAccessPeer");
  check_cuda(cudaDeviceCanAccessPeer(&ba, b, a), "cudaDeviceCanAccessPeer");
  if (!ab || !ba) return false;
  for (const auto& [from, to] : {std::pair<int, int>{a, b}, std::pair<int, int>{b, a}}) {
    DeviceScope scope(from);
    const cudaError status = cudaDeviceEnablePeerAccess(to, 0);
    if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) check_cuda(status, "cudaDeviceEnablePeerAccess");
    cudaGetLastError();  // "already enabled" is left as the thread's last error otherwise
  }
  return true;
}

DeviceBuffer::DeviceBuffer(size_t nbytes) : nbytes_(nbytes) {
  if (nbytes_ > 0) {
    const cudaError status = cudaMalloc(&ptr_, nbytes_);
    if (status != cudaSuccess) {  // what was asked for, and what the device had
      cudaGetLastError();
      ptr_ = nullptr;
      int device = -1;
      size_t free_bytes = 0, total_bytes = 0;
      cudaGetDevice(&device);
      cudaMemGetInfo(&free_bytes, &total_bytes);
      const char* name = cudaGetErrorName(status);
      throw std::runtime_error(std::string("cudaMalloc failed: ") + (name ? name : "unknown cuda error") + " (" + std::to_string(nbytes_) + " bytes on device " +
                               std::to_string(device) + "; " + std::to_string(free_bytes) + " of " + std::to_string(total_bytes) + " bytes free)");
    }
    cudaGetDevice(&device_);
  }
}

DeviceBuffer::~DeviceBuffer() { reset(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), nbytes_(std::exchange(other.nbytes_, 0)), device_(std::exchange(other.device_, -1)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = std::exchange(other.ptr_, nullptr);
    nbytes_ = std::exchange(other.nbytes_, 0);
    device_ = std::exchange(other.device_, -1);
  }
  return *this;
}

void DeviceBuffer::reset() {
  if (ptr_) {
    int now = device_;
    cudaGetDevice(&now);
    if (now != device_ && device_ >= 0) {
      cudaSetDevice(device_);
      cudaFree(ptr_);
      cudaSetDevice(now);
    } else {
      cudaFree(ptr_);
    }
  }
  ptr_ = nullptr;
  nbytes_ = 0;
  device_ = -1;
}

}  // namespace flashrt_train
