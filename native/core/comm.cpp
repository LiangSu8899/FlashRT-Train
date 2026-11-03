#include "core/comm.h"

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "core/cuda_buffer.h"

#ifdef FRT_TRAIN_HAS_NCCL
#include <nccl.h>
#endif

namespace flashrt_train {

#ifdef FRT_TRAIN_HAS_NCCL
namespace {
void check_nccl(ncclResult_t r, const char* what) {
  if (r != ncclSuccess) throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(r));
}
}  // namespace

bool Comm::available() { return true; }
size_t Comm::unique_id_bytes() { return sizeof(ncclUniqueId); }

std::vector<uint8_t> Comm::unique_id() {
  ncclUniqueId id;
  check_nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
  std::vector<uint8_t> bytes(sizeof(id));
  std::memcpy(bytes.data(), &id, sizeof(id));
  return bytes;
}

Comm::Comm(int world, int rank, const void* unique_id) : world_(world), rank_(rank) {
  if (world < 1 || rank < 0 || rank >= world) throw std::runtime_error("Comm: rank out of range");
  ncclUniqueId id;
  std::memcpy(&id, unique_id, sizeof(id));
  ncclComm_t comm = nullptr;
  check_nccl(ncclCommInitRank(&comm, world, id, rank), "ncclCommInitRank");
  comm_ = comm;
  check_cuda(cudaMalloc(&flag_, 16), "cudaMalloc comm flag");
}

Comm::~Comm() {
  if (comm_) ncclCommDestroy(static_cast<ncclComm_t>(comm_));
  if (flag_) cudaFree(flag_);
}

void Comm::all_reduce_sum(void* data, size_t count, DType dtype) { all_reduce_sum(data, count, dtype, compute_stream()); }

namespace {
ncclDataType_t nccl_type(DType dtype, const char* what) {
  switch (dtype) {
    case DType::BF16: return ncclBfloat16;
    case DType::F32: return ncclFloat32;
    case DType::F64: return ncclFloat64;
    default: throw std::runtime_error(std::string(what) + ": bf16, f32 or f64 only");
  }
}
}  // namespace

void Comm::all_reduce_sum(void* data, size_t count, DType dtype, void* cuda_stream) {
  if (world_ == 1 || count == 0) return;
  check_nccl(ncclAllReduce(data, data, count, nccl_type(dtype, "Comm::all_reduce_sum"), ncclSum, static_cast<ncclComm_t>(comm_),
                           static_cast<cudaStream_t>(cuda_stream)),
             "ncclAllReduce");
}

void Comm::reduce_scatter_sum(void* data, size_t count, DType dtype, void* cuda_stream) {
  if (world_ == 1 || count == 0) return;
  char* recv = static_cast<char*>(data) + static_cast<size_t>(rank_) * count * dtype_size(dtype);
  check_nccl(ncclReduceScatter(data, recv, count, nccl_type(dtype, "Comm::reduce_scatter_sum"), ncclSum, static_cast<ncclComm_t>(comm_),
                               static_cast<cudaStream_t>(cuda_stream)),
             "ncclReduceScatter");
}

void Comm::all_gather(void* data, size_t count, DType dtype, void* cuda_stream) {
  if (world_ == 1 || count == 0) return;
  const char* send = static_cast<const char*>(data) + static_cast<size_t>(rank_) * count * dtype_size(dtype);
  check_nccl(ncclAllGather(send, data, count, nccl_type(dtype, "Comm::all_gather"), static_cast<ncclComm_t>(comm_), static_cast<cudaStream_t>(cuda_stream)),
             "ncclAllGather");
}

void Comm::broadcast(void* data, size_t count, DType dtype, int root, void* cuda_stream) {
  if (world_ == 1 || count == 0) return;
  ncclDataType_t t;
  if (dtype == DType::BF16) {
    t = ncclBfloat16;
  } else if (dtype == DType::F32) {
    t = ncclFloat32;
  } else {
    throw std::runtime_error("Comm::broadcast: bf16 or f32 only");
  }
  cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream ? cuda_stream : compute_stream());
  check_nccl(ncclBroadcast(data, data, count, t, root, static_cast<ncclComm_t>(comm_), stream), "ncclBroadcast");
}

void Comm::group_begin() { check_nccl(ncclGroupStart(), "ncclGroupStart"); }
void Comm::group_end() { check_nccl(ncclGroupEnd(), "ncclGroupEnd"); }

void Comm::barrier() {
  if (world_ == 1) return;
  check_nccl(ncclAllReduce(flag_, flag_, 1, ncclFloat32, ncclSum, static_cast<ncclComm_t>(comm_), static_cast<cudaStream_t>(compute_stream())),
             "ncclAllReduce barrier");
  cuda_synchronize();
}
#else
bool Comm::available() { return false; }
size_t Comm::unique_id_bytes() { return 0; }
std::vector<uint8_t> Comm::unique_id() { throw std::runtime_error("this build has no NCCL"); }
Comm::Comm(int, int, const void*) { throw std::runtime_error("this build has no NCCL"); }
Comm::~Comm() = default;
void Comm::all_reduce_sum(void*, size_t, DType) { throw std::runtime_error("this build has no NCCL"); }
void Comm::all_reduce_sum(void*, size_t, DType, void*) { throw std::runtime_error("this build has no NCCL"); }
void Comm::reduce_scatter_sum(void*, size_t, DType, void*) { throw std::runtime_error("this build has no NCCL"); }
void Comm::all_gather(void*, size_t, DType, void*) { throw std::runtime_error("this build has no NCCL"); }
void Comm::broadcast(void*, size_t, DType, int, void*) { throw std::runtime_error("this build has no NCCL"); }
void Comm::group_begin() {}
void Comm::group_end() {}
void Comm::barrier() {}
#endif

}  // namespace flashrt_train
