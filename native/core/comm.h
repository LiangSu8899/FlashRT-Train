#pragma once
// Data-parallel communication: the gradient buffers of every rank summed in place (NCCL). Built with NCCL when the
// headers are found (FRT_TRAIN_HAS_NCCL); otherwise every call reports that the build has no communicator.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/tensor.h"

namespace flashrt_train {

class Comm {
 public:
  static bool available();
  static size_t unique_id_bytes();
  // A new communicator id (rank 0 makes it; the host hands the bytes to every rank).
  static std::vector<uint8_t> unique_id();
  Comm(int world, int rank, const void* unique_id);
  ~Comm();
  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;
  int world() const { return world_; }
  int rank() const { return rank_; }
  // In-place sum over all ranks of `count` elements of `dtype` (bf16 or f32), on the compute stream. The sum of bf16
  // tensors rounds to bf16 as NCCL reduces them, the host's own accumulation-order noise.
  void all_reduce_sum(void* data, size_t count, DType dtype);
  void all_reduce_sum(void* data, size_t count, DType dtype, void* cuda_stream);  // on another stream (overlap)
  // In place over `world * count` elements at data: afterwards this rank's slice [rank * count, (rank + 1) * count) holds
  // the sum over all ranks (the other slices are undefined). Half the traffic of all_reduce_sum per rank.
  void reduce_scatter_sum(void* data, size_t count, DType dtype, void* cuda_stream);
  // In place over `world * count` elements at data: this rank's slice [rank * count, (rank + 1) * count) to every rank.
  void all_gather(void* data, size_t count, DType dtype, void* cuda_stream);
  // `root`'s `count` elements of `dtype` to every rank, in place, on `cuda_stream` (nullptr: the compute stream).
  void broadcast(void* data, size_t count, DType dtype, int root, void* cuda_stream = nullptr);
  // Several collectives issued as one (NCCL group).
  void group_begin();
  void group_end();
  // Every rank waits for every other (host side, through a tiny all-reduce).
  void barrier();

 private:
  int world_ = 1, rank_ = 0;
  void* comm_ = nullptr;  // ncclComm_t
  void* flag_ = nullptr;  // device scratch for barrier()
};

}  // namespace flashrt_train
