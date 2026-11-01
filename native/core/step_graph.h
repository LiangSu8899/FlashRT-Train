#pragma once

#include <functional>

namespace flashrt_train {

// A device graph of one training step's forward + backward: a dedicated stream becomes the compute stream, one capture
// records the work a callback queues, and each launch replays it. Captured work does not run at capture time (launch
// after capturing). The callback must only queue device work on the compute stream: no synchronization, device
// allocation or host reads; the tensors it touches must be at the same addresses for every launch.
class StepGraph {
 public:
  StepGraph();
  ~StepGraph();
  StepGraph(const StepGraph&) = delete;
  StepGraph& operator=(const StepGraph&) = delete;

  void capture(const std::function<void()>& queue_work);
  // Queues the captured work on the stream and returns without waiting.
  void launch();
  bool captured() const { return exec_ != nullptr; }

 private:
  void* stream_ = nullptr;  // cudaStream_t
  void* graph_ = nullptr;   // cudaGraph_t
  void* exec_ = nullptr;    // cudaGraphExec_t
};

}  // namespace flashrt_train
