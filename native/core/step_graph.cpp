#include "core/step_graph.h"

#include <cuda_runtime_api.h>

#include <stdexcept>

#include "core/cuda_buffer.h"

namespace flashrt_train {

StepGraph::StepGraph() {
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  stream_ = stream;
  set_compute_stream(stream);
}

StepGraph::~StepGraph() {
  const auto stream = static_cast<cudaStream_t>(stream_);
  cudaStreamSynchronize(stream);
  if (exec_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec_));
  if (graph_) cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
  if (compute_stream() == stream_) set_compute_stream(nullptr);
  cudaStreamDestroy(stream);
}

void StepGraph::capture(const std::function<void()>& queue_work) {
  if (exec_) throw std::runtime_error("StepGraph::capture: already captured");
  const auto stream = static_cast<cudaStream_t>(stream_);
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");  // earlier uploads run before the capture
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
  try {
    queue_work();
  } catch (...) {
    cudaGraph_t discarded = nullptr;
    cudaStreamEndCapture(stream, &discarded);
    if (discarded) cudaGraphDestroy(discarded);
    throw;
  }
  cudaGraph_t graph = nullptr;
  check_cuda(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
  if (!graph) throw std::runtime_error("StepGraph::capture: capture invalidated (an operation in the region cannot be captured)");
  graph_ = graph;
  cudaGraphExec_t exec = nullptr;
  check_cuda(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
  exec_ = exec;
  check_cuda(cudaGraphUpload(exec, stream), "cudaGraphUpload");
}

void StepGraph::launch() {
  if (!exec_) throw std::runtime_error("StepGraph::launch: nothing captured");
  check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec_), static_cast<cudaStream_t>(stream_)), "cudaGraphLaunch");
}

}  // namespace flashrt_train
