#pragma once
// The host form a test or benchmark reproduces, from the environment (defaults: the public openpi π0.5 form):
//   FRT_TRAIN_OBJECTIVE    objective name (flow_matching; a private build may register others)
//   FRT_TRAIN_TEXT_TOKENS  tokenized prompt length the host pads to (200)
//   FRT_TRAIN_PROFILE      precision profile: openpi_bf16 | all_bf16 | f32_autocast
//   FRT_TRAIN_ADAMW        optimizer implementation the host runs: foreach | fused_bf16
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "core/optimizer.h"
#include "models/pi05/config.h"
#include "models/pi05/objectives.h"

namespace flashrt_train {

struct HostForm {
  std::string objective = "flow_matching";
  pi05::Config config;
  AdamWImpl adamw = AdamWImpl::kForeach;

  static HostForm from_env() {
    HostForm f;
    if (const char* v = std::getenv("FRT_TRAIN_OBJECTIVE")) f.objective = v;
    if (const char* v = std::getenv("FRT_TRAIN_TEXT_TOKENS")) f.config.text_tokens = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_PROFILE")) {
      const std::string p = v;
      if (p == "openpi_bf16") f.config.profile = pi05::Profile::kOpenpiBf16;
      else if (p == "all_bf16") f.config.profile = pi05::Profile::kAllBf16;
      else if (p == "f32_autocast") f.config.profile = pi05::Profile::kF32MasterAutocast;
      else throw std::runtime_error("FRT_TRAIN_PROFILE: openpi_bf16 | all_bf16 | f32_autocast");
    }
    if (const char* v = std::getenv("FRT_TRAIN_ADAMW")) {
      const std::string a = v;
      if (a == "foreach") f.adamw = AdamWImpl::kForeach;
      else if (a == "fused_bf16") f.adamw = AdamWImpl::kFusedBf16;
      else throw std::runtime_error("FRT_TRAIN_ADAMW: foreach | fused_bf16");
    }
    return f;
  }
  std::unique_ptr<pi05::Objective> make_objective() const { return pi05::make_objective(objective); }
  // The parameters outside the training graph: the architecture's and the objective's host's.
  static OutOfGraphFn out_of_graph_fn(const pi05::Objective& objective) {
    return [&objective](const std::string& name) { return pi05::out_of_graph(name) || objective.out_of_graph(name); };
  }
  std::string describe() const {
    return objective + ", " + std::to_string(config.text_tokens) + " text tokens, " +
           (config.profile == pi05::Profile::kAllBf16 ? "all_bf16" : config.profile == pi05::Profile::kF32MasterAutocast ? "f32_autocast" : "openpi_bf16") +
           ", adamw " +
           (adamw == AdamWImpl::kFusedBf16 ? "fused_bf16" : "foreach");
  }
};

}  // namespace flashrt_train
