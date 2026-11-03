#pragma once
// The host form a test or benchmark reproduces, from the environment (defaults: the public openpi π0.5 form):
//   FRT_TRAIN_OBJECTIVE    objective name (flow_matching; a private build may register others)
//   FRT_TRAIN_TEXT_TOKENS  tokenized prompt length the host pads to (200)
//   FRT_TRAIN_PROFILE      precision profile: openpi_bf16 | all_bf16 | f32_autocast
//   FRT_TRAIN_ADAMW        optimizer implementation the host runs: foreach | fused_bf16 | fused_fp32_master
//   FRT_TRAIN_MAX_GRAD_NORM  gradient clipping threshold (1.0); 0 = the host does not clip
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
  double max_grad_norm = 1.0;

  static HostForm from_env() {
    HostForm f;
    if (const char* v = std::getenv("FRT_TRAIN_OBJECTIVE")) f.objective = v;
    if (const char* v = std::getenv("FRT_TRAIN_TEXT_TOKENS")) f.config.text_tokens = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_SOFT_PROMPT")) f.config.soft_prompt_tokens = std::atoll(v);  // learned prompt tokens (0: none)
    if (const char* v = std::getenv("FRT_TRAIN_IMAGE_FRAMES")) f.config.image_frames = std::atoll(v);        // image history frames per camera (1: none)
    if (const char* v = std::getenv("FRT_TRAIN_MEM_ATTENTION_EVERY")) f.config.mem_attention_every = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_MEM_DROP_AFTER")) f.config.mem_drop_after = std::atoll(v);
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
      else if (a == "fused_fp32_master") f.adamw = AdamWImpl::kFusedFp32Master;
      else throw std::runtime_error("FRT_TRAIN_ADAMW: foreach | fused_bf16 | fused_fp32_master");
    }
    if (const char* v = std::getenv("FRT_TRAIN_MAX_GRAD_NORM")) f.max_grad_norm = std::atof(v);
    return f;
  }
  std::unique_ptr<pi05::Objective> make_objective() const {
    auto o = pi05::make_objective(objective);
    o->set_soft_prompt(config.soft_prompt_tokens);  // the soft prompt parameter joins the graph only when it is on
    return o;
  }
  AdamWConfig adamw_config() const {
    AdamWConfig c;
    c.impl = adamw;
    c.max_grad_norm = max_grad_norm;
    return c;
  }
  // The parameters outside the training graph: the architecture's and the objective's host's.
  static OutOfGraphFn out_of_graph_fn(const pi05::Objective& objective) {
    return [&objective](const std::string& name) { return pi05::out_of_graph(name) || objective.out_of_graph(name); };
  }
  std::string describe() const {
    return objective + ", " + std::to_string(config.text_tokens) + " text tokens, " +
           (config.profile == pi05::Profile::kAllBf16 ? "all_bf16" : config.profile == pi05::Profile::kF32MasterAutocast ? "f32_autocast" : "openpi_bf16") +
           ", adamw " +
           (adamw == AdamWImpl::kFusedBf16 ? "fused_bf16" : adamw == AdamWImpl::kFusedFp32Master ? "fused_fp32_master" : "foreach") +
           ", max_grad_norm " + std::to_string(max_grad_norm);
  }
};

}  // namespace flashrt_train
