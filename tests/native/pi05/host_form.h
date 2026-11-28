#pragma once
// The host form a test or benchmark reproduces, from the environment (defaults: the public openpi π0.5 form):
//   FRT_TRAIN_OBJECTIVE    objective name (flow_matching; a private build may register others)
//   FRT_TRAIN_TEXT_TOKENS  tokenized prompt length the host pads to (200)
//   FRT_TRAIN_PROFILE      precision profile: openpi_bf16 | all_bf16 | f32_autocast | openpi_jax (models/pi05/profiles.h)
//   FRT_TRAIN_ADAMW        optimizer implementation the host runs: foreach | fused_bf16 | fused_fp32_master
//   FRT_TRAIN_MAX_GRAD_NORM  gradient clipping threshold (1.0); 0 = the host does not clip
//   FRT_TRAIN_FROZEN       comma-separated name fragments of the parameters the host freezes (none)
//   FRT_TRAIN_ADAPTER      a PEFT LoRA adapter directory: its pairs train, every base parameter is frozen (none)
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/adapter.h"
#include "core/optimizer.h"
#include "core/weights.h"
#include "models/pi05/config.h"
#include "models/pi05/objectives.h"

namespace flashrt_train {

struct HostForm {
  std::string objective = "flow_matching";
  pi05::Config config;
  AdamWImpl adamw = AdamWImpl::kForeach;
  double max_grad_norm = 1.0;
  std::vector<std::string> frozen;  // name fragments of frozen parameters
  std::string adapter;              // PEFT LoRA adapter directory ("" = none)

  static HostForm from_env() {
    HostForm f;
    if (const char* v = std::getenv("FRT_TRAIN_FROZEN")) {
      const std::string list = v;
      for (size_t at = 0; at <= list.size();) {
        const size_t comma = list.find(',', at);
        const std::string item = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (!item.empty()) f.frozen.push_back(item);
        if (comma == std::string::npos) break;
        at = comma + 1;
      }
    }
    if (const char* v = std::getenv("FRT_TRAIN_ADAPTER")) f.adapter = v;
    if (!f.adapter.empty()) f.config.lora_scaling = read_adapter(f.adapter).scaling;
    if (const char* v = std::getenv("FRT_TRAIN_OBJECTIVE")) f.objective = v;
    if (const char* v = std::getenv("FRT_TRAIN_TEXT_TOKENS")) f.config.text_tokens = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_SOFT_PROMPT")) f.config.soft_prompt_tokens = std::atoll(v);  // learned prompt tokens (0: none)
    if (const char* v = std::getenv("FRT_TRAIN_IMAGE_FRAMES")) f.config.image_frames = std::atoll(v);        // image history frames per camera (1: none)
    if (const char* v = std::getenv("FRT_TRAIN_MEM_ATTENTION_EVERY")) f.config.mem_attention_every = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_MEM_DROP_AFTER")) f.config.mem_drop_after = std::atoll(v);
    if (const char* v = std::getenv("FRT_TRAIN_PROFILE")) f.config.profile = pi05::parse_profile(v);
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
  // The parameters outside the training graph: the architecture's, the objective's host's, and the form's frozen ones
  // (every base parameter with an adapter).
  OutOfGraphFn out_of_graph_fn(const pi05::Objective& objective) const {
    const std::vector<std::string> fragments = frozen;
    const bool has_adapter = !adapter.empty();
    return [&objective, fragments, has_adapter](const std::string& name) {
      if (pi05::out_of_graph(name) || objective.out_of_graph(name)) return true;
      if (is_adapter_param(name)) return false;
      if (has_adapter) return true;
      for (const std::string& fragment : fragments) {
        if (name.find(fragment) != std::string::npos) return true;
      }
      return false;
    };
  }
  // The checkpoint (and the adapter) under this form's profile and training graph.
  ModelWeights load_weights(const std::string& checkpoint, const pi05::Objective& objective) const {
    std::vector<std::string> adapters;
    if (!adapter.empty()) adapters.push_back(read_adapter(adapter).weights);
    return ModelWeights::load(checkpoint, out_of_graph_fn(objective), pi05::param_dtype_fn(config.profile), 64, pi05::shadow_fn(config.profile),
                              adapters);
  }
  std::string describe() const {
    std::string s = objective + ", " + std::to_string(config.text_tokens) + " text tokens, " + pi05::profile_name(config.profile) + ", adamw " +
                    (adamw == AdamWImpl::kFusedBf16 ? "fused_bf16" : adamw == AdamWImpl::kFusedFp32Master ? "fused_fp32_master" : "foreach") +
                    ", max_grad_norm " + std::to_string(max_grad_norm);
    for (const std::string& f : frozen) s += ", frozen '" + f + "'";
    if (!adapter.empty()) s += ", adapter " + adapter + " (scaling " + std::to_string(config.lora_scaling) + ")";
    return s;
  }
};

}  // namespace flashrt_train
