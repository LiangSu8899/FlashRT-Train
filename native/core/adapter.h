#pragma once

#include <cstdint>
#include <string>

namespace flashrt_train {

// A PEFT LoRA adapter as the host saves it (`PeftModel.save_pretrained`): adapter_config.json next to
// adapter_model.safetensors. The engine loads the low-rank pairs as parameters of their own (fp32, as PEFT holds them over
// a bf16 model), freezes the base model, and runs each adapted linear as the host does: y = base(x) + B(A(x)) * alpha / r
// in fp32, rounded to the base output's dtype.
struct AdapterSpec {
  std::string weights;  // the adapter's safetensors file
  int64_t r = 0;
  double alpha = 0.0;
  double scaling = 1.0;  // alpha / r, PEFT's `scaling`
};

// Reads the adapter at `path` (its directory, or its safetensors file with adapter_config.json beside it). Throws on a
// configuration the engine does not reproduce: dropout, rsLoRA, DoRA, bias on the adapter, modules_to_save.
AdapterSpec read_adapter(const std::string& path);

// The engine's name of an adapter tensor: PEFT's "base_model.model." prefix and the adapter-name segment removed, so the
// pair of a linear stored as "<linear>.weight" is "<linear>.lora_A.weight" and "<linear>.lora_B.weight".
std::string adapter_param_name(const std::string& name);
// Whether a parameter name is one of an adapter's low-rank factors.
inline bool is_adapter_param(const std::string& name) { return name.find(".lora_A.") != std::string::npos || name.find(".lora_B.") != std::string::npos; }

}  // namespace flashrt_train
