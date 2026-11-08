#include "core/adapter.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <sys/stat.h>

namespace flashrt_train {
namespace {

bool is_directory(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string read_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("adapter: cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// The raw JSON value after `"key":` (up to the next ',' or '}' at depth 0), or "" when the key is absent. Enough for
// PEFT's flat adapter_config.json; strings keep their quotes.
std::string json_value(const std::string& text, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  size_t pos = text.find(needle);
  while (pos != std::string::npos) {
    size_t i = pos + needle.size();
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
    if (i < text.size() && text[i] == ':') {
      ++i;
      while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
      size_t j = i;
      int depth = 0;
      bool in_string = false;
      for (; j < text.size(); ++j) {
        const char c = text[j];
        if (in_string) {
          if (c == '\\') ++j;
          else if (c == '"') in_string = false;
          continue;
        }
        if (c == '"') in_string = true;
        else if (c == '[' || c == '{') ++depth;
        else if (c == ']' || c == '}') {
          if (depth == 0) break;
          --depth;
        } else if (c == ',' && depth == 0) break;
      }
      std::string value = text.substr(i, j - i);
      while (!value.empty() && (value.back() == ' ' || value.back() == '\n' || value.back() == '\r' || value.back() == '\t')) value.pop_back();
      return value;
    }
    pos = text.find(needle, pos + 1);
  }
  return "";
}

bool json_false_or_absent(const std::string& text, const std::string& key) {
  const std::string v = json_value(text, key);
  return v.empty() || v == "false" || v == "null";
}

}  // namespace

std::string adapter_param_name(const std::string& name) {
  std::string n = name;
  const std::string prefix = "base_model.model.";
  if (n.compare(0, prefix.size(), prefix) == 0) n = n.substr(prefix.size());
  for (const char* factor : {".lora_A.", ".lora_B."}) {
    const size_t at = n.find(factor);
    if (at == std::string::npos) continue;
    // "<linear>.lora_A.<adapter>.weight" (a module tree) -> "<linear>.lora_A.weight" (a saved adapter)
    const size_t rest = at + std::string(factor).size();
    const size_t dot = n.find('.', rest);
    if (dot != std::string::npos && n.compare(rest, std::string::npos, "weight") != 0) n = n.substr(0, rest) + n.substr(dot + 1);
  }
  return n;
}

AdapterSpec read_adapter(const std::string& path) {
  std::string dir = path, weights = path;
  if (is_directory(path)) {
    weights = path + "/adapter_model.safetensors";
  } else {
    const size_t slash = path.rfind('/');
    dir = slash == std::string::npos ? "." : path.substr(0, slash);
  }
  const std::string config = read_file(dir + "/adapter_config.json");
  AdapterSpec spec;
  spec.weights = weights;
  const std::string type = json_value(config, "peft_type");
  if (type != "\"LORA\"") throw std::runtime_error("adapter: peft_type " + (type.empty() ? std::string("missing") : type) + " (only LORA)");
  const std::string r = json_value(config, "r"), alpha = json_value(config, "lora_alpha");
  if (r.empty() || alpha.empty()) throw std::runtime_error("adapter: r and lora_alpha are required in adapter_config.json");
  spec.r = std::stoll(r);
  spec.alpha = std::stod(alpha);
  if (spec.r <= 0) throw std::runtime_error("adapter: r must be positive");
  const std::string dropout = json_value(config, "lora_dropout");
  if (!dropout.empty() && std::stod(dropout) != 0.0) throw std::runtime_error("adapter: lora_dropout must be 0 (the training step has no dropout)");
  for (const char* flag : {"use_rslora", "use_dora", "fan_in_fan_out", "lora_bias"}) {
    if (!json_false_or_absent(config, flag)) throw std::runtime_error(std::string("adapter: ") + flag + " is not supported");
  }
  const std::string saved = json_value(config, "modules_to_save");
  if (!(saved.empty() || saved == "null" || saved == "[]")) throw std::runtime_error("adapter: modules_to_save is not supported (freeze or train whole parameters instead)");
  for (const char* key : {"rank_pattern", "alpha_pattern"}) {
    const std::string v = json_value(config, key);
    if (!(v.empty() || v == "null" || v == "{}")) throw std::runtime_error(std::string("adapter: ") + key + " is not supported (one rank for every target)");
  }
  spec.scaling = spec.alpha / static_cast<double>(spec.r);
  return spec;
}

}  // namespace flashrt_train
