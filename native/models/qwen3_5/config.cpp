#include "models/qwen3_5/config.h"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace flashrt_train::qwen3_5 {
namespace {

// The text after `"key":` inside `text`, or empty. Keys are matched with their quotes, so "head_dim" does not match
// "linear_key_head_dim".
std::string value_of(const std::string& text, const std::string& key) {
  const std::string quoted = "\"" + key + "\"";
  size_t at = text.find(quoted);
  if (at == std::string::npos) return {};
  at = text.find(':', at + quoted.size());
  if (at == std::string::npos) return {};
  ++at;
  while (at < text.size() && (text[at] == ' ' || text[at] == '\n' || text[at] == '\t')) ++at;
  size_t end = at;
  if (text[at] == '[') {
    end = text.find(']', at);
    return end == std::string::npos ? std::string() : text.substr(at, end - at + 1);
  }
  while (end < text.size() && text[end] != ',' && text[end] != '}' && text[end] != '\n') ++end;
  return text.substr(at, end - at);
}

int64_t integer(const std::string& text, const std::string& key, int64_t fallback = -1) {
  const std::string v = value_of(text, key);
  if (v.empty() || v == "null") {
    if (fallback < 0) throw std::runtime_error("config.json: " + key + " is missing");
    return fallback;
  }
  return std::strtoll(v.c_str(), nullptr, 10);
}

double real(const std::string& text, const std::string& key, double fallback) {
  const std::string v = value_of(text, key);
  return v.empty() || v == "null" ? fallback : std::strtod(v.c_str(), nullptr);
}

}  // namespace

Config Config::load(const std::string& dir) {
  std::ifstream file(dir + "/config.json");
  if (!file) throw std::runtime_error("cannot open " + dir + "/config.json");
  std::stringstream buffer;
  buffer << file.rdbuf();
  std::string text = buffer.str();
  const size_t at = text.find("\"text_config\"");
  if (at != std::string::npos) {
    // the text decoder's object: up to the matching brace
    const size_t open = text.find('{', at);
    int depth = 0;
    size_t close = open;
    for (; close < text.size(); ++close) {
      if (text[close] == '{') ++depth;
      if (text[close] == '}' && --depth == 0) break;
    }
    text = text.substr(open, close - open + 1);
  }
  Config c;
  c.vocab = integer(text, "vocab_size");
  c.hidden = integer(text, "hidden_size");
  c.intermediate = integer(text, "intermediate_size");
  c.layers = integer(text, "num_hidden_layers");
  c.heads = integer(text, "num_attention_heads");
  c.kv_heads = integer(text, "num_key_value_heads");
  c.head_dim = integer(text, "head_dim", 256);
  c.key_heads = integer(text, "linear_num_key_heads");
  c.value_heads = integer(text, "linear_num_value_heads");
  c.conv_width = integer(text, "linear_conv_kernel_dim", 4);
  if (integer(text, "linear_key_head_dim", 128) != 128 || integer(text, "linear_value_head_dim", 128) != 128)
    throw std::runtime_error("config.json: the Gated DeltaNet kernels take head dimensions of 128");
  if (c.head_dim != 256) throw std::runtime_error("config.json: the attention kernel takes a head dimension of 256");
  c.norm_eps = static_cast<float>(real(text, "rms_norm_eps", 1e-6));
  c.rope_theta = real(text, "rope_theta", 1e7);
  c.partial_rotary = real(text, "partial_rotary_factor", 0.25);
  const std::string sections = value_of(text, "mrope_section");
  if (!sections.empty() && sections[0] == '[') {
    const char* p = sections.c_str() + 1;
    for (int i = 0; i < 3; ++i) {
      char* end = nullptr;
      c.mrope_section[i] = std::strtoll(p, &end, 10);
      p = end + 1;
    }
  }
  if (2 * (c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2]) != c.rotary_dim())
    throw std::runtime_error("config.json: mrope_section does not add up to half the rotated width");
  const std::string types = value_of(text, "layer_types");
  c.full_attention.assign(static_cast<size_t>(c.layers), 0);
  if (!types.empty() && types[0] == '[') {
    size_t pos = 0;
    for (int64_t i = 0; i < c.layers; ++i) {
      const size_t quote = types.find('"', pos);
      if (quote == std::string::npos) throw std::runtime_error("config.json: layer_types is shorter than num_hidden_layers");
      const size_t close = types.find('"', quote + 1);
      c.full_attention[static_cast<size_t>(i)] = types.substr(quote + 1, close - quote - 1) == "full_attention";
      pos = close + 1;
    }
  } else {
    for (int64_t i = 0; i < c.layers; ++i) c.full_attention[static_cast<size_t>(i)] = (i + 1) % 4 == 0;
  }
  if (c.value_heads % c.key_heads != 0 || c.heads % c.kv_heads != 0) throw std::runtime_error("config.json: head counts do not divide");
  return c;
}

}  // namespace flashrt_train::qwen3_5
