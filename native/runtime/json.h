// A small JSON value for the runtime's own files (a batch set's manifest, a training state's metadata, the log):
// parse and write, nothing more. Numbers are kept as written and read as the type asked for, so a 64-bit count or
// a CRC goes through exactly.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flashrt_train {
namespace runtime {

struct Json {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  std::string text;  // a number as written, or a string's characters
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;  // in the order written

  static Json null() { return Json{}; }
  static Json number(int64_t v) { return make(Kind::kNumber, std::to_string(v)); }
  static Json number(uint64_t v) { return make(Kind::kNumber, std::to_string(v)); }
  static Json number(double v);
  static Json string(const std::string& v) { return make(Kind::kString, v); }
  static Json array() { return make(Kind::kArray, ""); }
  static Json object() { return make(Kind::kObject, ""); }

  bool is(Kind k) const { return kind == k; }
  int64_t as_int() const { need(Kind::kNumber); return std::strtoll(text.c_str(), nullptr, 10); }
  uint64_t as_uint() const { need(Kind::kNumber); return std::strtoull(text.c_str(), nullptr, 10); }
  double as_double() const { need(Kind::kNumber); return std::strtod(text.c_str(), nullptr); }
  const std::string& as_string() const { need(Kind::kString); return text; }
  const Json* find(const std::string& key) const;
  const Json& at(const std::string& key) const;
  Json& set(const std::string& key, Json value);
  Json& push(Json value) { items.push_back(std::move(value)); return items.back(); }

  std::string dump() const;
  static Json parse(const std::string& text);
  static Json read_file(const std::string& path);

 private:
  static Json make(Kind k, std::string t) {
    Json j;
    j.kind = k;
    j.text = std::move(t);
    return j;
  }
  void need(Kind k) const {
    if (kind != k) throw std::runtime_error("json: a value of another kind than asked for");
  }
};

}  // namespace runtime
}  // namespace flashrt_train
