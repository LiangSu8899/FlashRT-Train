#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace flashrt_train {
namespace {

// Minimal JSON reader for the safetensors header: objects, arrays, strings, integers.
class HeaderParser {
 public:
  HeaderParser(const char* begin, const char* end) : cur_(begin), end_(end) {}

  void parse(std::vector<SafetensorsEntry>& entries, std::map<std::string, std::string>& metadata) {
    expect('{');
    skip_ws();
    if (peek() == '}') {
      ++cur_;
      return;
    }
    while (true) {
      const std::string key = parse_string();
      expect(':');
      if (key == "__metadata__") {
        parse_metadata(metadata);
      } else {
        entries.push_back(parse_entry(key));
      }
      skip_ws();
      if (peek() == ',') {
        ++cur_;
        continue;
      }
      expect('}');
      break;
    }
  }

 private:
  const char* cur_;
  const char* end_;

  [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("safetensors header: ") + what); }

  void skip_ws() {
    while (cur_ < end_ && (*cur_ == ' ' || *cur_ == '\n' || *cur_ == '\r' || *cur_ == '\t')) ++cur_;
  }

  char peek() {
    skip_ws();
    if (cur_ >= end_) fail("unexpected end");
    return *cur_;
  }

  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    ++cur_;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (cur_ < end_ && *cur_ != '"') {
      if (*cur_ == '\\') {
        ++cur_;
        if (cur_ >= end_) fail("bad escape");
        switch (*cur_) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            if (end_ - cur_ < 5) fail("bad unicode escape");
            const unsigned code = std::stoul(std::string(cur_ + 1, cur_ + 5), nullptr, 16);
            if (code > 0x7f) fail("non-ascii unicode escape unsupported");
            out += static_cast<char>(code);
            cur_ += 4;
            break;
          }
          default: fail("bad escape");
        }
        ++cur_;
      } else {
        out += *cur_++;
      }
    }
    if (cur_ >= end_) fail("unterminated string");
    ++cur_;
    return out;
  }

  uint64_t parse_uint() {
    skip_ws();
    if (cur_ >= end_ || *cur_ < '0' || *cur_ > '9') fail("expected integer");
    uint64_t value = 0;
    while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') value = value * 10 + static_cast<uint64_t>(*cur_++ - '0');
    return value;
  }

  std::vector<uint64_t> parse_uint_array() {
    std::vector<uint64_t> out;
    expect('[');
    if (peek() == ']') {
      ++cur_;
      return out;
    }
    while (true) {
      out.push_back(parse_uint());
      if (peek() == ',') {
        ++cur_;
        continue;
      }
      expect(']');
      return out;
    }
  }

  void parse_metadata(std::map<std::string, std::string>& metadata) {
    expect('{');
    if (peek() == '}') {
      ++cur_;
      return;
    }
    while (true) {
      const std::string key = parse_string();
      expect(':');
      metadata[key] = parse_string();
      if (peek() == ',') {
        ++cur_;
        continue;
      }
      expect('}');
      return;
    }
  }

  SafetensorsEntry parse_entry(const std::string& name) {
    SafetensorsEntry entry{name, DType::F32, {}, 0, 0};
    bool have_dtype = false, have_shape = false, have_offsets = false;
    expect('{');
    while (true) {
      const std::string key = parse_string();
      expect(':');
      if (key == "dtype") {
        entry.dtype = dtype_from_safetensors(parse_string());
        have_dtype = true;
      } else if (key == "shape") {
        for (uint64_t d : parse_uint_array()) entry.shape.push_back(static_cast<int64_t>(d));
        have_shape = true;
      } else if (key == "data_offsets") {
        const auto offsets = parse_uint_array();
        if (offsets.size() != 2) fail("data_offsets must have two values");
        entry.begin = offsets[0];
        entry.end = offsets[1];
        have_offsets = true;
      } else {
        fail("unknown tensor field");
      }
      if (peek() == ',') {
        ++cur_;
        continue;
      }
      expect('}');
      break;
    }
    if (!have_dtype || !have_shape || !have_offsets) fail("incomplete tensor entry");
    return entry;
  }
};

}  // namespace

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot stat " + path);
  size_ = static_cast<size_t>(st.st_size);
  if (size_ < 8) throw std::runtime_error("file too small: " + path);
  void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
  map_ = static_cast<uint8_t*>(mapped);

  uint64_t header_len = 0;
  std::memcpy(&header_len, map_, sizeof(header_len));
  if (8 + header_len > size_) throw std::runtime_error("header exceeds file: " + path);
  data_start_ = 8 + header_len;
  const char* header = reinterpret_cast<const char*>(map_ + 8);
  HeaderParser(header, header + header_len).parse(entries_, metadata_);

  const uint64_t data_size = size_ - data_start_;
  for (size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    const uint64_t expected = static_cast<uint64_t>(numel(e.shape)) * dtype_size(e.dtype);
    if (e.end < e.begin || e.end > data_size || e.end - e.begin != expected) {
      throw std::runtime_error("inconsistent tensor extent: " + e.name);
    }
    index_[e.name] = i;
  }
}

SafetensorsFile::~SafetensorsFile() {
  if (map_) ::munmap(map_, size_);
  if (fd_ >= 0) ::close(fd_);
}

const SafetensorsEntry* SafetensorsFile::find(const std::string& name) const {
  const auto it = index_.find(name);
  return it == index_.end() ? nullptr : &entries_[it->second];
}

}  // namespace flashrt_train
