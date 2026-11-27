#include "runtime/json.h"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace flashrt_train {
namespace runtime {

namespace {

struct Parser {
  const std::string& s;
  size_t at = 0;

  [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(at)); }
  void skip() {
    while (at < s.size() && (s[at] == ' ' || s[at] == '\n' || s[at] == '\t' || s[at] == '\r')) ++at;
  }
  bool take(char c) {
    skip();
    if (at < s.size() && s[at] == c) {
      ++at;
      return true;
    }
    return false;
  }
  void expect(char c) {
    if (!take(c)) fail("unexpected character");
  }
  std::string string() {
    expect('"');
    std::string out;
    while (at < s.size() && s[at] != '"') {
      char c = s[at++];
      if (c == '\\') {
        if (at >= s.size()) fail("unfinished escape");
        c = s[at++];
        switch (c) {
          case 'n': c = '\n'; break;
          case 't': c = '\t'; break;
          case 'r': c = '\r'; break;
          case 'b': c = '\b'; break;
          case 'f': c = '\f'; break;
          case 'u': {  // the Basic Latin range is all these files use
            if (at + 4 > s.size()) fail("unfinished \\u escape");
            const unsigned long code = std::strtoul(s.substr(at, 4).c_str(), nullptr, 16);
            at += 4;
            if (code > 0x7f) fail("a \\u escape beyond ASCII");
            c = static_cast<char>(code);
            break;
          }
          default: break;  // the character itself: quote, backslash, slash
        }
      }
      out.push_back(c);
    }
    if (at >= s.size()) fail("unfinished string");
    ++at;
    return out;
  }
  Json value() {
    skip();
    if (at >= s.size()) fail("no value");
    const char c = s[at];
    if (c == '{') {
      ++at;
      Json j = Json::object();
      if (take('}')) return j;
      do {
        skip();
        std::string key = string();
        expect(':');
        j.fields.emplace_back(std::move(key), value());
      } while (take(','));
      expect('}');
      return j;
    }
    if (c == '[') {
      ++at;
      Json j = Json::array();
      if (take(']')) return j;
      do {
        j.items.push_back(value());
      } while (take(','));
      expect(']');
      return j;
    }
    if (c == '"') return Json::string(string());
    if (s.compare(at, 4, "true") == 0 || s.compare(at, 5, "false") == 0) {
      Json j;
      j.kind = Json::Kind::kBool;
      j.boolean = c == 't';
      at += j.boolean ? 4 : 5;
      return j;
    }
    if (s.compare(at, 4, "null") == 0) {
      at += 4;
      return Json::null();
    }
    const size_t begin = at;
    while (at < s.size() && (std::isdigit(static_cast<unsigned char>(s[at])) || s[at] == '-' || s[at] == '+' || s[at] == '.' || s[at] == 'e' || s[at] == 'E'))
      ++at;
    if (at == begin) fail("unexpected character");
    Json j;
    j.kind = Json::Kind::kNumber;
    j.text = s.substr(begin, at - begin);
    return j;
  }
};

void write_string(const std::string& v, std::string& out) {
  out.push_back('"');
  for (const char c : v) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
}

void write(const Json& j, std::string& out) {
  switch (j.kind) {
    case Json::Kind::kNull: out += "null"; break;
    case Json::Kind::kBool: out += j.boolean ? "true" : "false"; break;
    case Json::Kind::kNumber: out += j.text; break;
    case Json::Kind::kString: write_string(j.text, out); break;
    case Json::Kind::kArray:
      out.push_back('[');
      for (size_t i = 0; i < j.items.size(); ++i) {
        if (i) out += ", ";
        write(j.items[i], out);
      }
      out.push_back(']');
      break;
    case Json::Kind::kObject:
      out.push_back('{');
      for (size_t i = 0; i < j.fields.size(); ++i) {
        if (i) out += ", ";
        write_string(j.fields[i].first, out);
        out += ": ";
        write(j.fields[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

}  // namespace

Json Json::number(double v) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);  // a double read back is the double written
  return make(Kind::kNumber, buf);
}

const Json* Json::find(const std::string& key) const {
  need(Kind::kObject);
  for (const auto& f : fields)
    if (f.first == key) return &f.second;
  return nullptr;
}

const Json& Json::at(const std::string& key) const {
  const Json* j = find(key);
  if (!j) throw std::runtime_error("json: no field \"" + key + "\"");
  return *j;
}

Json& Json::set(const std::string& key, Json value) {
  need(Kind::kObject);
  for (auto& f : fields)
    if (f.first == key) {
      f.second = std::move(value);
      return f.second;
    }
  fields.emplace_back(key, std::move(value));
  return fields.back().second;
}

std::string Json::dump() const {
  std::string out;
  write(*this, out);
  return out;
}

Json Json::parse(const std::string& text) {
  Parser p{text};
  Json j = p.value();
  p.skip();
  if (p.at != text.size()) p.fail("characters after the value");
  return j;
}

Json Json::read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream text;
  text << f.rdbuf();
  return parse(text.str());
}

}  // namespace runtime
}  // namespace flashrt_train
