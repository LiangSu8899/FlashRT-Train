#include "runtime/state.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace flashrt_train {
namespace runtime {

namespace {

const char* const kFormat = "flashrt_train.state/1";
const char* const kKinds[] = {"exp_avg", "exp_avg_sq", "master"};  // a state's name in the files; its index is the engine's number
constexpr size_t kChunk = size_t{64} << 20;

void check(int code, const char* what) {
  if (code != 0) throw std::runtime_error(std::string(what) + ": " + frt_last_error());
}

struct Param {
  int64_t index;
  std::string name;
  size_t nbytes;
  int dtype;
  std::vector<int64_t> shape;
};

// The parameters a run changes: those with a gradient.
std::vector<Param> trained(frt_trainer* trainer, bool all = false) {
  std::vector<Param> out;
  for (int64_t i = 0, n = frt_trainer_param_count(trainer); i < n; ++i) {
    frt_param_info info;
    check(frt_trainer_param_info(trainer, i, &info), "parameter info");
    if (!all && !info.grad) continue;
    const size_t width = info.dtype == FRT_BF16 ? 2 : (info.dtype == FRT_F32 ? 4 : 8);
    out.push_back({i, info.name, static_cast<size_t>(info.numel) * width, info.dtype, std::vector<int64_t>(info.shape, info.shape + info.ndim)});
  }
  return out;
}

struct File {
  FILE* f = nullptr;
  explicit File(const std::string& path, const char* mode) : f(std::fopen(path.c_str(), mode)) {
    if (!f) throw std::runtime_error("cannot open " + path);
  }
  ~File() {
    if (f) std::fclose(f);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
};

void commit(File& file, const std::string& tmp, const std::string& path) {
  if (std::fflush(file.f) != 0 || fsync(fileno(file.f)) != 0) throw std::runtime_error("cannot write " + tmp);
  std::fclose(file.f);
  file.f = nullptr;
  if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
}

std::string rank_file(const std::string& directory, int rank, const char* ext) {
  return directory + "/state.rank" + std::to_string(rank) + "." + ext;
}

}  // namespace

uint32_t crc32(const void* data, size_t nbytes, uint32_t crc) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    ready = true;
  }
  crc = ~crc;
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < nbytes; ++i) crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
  return ~crc;
}

void save_state(frt_trainer* trainer, const std::string& directory, const Json& extra, int rank, int world) {
  std::filesystem::create_directories(directory);
  std::vector<unsigned char> buffer(kChunk);
  Json sizes = Json::object(), pieces = Json::array();
  const std::string path = rank_file(directory, rank, "bin");
  uint64_t offset = 0;
  {
    File file(path + ".tmp", "wb");
    const auto put = [&](const char* kind, const Param& p, uint64_t lo, uint64_t hi, const auto& read) {
      uint32_t crc = 0;
      const uint64_t begin = offset;
      for (uint64_t at = lo; at < hi; at += kChunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, hi - at));
        read(at, buffer.data(), n);
        crc = crc32(buffer.data(), n, crc);
        if (std::fwrite(buffer.data(), 1, n, file.f) != n) throw std::runtime_error("cannot write " + path);
        offset += n;
      }
      Json piece = Json::array();
      piece.push(Json::string(kind));
      piece.push(Json::string(p.name));
      piece.push(Json::number(lo));
      piece.push(Json::number(hi));
      piece.push(Json::number(begin));
      piece.push(Json::number(static_cast<uint64_t>(crc)));
      pieces.push(std::move(piece));
    };
    for (const Param& p : trained(trainer)) {
      Json size = Json::object();
      size.set("value", Json::number(static_cast<uint64_t>(p.nbytes)));
      for (int which = 0; which < 3; ++which) {
        const size_t n = frt_trainer_state_bytes(trainer, p.index, which);
        if (n) size.set(kKinds[which], Json::number(static_cast<uint64_t>(n)));
      }
      sizes.set(p.name, std::move(size));
      if (rank == 0) {
        put("value", p, 0, p.nbytes, [&](uint64_t at, void* dst, size_t n) {
          check(frt_trainer_read_param_bytes(trainer, p.index, at, dst, n), "reading a parameter");
        });
      }
      uint64_t lo = 0, hi = 0;
      check(frt_trainer_state_range(trainer, p.index, &lo, &hi), "state range");
      for (int which = 0; which < 3 && hi > lo; ++which) {
        if (!frt_trainer_state_bytes(trainer, p.index, which)) continue;
        put(kKinds[which], p, lo, hi, [&](uint64_t at, void* dst, size_t n) {
          check(frt_trainer_read_state(trainer, p.index, which, at, dst, n), "reading an optimizer state");
        });
      }
    }
    commit(file, path + ".tmp", path);
  }
  Json meta = Json::object();
  meta.set("format", Json::string(kFormat));
  meta.set("rank", Json::number(static_cast<int64_t>(rank)));
  meta.set("world", Json::number(static_cast<int64_t>(world)));
  meta.set("optimizer_steps", Json::number(static_cast<int64_t>(frt_trainer_optimizer_steps(trainer))));
  meta.set("bytes", Json::number(offset));
  meta.set("sizes", std::move(sizes));
  meta.set("pieces", std::move(pieces));
  meta.set("extra", extra);
  const std::string meta_path = rank_file(directory, rank, "json");
  File file(meta_path + ".tmp", "w");
  const std::string text = meta.dump();
  if (std::fwrite(text.data(), 1, text.size(), file.f) != text.size()) throw std::runtime_error("cannot write " + meta_path);
  commit(file, meta_path + ".tmp", meta_path);
}

Json load_state(frt_trainer* trainer, const std::string& directory) {
  // every rank's metadata: the files say which bytes they hold, so a group's state restores into one trainer
  std::vector<Json> metas;
  for (int rank = 0;; ++rank) {
    const std::string path = rank_file(directory, rank, "json");
    if (FILE* probe = std::fopen(path.c_str(), "rb")) {
      std::fclose(probe);
      metas.push_back(Json::read_file(path));
    } else {
      break;
    }
  }
  if (metas.empty()) throw std::runtime_error(directory + ": no training state");
  const int64_t world = metas[0].at("world").as_int(), steps = metas[0].at("optimizer_steps").as_int();
  if (static_cast<int64_t>(metas.size()) != world) throw std::runtime_error(directory + ": the files of " + std::to_string(metas.size()) + " ranks, saved by a group of " + std::to_string(world));
  for (const Json& m : metas) {
    if (m.at("format").as_string() != kFormat) throw std::runtime_error(directory + ": not a training state of format " + kFormat);
    if (m.at("optimizer_steps").as_int() != steps) throw std::runtime_error(directory + ": the ranks' files are not of the same step");
  }
  struct Piece {
    uint64_t lo, hi, offset;
    uint32_t crc;
    int rank;
  };
  std::map<std::pair<std::string, std::string>, std::vector<Piece>> pieces;  // (kind, parameter) -> ranges
  for (size_t r = 0; r < metas.size(); ++r) {
    for (const Json& p : metas[r].at("pieces").items) {
      pieces[{p.items[0].as_string(), p.items[1].as_string()}].push_back(
          {p.items[2].as_uint(), p.items[3].as_uint(), p.items[4].as_uint(), static_cast<uint32_t>(p.items[5].as_uint()), static_cast<int>(r)});
    }
  }
  for (auto& entry : pieces) std::sort(entry.second.begin(), entry.second.end(), [](const Piece& a, const Piece& b) { return a.lo < b.lo; });

  // what this trainer needs, checked against the files before anything is written
  struct Want {
    std::string kind;
    const Param* p;
    int which;  // -1: the value
    uint64_t lo, hi;
  };
  const std::vector<Param> params = trained(trainer);
  const Json& sizes = metas[0].at("sizes");
  if (sizes.fields.size() != params.size()) throw std::runtime_error(directory + ": its parameters are not the trainer's trained ones");
  std::vector<Want> wanted;
  for (const Param& p : params) {
    const Json* size = sizes.find(p.name);
    if (!size) throw std::runtime_error(directory + ": no state of " + p.name);
    if (size->at("value").as_uint() != p.nbytes) throw std::runtime_error(p.name + ": another size in " + directory + " than in the trainer");
    wanted.push_back({"value", &p, -1, 0, p.nbytes});
    uint64_t lo = 0, hi = 0;
    check(frt_trainer_state_range(trainer, p.index, &lo, &hi), "state range");
    for (int which = 0; which < 3; ++which) {
      const size_t n = frt_trainer_state_bytes(trainer, p.index, which);
      const Json* saved = size->find(kKinds[which]);
      if ((saved != nullptr) != (n != 0) || (saved && saved->as_uint() != n)) {
        throw std::runtime_error(p.name + ": the optimizer states in " + directory + " are not this trainer's optimizer's");
      }
      if (n && hi > lo) wanted.push_back({kKinds[which], &p, which, lo, hi});
    }
  }
  for (const Want& w : wanted) {
    uint64_t at = w.lo;
    const auto it = pieces.find({w.kind, w.p->name});
    if (it != pieces.end()) {
      for (const Piece& piece : it->second) {
        if (piece.lo > at || at >= w.hi) break;
        at = std::max(at, std::min(w.hi, piece.hi));
      }
    }
    if (at < w.hi) throw std::runtime_error(directory + ": bytes of " + w.p->name + "'s " + w.kind + " are in no rank's file");
  }

  std::vector<std::unique_ptr<File>> files;
  for (size_t r = 0; r < metas.size(); ++r) files.push_back(std::make_unique<File>(rank_file(directory, static_cast<int>(r), "bin"), "rb"));
  std::vector<unsigned char> buffer(kChunk);
  for (const Want& w : wanted) {
    uint64_t at = w.lo;
    for (const Piece& piece : pieces[{w.kind, w.p->name}]) {
      const uint64_t end = std::min(w.hi, piece.hi);
      if (end <= at) continue;
      // the whole range goes through the CRC; the part this trainer holds is written
      FILE* f = files[static_cast<size_t>(piece.rank)]->f;
      if (fseeko(f, static_cast<off_t>(piece.offset), SEEK_SET) != 0) throw std::runtime_error(directory + ": cannot seek");
      uint32_t seen = 0;
      for (uint64_t c0 = piece.lo; c0 < piece.hi; c0 += kChunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, piece.hi - c0));
        if (std::fread(buffer.data(), 1, n, f) != n) throw std::runtime_error(directory + ": a rank's file is truncated");
        seen = crc32(buffer.data(), n, seen);
        const uint64_t a = std::max(c0, at), b = std::min(c0 + n, end);
        if (b > a) {
          const void* src = buffer.data() + (a - c0);
          if (w.which < 0) {
            check(frt_trainer_write_param_bytes(trainer, w.p->index, a, src, b - a), "writing a parameter");
          } else {
            check(frt_trainer_write_state(trainer, w.p->index, w.which, a, src, b - a), "writing an optimizer state");
          }
        }
      }
      if (seen != piece.crc) throw std::runtime_error(directory + ": bytes of " + w.p->name + "'s " + w.kind + " fail their CRC");
      at = end;
    }
  }
  check(frt_trainer_set_optimizer_steps(trainer, steps), "setting the step count");
  const Json* extra = metas[0].find("extra");
  return extra ? *extra : Json::object();
}

uint32_t parameters_crc(frt_trainer* trainer) {
  std::vector<unsigned char> buffer(kChunk);
  uint32_t crc = 0;
  for (const Param& p : trained(trainer)) {
    for (uint64_t at = 0; at < p.nbytes; at += kChunk) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, p.nbytes - at));
      check(frt_trainer_read_param_bytes(trainer, p.index, at, buffer.data(), n), "reading a parameter");
      crc = crc32(buffer.data(), n, crc);
    }
  }
  return crc;
}

void write_weights(frt_trainer* trainer, const std::string& path) {
  // a safetensors container: an 8-byte header length, the JSON header (padded to 8 bytes), the tensors back to back
  const std::vector<Param> params = trained(trainer, true);
  Json header = Json::object();
  uint64_t at = 0;
  for (const Param& p : params) {
    Json entry = Json::object();
    entry.set("dtype", Json::string(p.dtype == FRT_BF16 ? "BF16" : (p.dtype == FRT_F32 ? "F32" : "I64")));
    Json shape = Json::array();
    for (int64_t d : p.shape) shape.push(Json::number(d));
    entry.set("shape", std::move(shape));
    Json offsets = Json::array();
    offsets.push(Json::number(at));
    offsets.push(Json::number(at + p.nbytes));
    entry.set("data_offsets", std::move(offsets));
    header.set(p.name, std::move(entry));
    at += p.nbytes;
  }
  std::string text = header.dump();
  text.append((8 - text.size() % 8) % 8, ' ');
  const uint64_t length = text.size();
  File file(path + ".tmp", "wb");
  if (std::fwrite(&length, 1, 8, file.f) != 8 || std::fwrite(text.data(), 1, text.size(), file.f) != text.size()) throw std::runtime_error("cannot write " + path);
  std::vector<unsigned char> buffer(kChunk);
  for (const Param& p : params) {
    for (uint64_t lo = 0; lo < p.nbytes; lo += kChunk) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, p.nbytes - lo));
      check(frt_trainer_read_param_bytes(trainer, p.index, lo, buffer.data(), n), "reading a parameter");
      if (std::fwrite(buffer.data(), 1, n, file.f) != n) throw std::runtime_error("cannot write " + path);
    }
  }
  commit(file, path + ".tmp", path);
}

}  // namespace runtime
}  // namespace flashrt_train
