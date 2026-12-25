#include "models/qwen3_5/rollout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

const char* const kPrefix = "model.language_model.";
constexpr int64_t kChunk = Rollout::kAttentionChunk;
constexpr int64_t kWidePieceKeys = 8 * kChunk;  // a session's keys from which its calls' pieces take 128 rows

std::string layer_name(int64_t layer, const char* rest) { return "layers." + std::to_string(layer) + "." + rest; }

DeviceBuffer upload(const void* host, size_t nbytes) {
  DeviceBuffer b(nbytes);
  copy_host_to_device(b.data(), host, nbytes);
  return b;
}

// The fp32 parameters the Gated DeltaNet reads as they are.
bool kept_f32(const std::string& name) { return name.ends_with(".A_log") || name.ends_with(".dt_bias"); }

}  // namespace

Rollout::Rollout(const std::string& dir, int64_t max_sessions, int64_t max_len, int64_t layers, Profile profile, const std::vector<int>& devices,
                 int64_t pool_rows)
    : config_(Config::load(dir)), profile_(profile), max_sessions_(max_sessions), max_len_(max_len) {
  if (layers > 0) {
    if (layers > config_.layers) throw std::runtime_error("rollout: the checkpoint has fewer layers than asked for");
    config_.layers = layers;
    config_.full_attention.resize(static_cast<size_t>(layers));
  }
  if (max_len_ % block_size_ != 0) throw std::runtime_error("rollout: max_len must be a multiple of the cache block (256)");
  table_width_ = max_len_ / block_size_;
  if (pool_rows <= 0) {
    if (const char* rows = std::getenv("FRT_TRAIN_LM_POOL_ROWS")) pool_rows = std::atoll(rows);
  }
  if (pool_rows <= 0) pool_rows = max_sessions_ * max_len_;
  if (const char* rows = std::getenv("FRT_TRAIN_LM_DRAFT_WINDOW")) set_draft_window(std::atoll(rows));
  if (const char* how = std::getenv("FRT_TRAIN_LM_LINEAR")) {
    if (std::string(how) != "stream" && std::string(how) != "stream_sums" && std::string(how) != "blas") {
      throw std::runtime_error("FRT_TRAIN_LM_LINEAR: stream, stream_sums or blas");
    }
    stream_linear_ = std::string(how) == "stream";
    stream_sums_ = std::string(how) == "stream_sums";
  }
  if (const char* how = std::getenv("FRT_TRAIN_LM_DRAFT_LINEAR")) {
    if (std::string(how) != "stream" && std::string(how) != "blas") throw std::runtime_error("FRT_TRAIN_LM_DRAFT_LINEAR: stream or blas");
    draft_stream_ = std::string(how) == "stream";
  }
  pool_blocks_ = (pool_rows + block_size_ - 1) / block_size_;
  blocks_.assign(static_cast<size_t>(max_sessions_), {});
  for (int64_t b = pool_blocks_ - 1; b >= 0; --b) free_blocks_.push_back(static_cast<int32_t>(b));  // block 0 is taken first
  const Config& c = config_;
  std::vector<int> where = devices;
  if (where.empty()) {
    if (const char* list = std::getenv("FRT_TRAIN_LM_DEVICES")) {  // "0,1": a share per device; "0,0": two shares on one
      for (const char* at = list; *at != 0;) {
        char* end = nullptr;
        where.push_back(static_cast<int>(std::strtol(at, &end, 10)));
        if (end == at) throw std::runtime_error("FRT_TRAIN_LM_DEVICES is a comma-separated list of device indices");
        at = *end == ',' ? end + 1 : end;
      }
    }
    if (where.empty()) where.push_back(current_device());
  }
  const int64_t P = static_cast<int64_t>(where.size());
  if (P > kMaxShares) throw std::runtime_error("rollout: at most " + std::to_string(kMaxShares) + " shares");
  if (P > 1 && (c.heads % P || c.kv_heads % P || c.key_heads % P || c.value_heads % P || c.intermediate % P || c.vocab % P))
    throw std::runtime_error("rollout: the model's heads, intermediate size and vocabulary do not cut in " + std::to_string(P));
  if (P > 2) {  // more than two: every share on a device of its own (with peer access, below), or all of them on one
    std::vector<int> distinct = where;
    std::sort(distinct.begin(), distinct.end());
    const bool apart = std::unique(distinct.begin(), distinct.end()) == distinct.end();
    const bool together = std::all_of(where.begin(), where.end(), [&](int d) { return d == where[0]; });
    if (!apart && !together) throw std::runtime_error("rollout: more than two shares are on devices of their own or all on one");
  }
  // a row's result must not depend on the rows it is computed with: every linear runs the algorithm of one reference
  // row count. A rollout's calls are a few rows (decode, verify, a few sessions) and a few hundred (a turn's
  // observation), not a training batch's thousands; the algorithms cuBLASLt ranks first at kReferenceRows run those at
  // about the speed of each call's own first choice (benchmarks/native/probe_pinned_gemm lists the candidates by shape).
  // Whatever replays a rollout bit for bit must use the same reference. FRT_TRAIN_LM_REFERENCE_ROWS overrides it.
  int64_t reference_rows = kReferenceRows;
  if (const char* rows = std::getenv("FRT_TRAIN_LM_REFERENCE_ROWS")) reference_rows = std::atoll(rows);
  for (int64_t p = 0; p < P; ++p) {
    DeviceScope scope(where[static_cast<size_t>(p)]);
    auto part = std::make_unique<Part>();
    part->index = static_cast<int>(p);
    part->device = where[static_cast<size_t>(p)];
    part->heads = c.heads / P;
    part->kv_heads = c.kv_heads / P;
    part->key_heads = c.key_heads / P;
    part->value_heads = c.value_heads / P;
    part->intermediate = c.intermediate / P;
    part->vocab = c.vocab / P;
    part->vocab_first = p * (c.vocab / P);
    part->blas = std::make_unique<Blas>();
    part->blas->set_invariant(true, reference_rows, Blas::kReferenceBatch);
    part->blas->set_reference_width(0);
    part->blas->set_same_sums(same_sums_from());
    part->arena = std::make_unique<Arena>(1 << 20);
    part->done = event_create();
    part->copied = event_create();
    parts_.push_back(std::move(part));
  }
  {
    const char* graphs = std::getenv("FRT_TRAIN_LM_GRAPH");
    step_graphs_on_ = graphs != nullptr ? std::string(graphs) != "0" : bundle::kStepGraphs;
    // a diagnosis: every phase of every call synchronized and timed, the sums printed when the decoder goes (the
    // calls run without graphs, so the shares are the reading, not the totals)
    if (const char* phases = std::getenv("FRT_TRAIN_LM_TIME_PHASES")) time_phases = std::string(phases) != "0";
    if (const char* from = std::getenv("FRT_TRAIN_LM_COLUMNS_FROM")) columns_from_ = columns_from_more_ = std::max<int64_t>(0, std::atoll(from));
    if (const char* how = std::getenv("FRT_TRAIN_LM_BATCH_UPLOADS")) batch_uploads_ = std::string(how) != "0";
    if (const char* rows = std::getenv("FRT_TRAIN_LM_GRAPH_ROWS")) graph_rows_ = std::max<int64_t>(1, std::atoll(rows));
    if (const char* kept = std::getenv("FRT_TRAIN_LM_GRAPHS_KEPT")) graphs_kept_ = static_cast<size_t>(std::max<int64_t>(1, std::atoll(kept)));
  }
  if (P >= 2 && where[0] != where[1]) {  // shares on devices of their own (more than two: all of them, checked above)
    bool peers = true;  // without it the driver stages the copies
    for (int64_t a = 0; a < P; ++a)
      for (int64_t b = a + 1; b < P; ++b) peers = enable_peer_access(where[static_cast<size_t>(a)], where[static_cast<size_t>(b)]) && peers;
    const char* how = std::getenv("FRT_TRAIN_LM_EXCHANGE");
    direct_ = peers && (how != nullptr ? std::string(how) != "events" : bundle::kDirectExchange);
    if (P > 2 && !direct_) throw std::runtime_error("rollout: more than two shares exchange directly (peer access between every two devices)");
    const char* marks = std::getenv("FRT_TRAIN_LM_MARKS");
    push_marks_ = direct_ && (marks != nullptr ? std::string(marks) != "own" : bundle::kPushMarks);
    for (auto& part : parts_) {
      DeviceScope scope(part->device);
      part->marks = DeviceBuffer(64);
      zero_device(part->marks.data(), 64);
    }
  }
  model_dir_ = dir;
  load(dir);
  if (P >= 2)  // the columns of a graph's calls: made once (a graph names its memory)
    for (auto& part : parts_) {
      DeviceScope scope(part->device);
      part->columns_small = DeviceBuffer(static_cast<size_t>(graph_rows_ * config_.hidden) * 2);
    }
  lengths_.assign(static_cast<size_t>(max_sessions_), 0);
  pending_.assign(static_cast<size_t>(max_sessions_), 0);
  last_call_.assign(static_cast<size_t>(max_sessions_), LastCall{});
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    part.keys.resize(static_cast<size_t>(c.layers));
    part.values.resize(part.keys.size());
    part.carried.resize(part.keys.size());
    part.state.resize(part.keys.size());
    part.conv_stage.resize(part.keys.size());
    part.rule_stage.resize(part.keys.size());
    for (int64_t i = 0; i < c.layers; ++i) {
      if (c.full_attention[static_cast<size_t>(i)]) {
        const size_t nbytes = static_cast<size_t>(pool_blocks_ * block_size_ * part.kv_heads * c.head_dim) * 2;
        part.keys[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
        part.values[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
      } else {
        part.carried[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(max_sessions_ * part.conv_channels() * (c.conv_width - 1)) * 2);
        part.state[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(max_sessions_ * part.value_heads * 128 * 128) * 4);
        part.conv_stage[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(max_sessions_ * kStageRows * part.conv_channels()) * 2);
        part.rule_stage[static_cast<size_t>(i)] = DeviceBuffer(static_cast<size_t>(kernels::gated_delta_stage_floats(max_sessions_, kStageRows, part.value_heads)) * 4);
        zero_device(part.conv_stage[static_cast<size_t>(i)].data(), part.conv_stage[static_cast<size_t>(i)].nbytes());
        zero_device(part.rule_stage[static_cast<size_t>(i)].data(), part.rule_stage[static_cast<size_t>(i)].nbytes());
      }
    }
  }
  has_draft_ = lead_part().params.count("mtp.fc.weight") != 0;
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    part.draft_arena = std::make_unique<Arena>(1 << 20);
    if (has_draft_) {
      const size_t nbytes = static_cast<size_t>(pool_blocks_ * block_size_ * part.kv_heads * c.head_dim) * 2;
      part.draft_keys = DeviceBuffer(nbytes);
      part.draft_values = DeviceBuffer(nbytes);
    }
  }
  if (has_draft_) {
    DeviceScope scope(lead_part().device);
    last_final_ = DeviceBuffer(static_cast<size_t>(max_sessions_ * c.hidden) * 2);
    zero_device(last_final_.data(), last_final_.nbytes());
  }
  last_pos_.assign(static_cast<size_t>(max_sessions_), Pos{0, 0, 0});
  for (int32_t s = 0; s < max_sessions_; ++s) reset(s);
}

Rollout::~Rollout() {
  if (time_phases && !profile_seconds.empty()) {
    double total = 0.0;
    for (const auto& [name, seconds] : profile_seconds) total += seconds;
    std::vector<std::pair<double, std::string>> by;
    for (const auto& [name, seconds] : profile_seconds) by.emplace_back(seconds, name);
    std::sort(by.rbegin(), by.rend());
    std::fprintf(stderr, "rollout phases (%.2f s timed):", total);
    for (const auto& [seconds, name] : by) std::fprintf(stderr, " %s %.3f (%.1f%%)", name.c_str(), seconds, 100.0 * seconds / total);
    std::fprintf(stderr, "\n");
  }
  if (step_graphs_on_ && std::getenv("FRT_TRAIN_LM_GRAPH_REPORT") != nullptr) {
    std::fprintf(stderr, "rollout: calls captured as graphs %lld, calls replayed from one %lld, captures given up %lld; the host in their launches %.3f s",
                 static_cast<long long>(step_captures), static_cast<long long>(step_replays), static_cast<long long>(step_refused), launch_seconds);
    for (size_t p = 0; p < parts_.size(); ++p) std::fprintf(stderr, " (share %zu launched %.3f s after each launch began, summed)", p, launch_share_seconds[p]);
    std::fprintf(stderr, "\n");
  }
  for (auto& part : parts_) {
    int now = 0;
    try {
      now = current_device();
      set_device(part->device);
    } catch (const std::exception&) {
      continue;
    }
    cudaDeviceSynchronize();
    for (auto& entry : step_graphs_) graph_destroy(entry.second.graph[part->index], entry.second.exec[part->index]);
    for (auto& entry : draft_graphs_) graph_destroy(entry.second.graph[part->index], entry.second.exec[part->index]);
    if (step_stream_[part->index] != nullptr) cudaStreamDestroy(static_cast<cudaStream_t>(step_stream_[part->index]));
    event_destroy(part->done);
    event_destroy(part->copied);
    for (void* e : part->span_inputs_done)
      if (e != nullptr) event_destroy(e);
    part->blas.reset();
    try {
      set_device(now);
    } catch (const std::exception&) {
    }
  }
}

void Rollout::resize_pool(int64_t rows) {
  const Config& c = config_;
  for (int32_t s = 0; s < max_sessions_; ++s)
    if (lengths_[static_cast<size_t>(s)] != 0 || pending_[static_cast<size_t>(s)] != 0 || !blocks_[static_cast<size_t>(s)].empty())
      throw std::runtime_error("rollout: resize_pool while session " + std::to_string(s) + " holds rows (reset every session first)");
  const int64_t blocks = std::max<int64_t>(1, (rows + block_size_ - 1) / block_size_);
  if (blocks == pool_blocks_) return;
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    synchronize_device(part->device);
    for (auto& entry : step_graphs_) graph_destroy(entry.second.graph[part->index], entry.second.exec[part->index]);
    for (auto& entry : draft_graphs_) graph_destroy(entry.second.graph[part->index], entry.second.exec[part->index]);
    // the calls' arenas and the attention's scratch as small as they began: grown for the widest call so far (a
    // prefill's), they grow again to the next calls' (an update's chunks are narrower)
    part->arena->release(0);
    part->arena->resize(1 << 20);
    part->draft_arena->release(0);
    part->draft_arena->resize(1 << 20);
    part->scratch.reset();
    for (int64_t i = 0; i < c.layers; ++i) {
      if (!c.full_attention[static_cast<size_t>(i)]) continue;
      part->keys[static_cast<size_t>(i)].reset();
      part->values[static_cast<size_t>(i)].reset();
    }
    part->draft_keys.reset();
    part->draft_values.reset();
  }
  step_graphs_.clear();
  draft_graphs_.clear();
  pool_blocks_ = blocks;
  free_blocks_.clear();
  for (int64_t b = pool_blocks_ - 1; b >= 0; --b) free_blocks_.push_back(static_cast<int32_t>(b));  // block 0 is taken first
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    const size_t nbytes = static_cast<size_t>(pool_blocks_ * block_size_ * part->kv_heads * c.head_dim) * 2;
    for (int64_t i = 0; i < c.layers; ++i) {
      if (!c.full_attention[static_cast<size_t>(i)]) continue;
      part->keys[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
      part->values[static_cast<size_t>(i)] = DeviceBuffer(nbytes);
    }
    if (has_draft_) {
      part->draft_keys = DeviceBuffer(nbytes);
      part->draft_values = DeviceBuffer(nbytes);
    }
  }
}

const Param& Rollout::Part::param(const std::string& name) const {
  const auto it = params.find(name);
  if (it == params.end()) throw std::runtime_error("rollout: the checkpoint has no " + name);
  return it->second;
}

// One launch where the rows are ones the kernel of it takes (FRT_TRAIN_LM_NORM=apart: always the kernels of the two steps).
static bool norm_in_one() {
  static const bool one = [] {
    const char* how = std::getenv("FRT_TRAIN_LM_NORM");
    return how != nullptr ? std::string(how) != "apart" : bundle::kNormInOne;
  }();
  return one;
}

void Rollout::copy_weights_from(Rollout& from) {
  if (&from == this) return;
  if (from.parts_.size() != parts_.size() || from.model_dir_ != model_dir_ || from.profile_ != profile_)
    throw std::runtime_error("lm: copy_weights_from: a decoder of another checkpoint, profile or cut");
  for (size_t p = 0; p < parts_.size(); ++p) {  // (first every check: nothing copied unless every share matches)
    const Part& to = *parts_[p];
    const Part& src = *from.parts_[p];
    if (to.params.size() != src.params.size()) throw std::runtime_error("lm: copy_weights_from: a share of other parameters");
    for (const auto& [name, param] : to.params) {
      const auto it = src.params.find(name);
      if (it == src.params.end() || it->second.data.nbytes() != param.data.nbytes() || it->second.dtype != param.dtype)
        throw std::runtime_error("lm: copy_weights_from: " + name + " is not the same parameter");
    }
  }
  for (size_t p = 0; p < parts_.size(); ++p) {
    Part& to = *parts_[p];
    const Part& src = *from.parts_[p];
    if (to.device != src.device) enable_peer_access(to.device, src.device);
    DeviceScope scope(to.device);
    for (auto& [name, param] : to.params) {
      const Param& given = src.params.at(name);
      if (to.device == src.device) {
        copy_device_to_device(param.data.data(), given.data.data(), param.data.nbytes());
      } else {
        copy_peer_async(param.data.data(), to.device, given.data.data(), src.device, param.data.nbytes());
      }
    }
  }
  for (const auto& part : parts_) {  // (the copies were queued on each destination's compute stream)
    DeviceScope scope(part->device);
    stream_synchronize(compute_stream());
  }
  if (!draft_list_host_.empty()) set_draft_list(std::vector<int64_t>(draft_list_host_));
}

void Rollout::rms_norm(Arena& arena, const uint16_t* x, const uint16_t* weight, uint16_t* out, float eps, int64_t rows, int64_t dim, int64_t out_pitch) {
  if (norm_in_one() && kernels::rms_norm_rows_bf16(x, nullptr, nullptr, weight, out, eps, rows, dim, out_pitch)) return;
  float* inv = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * 4));
  kernels::row_inv_rms(x, inv, eps, rows, dim);
  if (out_pitch <= 0 || out_pitch == dim) {
    kernels::rms_norm_from_inv_bf16(x, inv, weight, out, rows, dim);
  } else {
    uint16_t* rows_out = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(rows * dim) * 2));
    kernels::rms_norm_from_inv_bf16(x, inv, weight, rows_out, rows, dim);
    kernels::copy_rows(out, out_pitch * 2, rows_out, dim * 2, dim * 2, rows);
  }
}

void Rollout::add_rms_norm(Arena& arena, const uint16_t* a, const uint16_t* b, uint16_t* y, const uint16_t* weight, uint16_t* out, float eps, int64_t rows,
                           int64_t dim) {
  if (norm_in_one() && kernels::rms_norm_rows_bf16(a, b, y, weight, out, eps, rows, dim)) return;
  kernels::add_bf16(a, b, y, rows * dim);
  rms_norm(arena, y, weight, out, eps, rows, dim);
}

void Rollout::sync() {
  for (size_t p = 0; p < parts_.size(); ++p)
    if (p == 0 || parts_[p]->device != parts_[0]->device) synchronize_device(parts_[p]->device);
}

void Rollout::load(const std::string& dir) {
  const Config& c = config_;
  const int64_t P = shares();
  std::vector<std::string> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if ((name.starts_with("model") || name.starts_with("mtp")) && name.ends_with(".safetensors")) files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error("rollout: no model*.safetensors in " + dir);
  auto put = [&](Part& part, const std::string& name, const uint8_t* data, size_t nbytes, const std::vector<int64_t>& shape, DType dtype,
                 std::vector<Piece> pieces, bool whole) {
    DeviceScope scope(part.device);
    part.params[name] = Param{upload(data, nbytes), shape, dtype, std::move(pieces), whole};
  };
  // The pieces of a parameter made of the rows `runs` (first, count) of a tensor whose row r is the source's row
  // row_of(r), each with its `width` elements from the source's column `col`.
  auto pieces_of = [](const std::string& source, const std::vector<std::pair<int64_t, int64_t>>& runs, const std::function<int64_t(int64_t)>& row_of, int64_t col,
                      int64_t width) {
    std::vector<Piece> out;
    if (source.empty()) return out;  // a derived copy
    int64_t at = 0;
    for (const auto& [first, count] : runs) {
      for (int64_t r = first; r < first + count; ++r, ++at) {
        const int64_t from = row_of(r);
        if (!out.empty() && out.back().source_row + out.back().rows == from && out.back().row + out.back().rows == at) {
          ++out.back().rows;
        } else {
          out.push_back(Piece{source, from, col, 1, width, at});
        }
      }
    }
    return out;
  };
  // A parameter to the shares that read it. One share: all of it. Two: the draft head and the embedding table whole
  // on the first; a projection's rows (its outputs) or columns (an output projection's inner dimension) by the heads
  // or channels of each share; what every head reads, to both.
  // source: the checkpoint's tensor the values are (empty: a derived copy); row_of: the source's row of a row of
  // `host` (identity: null)
  auto place = [&](const std::string& name, const std::vector<uint8_t>& host, const std::vector<int64_t>& shape, DType dtype, const std::string& source,
                   const std::function<int64_t(int64_t)>& row_of_given) {
    const std::function<int64_t(int64_t)> row_of = row_of_given ? row_of_given : [](int64_t r) { return r; };
    const int64_t n0 = shape[0], row = numel(shape) / n0;  // elements per row of the first dimension
    // (the draft head's layer is cut as a layer of the model; the projection that fuses its inputs and the norms
    // before it are not)
    if (P == 1 || name == "mtp.fc.weight" || name.starts_with("mtp.pre_fc_norm") || name == "embed_tokens.weight") {
      put(lead_part(), name, host.data(), host.size(), shape, dtype, pieces_of(source, {{0, n0}}, row_of, 0, row), true);
      return;
    }
    const size_t elem = dtype_size(dtype);
    const int64_t hd = c.head_dim, kd = c.key_dim(), vd = c.value_dim();
    for (auto& owned : parts_) {
      Part& part = *owned;
      const int64_t p = part.index;
      std::vector<std::pair<int64_t, int64_t>> rows;  // (first, count) runs of the first dimension
      int64_t col_first = -1, col_count = 0;         // or a run of the second
      auto expect = [&](int64_t dim, int64_t want) {
        if (shape.at(static_cast<size_t>(dim)) != want) throw std::runtime_error("rollout: unexpected shape of " + name);
      };
      if (name == "lm_head.weight") {
        expect(0, c.vocab);
        rows = {{part.vocab_first, part.vocab}};
      } else if (name.ends_with("mlp.gate_proj.weight") || name.ends_with("mlp.up_proj.weight")) {
        expect(0, c.intermediate);
        rows = {{p * part.intermediate, part.intermediate}};
      } else if (name.ends_with("mlp.down_proj.weight")) {
        expect(1, c.intermediate);
        col_first = p * part.intermediate, col_count = part.intermediate;
      } else if (name.ends_with("linear_attn.in_proj_qkv.weight") || name.ends_with("linear_attn.conv1d.weight")) {
        expect(0, 2 * kd + vd);
        rows = {{p * (kd / P), kd / P}, {kd + p * (kd / P), kd / P}, {2 * kd + p * (vd / P), vd / P}};
      } else if (name.ends_with("linear_attn.in_proj_z.weight")) {
        expect(0, vd);
        rows = {{p * (vd / P), vd / P}};
      } else if (name.ends_with("linear_attn.in_proj_a.weight") || name.ends_with("linear_attn.in_proj_b.weight") || name.ends_with("linear_attn.A_log") ||
                 name.ends_with("linear_attn.dt_bias")) {
        expect(0, c.value_heads);
        rows = {{p * part.value_heads, part.value_heads}};
      } else if (name.ends_with("linear_attn.out_proj.weight")) {
        expect(1, vd);
        col_first = p * (vd / P), col_count = vd / P;
      } else if (name.ends_with("self_attn.q_proj.query") || name.ends_with("self_attn.q_proj.gate")) {
        expect(0, c.heads * hd);
        rows = {{p * part.heads * hd, part.heads * hd}};
      } else if (name.ends_with("self_attn.k_proj.weight") || name.ends_with("self_attn.v_proj.weight")) {
        expect(0, c.kv_heads * hd);
        rows = {{p * part.kv_heads * hd, part.kv_heads * hd}};
      } else if (name.ends_with("self_attn.o_proj.weight")) {
        expect(1, c.heads * hd);
        col_first = p * part.heads * hd, col_count = part.heads * hd;
      } else if (name.ends_with("norm.weight") || name.ends_with("norm.weight.f32")) {
        // the layer norms, the head norms, the final norm
        put(part, name, host.data(), host.size(), shape, dtype, pieces_of(source, {{0, n0}}, row_of, 0, row), true);
        continue;
      } else {
        throw std::runtime_error("rollout: no rule to cut " + name + " over the shares");
      }
      std::vector<uint8_t> cut;
      std::vector<int64_t> cut_shape = shape;
      std::vector<Piece> pieces;
      if (col_first >= 0) {
        if (row_of_given) throw std::runtime_error("rollout: a column cut of rows taken out of order: " + name);
        if (!source.empty()) pieces = {Piece{source, 0, col_first, n0, col_count, 0}};
        const int64_t cols = shape.at(1);
        if (shape.size() != 2) throw std::runtime_error("rollout: unexpected shape of " + name);
        cut.resize(static_cast<size_t>(n0 * col_count) * elem);
        for (int64_t r = 0; r < n0; ++r)
          std::memcpy(cut.data() + static_cast<size_t>(r * col_count) * elem, host.data() + static_cast<size_t>(r * cols + col_first) * elem,
                      static_cast<size_t>(col_count) * elem);
        cut_shape[1] = col_count;
      } else {
        int64_t count = 0;
        for (const auto& [from, n] : rows) {
          cut.insert(cut.end(), host.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(from * row) * elem),
                     host.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>((from + n) * row) * elem));
          count += n;
        }
        cut_shape[0] = count;
        pieces = pieces_of(source, rows, row_of, 0, row);
      }
      put(part, name, cut.data(), cut.size(), cut_shape, dtype, std::move(pieces), false);
    }
  };
  for (const std::string& path : files) {
    SafetensorsFile file(path);
    for (const SafetensorsEntry& e : file.entries()) {
      std::string name;
      if (e.name == "lm_head.weight") {
        name = e.name;
      } else if (e.name.starts_with(kPrefix)) {
        name = e.name.substr(std::strlen(kPrefix));
      } else if (e.name.starts_with("mtp.")) {
        name = e.name;  // the draft head keeps its prefix
      } else {
        continue;  // the vision tower and anything else are not this step's
      }
      if (name.starts_with("layers.")) {
        const int64_t layer = std::strtoll(name.c_str() + 7, nullptr, 10);
        if (layer >= config_.layers) continue;
      }
      if (e.dtype != DType::BF16 && e.dtype != DType::F32) throw std::runtime_error("rollout: " + e.name + " is neither bf16 nor f32");
      const int64_t n = numel(e.shape);
      const DType want = kept_f32(name) ? DType::F32 : DType::BF16;
      std::vector<uint8_t> host(static_cast<size_t>(n) * dtype_size(want));
      if (e.dtype == want && want == DType::F32 && profile_ == Profile::fp32_stream) {
        // the host holds the parameter in bf16: its value there, widened
        const float* src = reinterpret_cast<const float*>(file.data(e));
        float* dst = reinterpret_cast<float*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(f32_to_bf16(src[i]));
      } else if (e.dtype == want) {
        std::memcpy(host.data(), file.data(e), host.size());
      } else if (want == DType::BF16) {
        const float* src = reinterpret_cast<const float*>(file.data(e));
        uint16_t* dst = reinterpret_cast<uint16_t*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
      } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(file.data(e));
        float* dst = reinterpret_cast<float*>(host.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
      }
      if (name.ends_with("self_attn.q_proj.weight")) {
        // the projection gives every head its query and its gate, [head][query 256 | gate 256]: two matrices, so the
        // queries of a row are contiguous and the gates are
        const int64_t in = e.shape[1], hd = config_.head_dim;
        std::vector<uint8_t> query(static_cast<size_t>(config_.heads * hd * in) * 2), gate(query.size());
        for (int64_t h = 0; h < config_.heads; ++h) {
          std::memcpy(query.data() + static_cast<size_t>(h * hd * in) * 2, host.data() + static_cast<size_t>(h * 2 * hd * in) * 2, static_cast<size_t>(hd * in) * 2);
          std::memcpy(gate.data() + static_cast<size_t>(h * hd * in) * 2, host.data() + static_cast<size_t>((h * 2 + 1) * hd * in) * 2, static_cast<size_t>(hd * in) * 2);
        }
        const std::string base = name.substr(0, name.size() - std::strlen("weight"));
        // a head's query is the source's rows 2 h hd .. 2 h hd + hd, its gate the hd rows after them
        place(base + "query", query, {config_.heads * hd, in}, DType::BF16, e.name, [hd](int64_t r) { return 2 * (r / hd) * hd + r % hd; });
        place(base + "gate", gate, {config_.heads * hd, in}, DType::BF16, e.name, [hd](int64_t r) { return 2 * (r / hd) * hd + hd + r % hd; });
        continue;
      }
      if (profile_ == Profile::fp32_stream && (name.ends_with("layernorm.weight") || name == "norm.weight")) {
        // the norms over the fp32 stream take their weights widened
        std::vector<uint8_t> wide(static_cast<size_t>(n) * 4);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(host.data());
        float* dst = reinterpret_cast<float*>(wide.data());
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
        place(name + ".f32", wide, e.shape, DType::F32, "", nullptr);
      }
      place(name, host, e.shape, want, e.name, nullptr);
    }
  }
  lead_part().param("embed_tokens.weight");
  for (auto& part : parts_) {
    part->param("lm_head.weight");
    part->param("norm.weight");
  }
  // A token mixer's projections of the layer's input, stacked into one matrix per layer and share (their rows in the
  // order the layer cuts the product): one product reads them instead of four.
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    for (int64_t i = 0; i < c.layers; ++i) {
      const bool full = c.full_attention[static_cast<size_t>(i)];
      const std::vector<std::string> names = full ? std::vector<std::string>{"self_attn.q_proj.query", "self_attn.q_proj.gate", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}
                                                  : std::vector<std::string>{"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight",
                                                                             "linear_attn.in_proj_a.weight"};
      int64_t rows = 0;
      const int64_t in = part.param(layer_name(i, names[0].c_str())).shape.at(1);
      for (const std::string& name : names) {
        const Param& p = part.param(layer_name(i, name.c_str()));
        if (p.shape.size() != 2 || p.shape[1] != in || p.dtype != DType::BF16) throw std::runtime_error("rollout: unexpected shape of " + name);
        rows += p.shape[0];
      }
      DeviceBuffer stacked(static_cast<size_t>(rows * in) * 2);
      size_t at = 0;
      int64_t first_row = 0;
      std::vector<Piece> pieces;
      bool whole = true;
      for (const std::string& name : names) {
        const std::string key = layer_name(i, name.c_str());
        const Param& p = part.param(key);
        const size_t nbytes = static_cast<size_t>(p.shape[0] * in) * 2;
        copy_device_to_device(static_cast<char*>(stacked.data()) + at, p.data.data(), nbytes);
        at += nbytes;
        for (Piece piece : p.pieces) {  // the projection's rows from the stacked matrix's row first_row on
          piece.row += first_row;
          pieces.push_back(std::move(piece));
        }
        whole = whole && p.whole;
        first_row += p.shape[0];
        part.params.erase(key);
      }
      part.params[layer_name(i, full ? "self_attn.in_proj" : "linear_attn.in_proj")] = Param{std::move(stacked), {rows, in}, DType::BF16, std::move(pieces), whole};
    }
  }
}

void Rollout::reset(int32_t session) {
  const Config& c = config_;
  lengths_.at(static_cast<size_t>(session)) = 0;
  pending_.at(static_cast<size_t>(session)) = 0;
  last_call_.at(static_cast<size_t>(session)) = LastCall{};
  std::vector<int32_t>& held = blocks_.at(static_cast<size_t>(session));
  for (auto it = held.rbegin(); it != held.rend(); ++it) free_blocks_.push_back(*it);
  held.clear();
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    for (int64_t i = 0; i < c.layers; ++i) {
      if (c.full_attention[static_cast<size_t>(i)]) continue;
      const size_t carry = static_cast<size_t>(part.conv_channels() * (c.conv_width - 1)) * 2, state = static_cast<size_t>(part.value_heads * 128 * 128) * 4;
      zero_device(static_cast<char*>(part.carried[static_cast<size_t>(i)].data()) + static_cast<size_t>(session) * carry, carry);
      zero_device(static_cast<char*>(part.state[static_cast<size_t>(i)].data()) + static_cast<size_t>(session) * state, state);
    }
  }
}

void Rollout::lap(const char* name) {
  if (!time_phases) return;
  sync();
  const auto now = std::chrono::steady_clock::now();
  if (name != nullptr) profile_seconds[name] += std::chrono::duration<double>(now - lap_start_).count();
  lap_start_ = now;
}

void Rollout::reserve_rows(int32_t session, int64_t rows) {
  std::vector<int32_t>& held = blocks_.at(static_cast<size_t>(session));
  const int64_t need = (std::min(rows, max_len_) + block_size_ - 1) / block_size_;
  while (static_cast<int64_t>(held.size()) < need) {
    if (free_blocks_.empty()) throw std::runtime_error("rollout: the attention caches are full (no free block; pool_rows)");
    held.push_back(free_blocks_.back());
    free_blocks_.pop_back();
  }
}

void Rollout::fork(int32_t from, int32_t to) {
  const Config& c = config_;
  if (from == to) return;
  reset(to);
  const int64_t length = lengths_.at(static_cast<size_t>(from));
  reserve_rows(to, length);
  auto copy = [&](const DeviceBuffer& buffer, int64_t per_session, int64_t count) {  // bf16 elements
    if (count <= 0) return;
    uint16_t* base = static_cast<uint16_t*>(buffer.data());
    kernels::copy_rows(base + static_cast<int64_t>(to) * per_session, count * 2, base + static_cast<int64_t>(from) * per_session, count * 2, count * 2, 1);
  };
  // a cache's rows of the session, block by block
  auto copy_cache = [&](const DeviceBuffer& buffer, int64_t kv_row) {
    uint16_t* base = static_cast<uint16_t*>(buffer.data());
    for (int64_t row = 0; row < length; row += block_size_) {
      const int64_t n = std::min(block_size_, length - row) * kv_row;
      kernels::copy_rows(base + cache_row(to, row) * kv_row, n * 2, base + cache_row(from, row) * kv_row, n * 2, n * 2, 1);
    }
  };
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    const int64_t kv_row = part.kv_heads * c.head_dim;
    for (int64_t i = 0; i < c.layers; ++i) {
      if (c.full_attention[static_cast<size_t>(i)]) {
        copy_cache(part.keys[static_cast<size_t>(i)], kv_row);
        copy_cache(part.values[static_cast<size_t>(i)], kv_row);
      } else {
        copy(part.carried[static_cast<size_t>(i)], part.conv_channels() * (c.conv_width - 1), part.conv_channels() * (c.conv_width - 1));
        copy(part.state[static_cast<size_t>(i)], part.value_heads * 128 * 128 * 2, part.value_heads * 128 * 128 * 2);  // fp32 words as pairs of bf16 elements
        if (pending_.at(static_cast<size_t>(from)) > 0) {  // the staged rows the copy still has to apply
          const int64_t conv = kStageRows * part.conv_channels(), rule = kernels::gated_delta_stage_floats(1, kStageRows, part.value_heads) * 2;
          copy(part.conv_stage[static_cast<size_t>(i)], conv, conv);
          copy(part.rule_stage[static_cast<size_t>(i)], rule, rule);
        }
      }
    }
  }
  if (has_draft_) {
    for (auto& owned : parts_) {
      Part& part = *owned;
      DeviceScope scope(part.device);
      const int64_t kv_row = part.kv_heads * c.head_dim;
      copy_cache(part.draft_keys, kv_row);
      copy_cache(part.draft_values, kv_row);
    }
    DeviceScope scope(lead_part().device);
    copy(last_final_, c.hidden, c.hidden);
  }
  sync();
  lengths_.at(static_cast<size_t>(to)) = length;
  pending_.at(static_cast<size_t>(to)) = pending_.at(static_cast<size_t>(from));
  last_call_.at(static_cast<size_t>(to)) = LastCall{};
  last_pos_.at(static_cast<size_t>(to)) = last_pos_.at(static_cast<size_t>(from));
}

// A few rows read a projection's weights once, and the time is the read: the more warps read at once the closer to the
// device's rate, and a warp owns 8 or 16 output columns of a segment. So a product of few outputs is cut in more
// segments: the smallest power of two (at most 8) that gives 16384 column-segments, as far as `in` divides.
int64_t Rollout::stream_segments(int64_t in, int64_t out) {
  int64_t segments = 1;
  while (segments < 8 && out * segments < 16384) segments *= 2;
  while (segments > 1 && in % (32 * segments) != 0) segments /= 2;
  return segments;
}

size_t Rollout::call_bytes(const Part& part, int64_t rows) const {
  const Config& c = config_;
  if (part.row_bytes > 0) return static_cast<size_t>(rows) * part.row_bytes + (1u << 20);
  const bool cut = shares() > 1;
  const int64_t widest = std::max({c.hidden, part.intermediate, part.conv_channels(), part.heads * c.head_dim, part.vocab});
  return static_cast<size_t>(rows) * static_cast<size_t>((cut ? 16 : 8) * c.hidden + 12 * widest + 2 * part.vocab + 8) * 2 + (1u << 20);
}

void Rollout::product(Part& part, const uint16_t* x, const void* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  const int64_t segments = stream_segments(in, out);
  if ((stream_linear_ || (stream_sums_ && f32_out)) && kernels::stream_linear_fits(in, out, segments)) {
    kernels::stream_linear_bf16(x, static_cast<const uint16_t*>(w), y, rows, in, out, segments, f32_out, compute_stream());
  } else if (f32_out) {
    part.blas->matmul(DType::BF16, DType::F32, false, x, rows, in, in, rows * in, true, w, out, in, in, out * in, y, out, rows * out, 1);
  } else {
    part.blas->linear_bf16(x, w, nullptr, y, rows, in, out);
  }
}

void Rollout::draft_product(Part& part, const uint16_t* x, const void* w, void* y, int64_t rows, int64_t in, int64_t out, bool f32_out) {
  const int64_t segments = stream_segments(in, out);
  if (draft_stream_ && kernels::stream_linear_fits(in, out, segments)) {
    kernels::stream_linear_bf16(x, static_cast<const uint16_t*>(w), y, rows, in, out, segments, f32_out, compute_stream());
  } else {
    product(part, x, w, y, rows, in, out, f32_out);
  }
}

uint16_t* Rollout::linear(Part& part, const uint16_t* x, const std::string& weight, int64_t rows) {
  const Param& p = part.param(weight);
  uint16_t* y = part.alloc(rows, p.shape[0]);
  product(part, x, p.data.data(), y, rows, p.shape[1], p.shape[0], false);
  return y;
}

// A sublayer's output projection. One share: the product, bf16, into part.mix. Two: the share's slice of the inner
// dimension, the fp32 accumulator kept, into part.own; join() makes part.mix of the two.
void Rollout::output_projection(Part& part, const uint16_t* x, const std::string& weight) {
  const Param& p = part.param(weight);
  const int64_t out = p.shape[0], in = p.shape[1];
  if (shares() == 1) {
    product(part, x, p.data.data(), part.mix, rows_, in, out, false);
  } else {
    product(part, x, p.data.data(), part.own, rows_, in, out, true);
  }
}

int64_t Rollout::same_sums_from() {
  const char* rows = std::getenv("FRT_TRAIN_LM_SAME_SUMS_FROM");
  return rows != nullptr ? std::max<int64_t>(0, std::atoll(rows)) : bundle::kSameSumsFrom;
}

// The cell a share's mark for a reader lies in: in the reader's memory ([4 + the writer's index] of its marks), so the
// writer's store crosses to the reader's device as soon as it marks and the reader waits on a cell of its own, with no
// read across the devices before the ones of the result. FRT_TRAIN_LM_MARKS=own: in the writer's own memory ([0]),
// one cell every reader reads across.
int* Rollout::mark_cell(Part& writer, Part& reader) {
  if (!push_marks_) return static_cast<int*>(writer.marks.data());
  return static_cast<int*>(reader.marks.data()) + 4 + writer.index;
}

// With graphs the bound is the next of a ladder of whole numbers of 8192 keys, each an eighth above the one before:
// a graph's launches keep their bound, and the calls of many steps share one (the blocks past the keys there are
// return at once).
int64_t Rollout::key_bound(int64_t keys) const {
  if (!step_graphs_on_) return keys;
  constexpr int64_t kQuantum = 8192;
  int64_t bound = kQuantum;
  while (bound < keys) bound = (bound + bound / 8 + kQuantum - 1) / kQuantum * kQuantum;
  return bound;
}
int64_t Rollout::attention_bound() const { return key_bound(total_keys_); }

Rollout::StepKey Rollout::step_key(int64_t key_bound) {
  StepKey key;
  key.rows = rows_;
  key.sessions = sessions_;
  key.pieces = pieces_;
  key.piece_tokens = piece_tokens_max_;
  key.key_bound = key_bound;
  uint64_t h = 1469598103934665603ull;
  const auto add = [&](const void* p) { h = (h ^ reinterpret_cast<uintptr_t>(p)) * 1099511628211ull; };
  for (auto& owned : parts_) {
    Part& part = *owned;
    add(part.arena->base());
    for (const Placed* placed : {&part.apply, &part.slot, &part.row_session, &part.row_begin, &part.commit, &part.block_table, &part.cache_at, &part.q_begin,
                                 &part.seq_len, &part.cos, &part.sin})
      add(placed->data());
    add(part.scratch.data());
  }
  add(ids_.data());
  add(has_draft_ ? this : nullptr);
  key.places = h;
  return key;
}

// What the device work leaves on the host (the buffers it allocated), taken and put back.
void Rollout::keep_step(StepGraphs& graphs, int sequences_before) {
  for (auto& owned : parts_) {
    Part& part = *owned;
    StepGraphs::Left& left = graphs.left[part.index];
    left.x = part.x;
    left.xf = part.xf;
    left.inv = part.inv;
    left.h = part.h;
    left.mix = part.mix;
    left.own = part.own;
    left.peer = part.peer;
    left.spare = part.spare;
    left.logits = part.logits;
    left.final = part.final;
    left.top = part.arena->mark();
  }
  graphs.embed = embed_;
  graphs.sequences = sequence_ - sequences_before;
}

void Rollout::put_step(const StepGraphs& graphs) {
  for (auto& owned : parts_) {
    Part& part = *owned;
    const StepGraphs::Left& left = graphs.left[part.index];
    part.x = left.x;
    part.xf = left.xf;
    part.inv = left.inv;
    part.h = left.h;
    part.mix = left.mix;
    part.own = left.own;
    part.peer = left.peer;
    part.spare = left.spare;
    part.logits = left.logits;
    part.final = left.final;
    part.arena->seek(left.top);
  }
  embed_ = graphs.embed;
}

// The work queued on the devices' capturing streams (recorded, not run) and made into a graph a device. False, with
// nothing kept, when it holds something that cannot be captured or throws.
bool Rollout::capture_work(StepGraphs& graphs, const std::function<void()>& work) {
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    void*& stream = step_stream_[part->index];
    if (stream == nullptr) stream = stream_create();
    set_compute_stream(stream);
    capture_begin(stream);
  }
  bool whole = true;
  try {
    work();
  } catch (...) {
    whole = false;
  }
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    graphs.graph[part->index] = capture_end(step_stream_[part->index]);
    set_compute_stream(nullptr);
    whole = whole && graphs.graph[part->index] != nullptr;
  }
  if (!whole) {
    for (int p = 0; p < kMaxShares; ++p) {
      graph_destroy(graphs.graph[p], nullptr);
      graphs.graph[p] = nullptr;
    }
    return false;
  }
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    graphs.exec[part->index] = graph_instantiate(graphs.graph[part->index]);
  }
  return true;
}

void Rollout::launch_graphs(StepGraphs& graphs) {
  const auto t0 = std::chrono::steady_clock::now();
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    graph_launch(graphs.exec[part->index], step_stream_[part->index]);
    launch_share_seconds[static_cast<size_t>(part->index)] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  launch_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  graphs.used = ++step_clock_;
}

void Rollout::store_graphs(std::map<StepKey, StepGraphs>& cache, const StepKey& key, const StepGraphs& graphs) {
  if (cache.size() >= graphs_kept_) {  // the one replayed longest ago makes room
    auto oldest = cache.begin();
    for (auto it = cache.begin(); it != cache.end(); ++it)
      if (it->second.used < oldest->second.used) oldest = it;
    sync();  // nothing of it may still be running
    for (auto& part : parts_) {
      DeviceScope scope(part->device);
      graph_destroy(oldest->second.graph[part->index], oldest->second.exec[part->index]);
    }
    cache.erase(oldest);
  }
  cache[key] = graphs;
  ++step_captures;
}

void Rollout::capture_step(const StepKey& key, const std::function<void()>& work) {
  StepGraphs graphs, start;
  const int before = sequence_;
  keep_step(start, before);  // the host as it is now: put back if the work cannot be captured
  const auto t0 = std::chrono::steady_clock::now();
  // a buffer the work reads replaced while it was queued (the first launches name the old one), or something in it
  // that cannot be captured: the work is queued again the usual way, and the shape is left alone from here on
  if (!capture_work(graphs, work) || step_key(key.key_bound).places != key.places) {
    for (int p = 0; p < kMaxShares; ++p) graph_destroy(graphs.graph[p], graphs.exec[p]);
    put_step(start);
    sequence_ = before;
    step_seen_[key] = -(1 << 20);
    ++step_refused;
    work();
    return;
  }
  static const bool report = std::getenv("FRT_TRAIN_LM_GRAPH_REPORT") != nullptr && std::string(std::getenv("FRT_TRAIN_LM_GRAPH_REPORT")) == "2";
  if (report)
    std::fprintf(stderr, "rollout: graph of %lld rows, %lld sessions, bound %lld, places %016llx: made in %.1f ms\n", static_cast<long long>(key.rows),
                 static_cast<long long>(key.sessions), static_cast<long long>(key.key_bound), static_cast<unsigned long long>(key.places),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  keep_step(graphs, before);
  launch_graphs(graphs);
  store_graphs(step_graphs_, key, graphs);
}

void Rollout::replay_step(StepGraphs& graphs) {
  launch_graphs(graphs);
  put_step(graphs);  // the host as the work leaves it
  sequence_ += graphs.sequences;
  ++step_replays;
}

const int* Rollout::base_cell(Part& part) const { return static_cast<const int*>(part.marks.data()) + 3; }

void Rollout::rebase() {
  if (!direct_) return;
  base_ = sequence_;
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    kernels::mark_sequence(static_cast<int*>(part->marks.data()) + 3, base_);
  }
}

void Rollout::span_done() {
  sync();
  check_marks();
}

void Rollout::check_marks() {
  if (!direct_) return;
  for (auto& part : parts_) {
    DeviceScope scope(part->device);
    int marks[2] = {0, 0};
    copy_device_to_host(marks, part->marks.data(), 8);
    if (marks[1] != 0) throw std::runtime_error("rollout: a share waited for the other past its bound (sequence " + std::to_string(marks[1]) + ")");
  }
}

void Rollout::transfer(Part& from, const void* src, Part& to, void* dst, size_t nbytes) {
  if (from.device == to.device) {
    DeviceScope scope(to.device);
    copy_device_to_device(dst, src, nbytes);
    return;
  }
  if (direct_) {
    // the source stays as it is until the destination's queue has passed this copy: the source's next write to it
    // follows a join, which waits for a mark the destination makes after the copy
    const int sequence = ++sequence_ - base_;
    {
      DeviceScope scope(from.device);
      kernels::mark_sequence(mark_cell(from, to), sequence, base_cell(from));
    }
    DeviceScope scope(to.device);
    kernels::wait_sequence(mark_cell(from, to), sequence, static_cast<int*>(to.marks.data()) + 1, base_cell(to));
    kernels::copy_rows(dst, static_cast<int64_t>(nbytes), src, static_cast<int64_t>(nbytes), static_cast<int64_t>(nbytes), 1);
    return;
  }
  {
    DeviceScope scope(from.device);
    event_record(from.done);
  }
  {
    DeviceScope scope(to.device);
    stream_wait_event(from.done);
    copy_peer_async(dst, to.device, src, from.device, nbytes);
    event_record(to.copied);
  }
  DeviceScope scope(from.device);
  stream_wait_event(to.copied);  // the source is not touched before the copy is over
}

// What lets each share read the partial results of every share. Devices with peer access: each share marks the
// sequence behind its result, in every reader's cell; a reader waits for the marks on its device and reads the results
// where they lie. A share's result is read by every other before that one marks the next sequence, and the share
// writes that buffer again only two sublayers on (own alternates, rotate()), after it has seen all those marks: no
// copy, no event, nothing the host waits for. Two devices without it: events and peer copies order the two queues.
// One device: the others' buffers are read as they are.
std::vector<kernels::ShareTerms> Rollout::exchange(bool reader_marks) {
  const size_t P = parts_.size();
  const size_t nbytes = static_cast<size_t>(rows_ * config_.hidden) * 4;
  std::vector<kernels::ShareTerms> ex(P);
  for (kernels::ShareTerms& t : ex) {
    t.terms = static_cast<int>(P);
    for (size_t k = 0; k < P; ++k) t.term[k] = parts_[k]->own;
  }
  if (direct_) {
    const int sequence = ++sequence_ - base_;
    for (size_t s = 0; s < P; ++s) {
      Part& me = *parts_[s];
      kernels::ShareTerms& t = ex[s];
      t.sequence = sequence;
      t.base = base_cell(me);
      t.late = static_cast<int*>(me.marks.data()) + 1;
      for (size_t w = 0; w < P; ++w)
        if (w != s) t.wait[t.waits++] = mark_cell(*parts_[w], me);
      if (push_marks_) {
        for (size_t r = 0; r < P; ++r)
          if (r != s) t.mark[t.marks++] = mark_cell(me, *parts_[r]);
      } else {
        t.mark[t.marks++] = mark_cell(me, me);  // (its own cell, every reader reads it)
      }
    }
    if (!reader_marks) {  // the marks now, each behind its share's queue; the readers' kernels only wait
      for (size_t s = 0; s < P; ++s) {
        DeviceScope scope(parts_[s]->device);
        kernels::mark_sequences(ex[s]);
        ex[s].marks = 0;
      }
    }
  } else if (P == 2 && parts_[0]->device != parts_[1]->device) {
    Part& a = *parts_[0];
    Part& b = *parts_[1];
    {
      DeviceScope scope(a.device);
      event_record(a.done);
    }
    {
      DeviceScope scope(b.device);
      event_record(b.done);
      stream_wait_event(a.done);
      copy_peer_async(b.peer, b.device, a.own, a.device, nbytes);
      event_record(b.copied);
    }
    {
      DeviceScope scope(a.device);
      stream_wait_event(b.done);
      copy_peer_async(a.peer, a.device, b.own, b.device, nbytes);
      event_record(a.copied);
      stream_wait_event(b.copied);
    }
    {
      DeviceScope scope(b.device);
      stream_wait_event(a.copied);
    }
    ex[0].term[1] = a.peer;
    ex[1].term[0] = b.peer;
  }
  return ex;
}

uint16_t* Rollout::columns_of(Part& part) const {
  return static_cast<uint16_t*>((rows_ <= graph_rows_ ? part.columns_small : part.columns).data());
}

std::array<std::vector<kernels::ShareTerms>, 2> Rollout::exchange_columns() {
  std::array<std::vector<kernels::ShareTerms>, 2> ex{exchange(true), exchange(true)};  // (two sequences, in turn)
  for (size_t s = 0; s < parts_.size(); ++s) {
    kernels::ShareTerms& t = ex[1][s];
    t.terms = 0;
    t.slices = static_cast<int>(parts_.size());
    for (size_t k = 0; k < parts_.size(); ++k) {
      t.term[k] = nullptr;
      t.slice[k] = columns_of(*parts_[k]);
    }
  }
  return ex;
}

void Rollout::rotate() {
  if (!direct_) return;
  for (auto& part : parts_) std::swap(part->own, part->spare);
}

// mix = bf16(own of share 0 + own of share 1 + ...) on every share; with given rows, those.
void Rollout::join(const uint16_t* given) {
  const int64_t n = rows_ * config_.hidden;
  Part& lead = *parts_[0];
  if (given != nullptr) {
    DeviceScope scope(lead.device);
    copy_device_to_device(lead.mix, given, static_cast<size_t>(n) * 2);
  }
  if (shares() == 1) return;
  if (by_columns_ && given == nullptr) {  // (all of one phase queued before the next: shares on one device share its queue)
    const std::array<std::vector<kernels::ShareTerms>, 2> ex = exchange_columns();
    for (auto& owned : parts_) {
      DeviceScope scope(owned->device);
      kernels::sum_columns_to_bf16(ex[0][static_cast<size_t>(owned->index)], static_cast<int>(owned->index), columns_of(*owned), rows_, config_.hidden);
    }
    for (auto& owned : parts_) {
      DeviceScope scope(owned->device);
      kernels::gather_columns_bf16(ex[1][static_cast<size_t>(owned->index)], owned->mix, rows_, config_.hidden);
    }
    rotate();
    return;
  }
  const std::vector<kernels::ShareTerms> ex = exchange();
  for (auto& owned : parts_) {
    Part& part = *owned;
    const kernels::ShareTerms& t = ex[static_cast<size_t>(part.index)];
    DeviceScope scope(part.device);
    kernels::wait_sequences(t);
    if (given == nullptr) kernels::sum_terms_to_bf16(t, part.mix, n);
  }
  rotate();
  // (the other shares read the source before they mark the layer's next exchange, which the first share's queue
  // waits for: work queued on the first share after that exchange finds the source read)
  if (given != nullptr)
    for (size_t p = 1; p < parts_.size(); ++p) transfer(lead, given, *parts_[p], parts_[p]->mix, static_cast<size_t>(n) * 2);
}

void Rollout::attention_layer(Part& part, int64_t layer) {
  const Config& c = config_;
  const int64_t R = rows_, hd = c.head_dim, kv_row = part.kv_heads * hd;
  const uint16_t* h = part.h;
  // queries, gates, keys and values: one product over the stacked projections, cut into its four readers' arrays
  const int64_t q_row = part.heads * hd;
  const uint16_t* stacked = linear(part, h, layer_name(layer, "self_attn.in_proj"), R);
  const int64_t pitch = 2 * q_row + 2 * kv_row;  // the product's columns: queries, gates, keys, values
  uint16_t* keys = static_cast<uint16_t*>(part.keys[static_cast<size_t>(layer)].data());
  uint16_t* values = static_cast<uint16_t*>(part.values[static_cast<size_t>(layer)].data());
  const int32_t* at = static_cast<const int32_t*>(part.cache_at.data());
  uint16_t* q = part.alloc(R, q_row);
  const uint16_t* gate = stacked + q_row;
  int64_t gate_pitch = pitch;
  lap("attention: projections");
  if (profile_ == Profile::fp32_stream) {
    // the rows' queries normalized and rotated, their keys and values into their sessions' caches, in one launch
    // that reads the product where it lies
    kernels::AttentionRows rows;
    rows.stacked = stacked;
    rows.pitch = pitch;
    rows.q_offset = 0;
    rows.k_offset = 2 * q_row;
    rows.v_offset = 2 * q_row + kv_row;
    rows.rows = R;
    rows.heads = part.heads;
    rows.kv_heads = part.kv_heads;
    rows.head_dim = hd;
    rows.rot = c.rotary_dim();
    rows.q_weight = part.w(layer_name(layer, "self_attn.q_norm.weight"));
    rows.k_weight = part.w(layer_name(layer, "self_attn.k_norm.weight"));
    rows.cos = static_cast<const float*>(part.cos.data());
    rows.sin = static_cast<const float*>(part.sin.data());
    rows.eps = c.norm_eps;
    rows.q_out = q;
    rows.keys = keys;
    rows.values = values;
    rows.cache_at = at;
    kernels::attention_rows_bf16(rows);
  } else {
    uint16_t* own_gate = part.alloc(R, q_row);
    uint16_t* k = part.alloc(R, kv_row);
    uint16_t* v = part.alloc(R, kv_row);
    {
      uint16_t* const pieces[4] = {q, own_gate, k, v};
      const int64_t widths[4] = {q_row, q_row, kv_row, kv_row};
      kernels::split_columns_bf16(stacked, R, pieces, widths);
    }
    gate = own_gate;
    gate_pitch = q_row;
    rms_norm(*part.arena, q, part.w(layer_name(layer, "self_attn.q_norm.weight")), q, c.norm_eps, R * part.heads, hd);
    rms_norm(*part.arena, k, part.w(layer_name(layer, "self_attn.k_norm.weight")), k, c.norm_eps, R * part.kv_heads, hd);
    const uint16_t* cos = static_cast<const uint16_t*>(part.cos.data());
    const uint16_t* sin = static_cast<const uint16_t*>(part.sin.data());
    kernels::partial_rotary_bf16(q, cos, sin, R, part.heads, hd, c.rotary_dim());
    kernels::partial_rotary_bf16(k, cos, sin, R, part.kv_heads, hd, c.rotary_dim());
    // the rows' keys and values into their sessions' caches, then every row attends below its own limit
    kernels::scatter_rows_bf16(keys, at, k, R, kv_row);
    kernels::scatter_rows_bf16(values, at, v, R, kv_row);
  }
  lap("attention: norms, rotary, cache write");
  uint16_t* attended = part.alloc(R, part.heads * hd);
  attend(part, part.heads, part.kv_heads, q, keys, values, static_cast<const int32_t*>(part.block_table.data()), static_cast<const int32_t*>(part.q_begin.data()),
         static_cast<const int32_t*>(part.seq_len.data()), pieces_, piece_tokens_max_, attention_bound(), attended, nullptr, gate, gate_pitch);
  lap("attention: kernel");  // the gate is the attention's last step
  output_projection(part, attended, layer_name(layer, "self_attn.o_proj.weight"));
  lap("attention: gate and output projection");
}

void Rollout::attend(Part& part, int64_t heads, int64_t kv_heads, const uint16_t* q, const uint16_t* keys, const uint16_t* values, const int32_t* block_table,
                     const int32_t* q_begin, const int32_t* seq_len, int64_t sequences, int64_t max_q, int64_t total_keys, uint16_t* out,
                     const int32_t* seq_first, const uint16_t* gate, int64_t gate_pitch) {
  const Config& c = config_;
  const int64_t hd = c.head_dim, kv_row = kv_heads * hd, group = heads / kv_heads;
  const int64_t need = kernels::paged_attention_scratch_bytes(sequences, kv_heads, group, max_q, total_keys, kChunk);
  if (static_cast<int64_t>(part.scratch.nbytes()) < need) {
    cuda_synchronize();  // nothing queued may still use the old scratch
    part.scratch = DeviceBuffer(static_cast<size_t>(need));
  }
  kernels::PagedAttention p;
  p.q = q;
  p.out = out;
  p.k = keys;
  p.v = values;
  p.block_stride = block_size_ * kv_row;
  p.head_stride = hd;
  p.slot_stride = kv_row;
  p.block_table = block_table;
  p.q_begin = q_begin;
  p.seq_len = seq_len;
  p.seq_first = seq_first;
  p.gate = gate;
  p.gate_pitch = gate_pitch;
  p.sequences = sequences;
  p.table_width = table_width_;
  p.block_size = block_size_;
  p.q_heads = heads;
  p.kv_heads = kv_heads;
  p.head_dim = hd;
  p.max_q = max_q;
  p.max_total_keys = total_keys;
  p.chunk = kChunk;
  p.scale = 1.0f / std::sqrt(static_cast<float>(hd));
  p.scratch = part.scratch.data();
  p.scratch_bytes = static_cast<int64_t>(part.scratch.nbytes());
  p.stream = compute_stream();
  kernels::paged_attention_bf16(p);
}

void Rollout::rotary_tables(const std::vector<Pos>& pos, std::vector<uint16_t>* cos16, std::vector<uint16_t>* sin16, std::vector<float>* cos32,
                            std::vector<float>* sin32) const {
  const Config& c = config_;
  const int64_t rot = c.rotary_dim(), half = rot / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int64_t i = 0; i < half; ++i) inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(c.rope_theta), static_cast<float>(2 * i) / static_cast<float>(rot));
  for (const Pos& p : pos) {
    // frequency i belongs to the axis mrope_section interleaves it to: h at 1, 4, .. below 3 * section[1], w at
    // 2, 5, .. below 3 * section[2], t elsewhere
    for (int rep = 0; rep < 2; ++rep) {
      for (int64_t i = 0; i < half; ++i) {
        int axis = 0;
        if (i % 3 == 1 && i < 3 * c.mrope_section[1]) axis = 1;
        if (i % 3 == 2 && i < 3 * c.mrope_section[2]) axis = 2;
        const float angle = inv_freq[static_cast<size_t>(i)] * static_cast<float>(p[static_cast<size_t>(axis)]);
        if (cos32 != nullptr) {
          cos32->push_back(std::cos(angle));
          sin32->push_back(std::sin(angle));
        } else {
          cos16->push_back(f32_to_bf16(std::cos(angle)));
          sin16->push_back(f32_to_bf16(std::sin(angle)));
        }
      }
    }
  }
}

void Rollout::delta_layer(Part& part, int64_t layer) {
  const Config& c = config_;
  const int64_t R = rows_;
  const uint16_t* h = part.h;
  // q | k | v, z, b and a: one product over the stacked projections, read by the convolution and the rule where it is
  const uint16_t* stacked = linear(part, h, layer_name(layer, "linear_attn.in_proj"), R);
  const int64_t pitch = part.conv_channels() + part.value_dim() + 2 * part.value_heads;
  const uint16_t* z = stacked + part.conv_channels();
  const uint16_t* b = z + part.value_dim();
  const uint16_t* a = b + part.value_heads;
  const int32_t* slot = static_cast<const int32_t*>(part.slot.data());
  const int32_t* row_begin = static_cast<const int32_t*>(part.row_begin.data());
  const int32_t* commit = static_cast<const int32_t*>(part.commit.data());
  lap("delta: projections");
  uint16_t* mixed = part.alloc(R, part.conv_channels());
  const int32_t* apply = static_cast<const int32_t*>(part.apply.data());
  kernels::CausalConv conv;
  conv.x = stacked;
  conv.x_pitch = pitch;
  conv.weight = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
  conv.carried = static_cast<uint16_t*>(part.carried[static_cast<size_t>(layer)].data());
  conv.slot = slot;
  conv.row_session = static_cast<const int32_t*>(part.row_session.data());
  conv.row_begin = row_begin;
  conv.commit = commit;
  conv.out = mixed;
  conv.sessions = sessions_;
  conv.rows = R;
  conv.channels = part.conv_channels();
  conv.width = c.conv_width;
  conv.staged = static_cast<uint16_t*>(part.conv_stage[static_cast<size_t>(layer)].data());
  conv.apply = apply;
  conv.stage_rows = kStageRows;
  if (delta_tap_) {
    DeltaTap t;
    t.layer = layer;
    t.states = static_cast<const float*>(part.state[static_cast<size_t>(layer)].data());
    t.carried = conv.carried;
    delta_tap_(part, t);
  }
  kernels::causal_conv_silu_bf16(conv);
  lap("delta: convolution");
  uint16_t* core = part.alloc(R, part.value_dim());
  kernels::GatedDeltaScan g;
  g.qkv = mixed;
  g.a = a;
  g.b = b;
  g.z = z;
  g.z_pitch = pitch;
  g.gate_pitch = pitch;
  g.a_log = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.A_log")).data.data());
  g.dt_bias = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.dt_bias")).data.data());
  g.norm_weight = part.w(layer_name(layer, "linear_attn.norm.weight"));
  g.state = static_cast<float*>(part.state[static_cast<size_t>(layer)].data());
  g.slot = slot;
  g.row_begin = row_begin;
  g.commit = commit;
  g.out = core;
  g.sessions = sessions_;
  g.key_heads = part.key_heads;
  g.value_heads = part.value_heads;
  g.norm_eps = c.norm_eps;
  g.stage = static_cast<float*>(part.rule_stage[static_cast<size_t>(layer)].data());
  g.apply = apply;
  g.stage_rows = kStageRows;
  g.rows = R;
  kernels::gated_delta_scan_bf16(g);
  if (delta_tap_) {
    DeltaTap t;
    t.layer = layer;
    t.stacked = stacked;
    t.mixed = mixed;
    t.core = core;
    delta_tap_(part, t);
  }
  lap("delta: rule");
  output_projection(part, core, layer_name(layer, "linear_attn.out_proj.weight"));
  lap("delta: output projection");
}

// The two input projections stay two products: joined in one matrix they read the same bytes in one launch, and
// cuBLASLt's choice for the joined shape is the slower one for the uncut model (measured; equal for a share).
void Rollout::mlp(Part& part, int64_t layer) {
  const int64_t R = rows_;
  uint16_t* gate = linear(part, part.h, layer_name(layer, "mlp.gate_proj.weight"), R);
  const uint16_t* up = linear(part, part.h, layer_name(layer, "mlp.up_proj.weight"), R);
  lap("mlp: gate and up projections");
  kernels::silu_mul_bf16(gate, up, gate, R * part.intermediate);
  lap("mlp: activation");
  output_projection(part, gate, layer_name(layer, "mlp.down_proj.weight"));
  lap("mlp: down projection");
}

void Rollout::need_logits() const {
  if (spanned_) throw std::runtime_error("rollout: the last call was a span of the layers: it has no logits");
}

void Rollout::append(const std::vector<SessionRows>& rows, const Draws* draws) {
  const Config& c = config_;
  const bool spanned = span_stream != nullptr;
  if (spanned) {
    if (profile_ != Profile::fp32_stream) throw std::runtime_error("rollout: a span of the layers takes the fp32_stream profile");
    if (span_first < 0 || span_last <= span_first || span_last > c.layers) throw std::runtime_error("rollout: a span of no layers or past the model's");
    if (draws != nullptr) throw std::runtime_error("rollout: a span of the layers has no logits to draw from");
    if (span_mixer_last && !tap) throw std::runtime_error("rollout: a span through the last layer's mixer is read through a tap");
    if (span_given_mix != nullptr && (!tap || (span_mixer_last && span_last == span_first + 1)))
      throw std::runtime_error("rollout: a span from a given mixer output is read through a tap and goes past that layer's mixer");
  } else if (span_given_mix != nullptr) {
    throw std::runtime_error("rollout: a given mixer output is a span's");
  }
  const int64_t layer_first = spanned ? span_first : 0, layer_last = spanned ? span_last : c.layers;
  spanned_ = spanned;
  const auto queue_start = std::chrono::steady_clock::now();
  lap(nullptr);
  rebase();  // the call's sequences are counted from here: its launches take the same arguments as the last call's
  sessions_ = static_cast<int64_t>(rows.size());
  rows_ = 0;
  row_begin_host_.assign(1, 0);
  slot_host_.clear();
  std::vector<int32_t> row_session, commit, q_begin(1, 0), seq_len, block_table, apply;
  std::vector<int64_t> ids;
  std::vector<int32_t> given_rows;
  std::vector<uint8_t> given;
  const size_t given_row_bytes = static_cast<size_t>(c.hidden) * (profile_ == Profile::fp32_stream ? 4 : 2);
  const int64_t group = c.heads / c.kv_heads;
  piece_tokens_ = std::max<int64_t>(1, 64 / group);  // rows of an attention block: tokens x the group's heads <= 64
  pieces_ = 0;
  piece_tokens_max_ = 1;
  total_keys_ = 0;
  const bool stream = profile_ == Profile::fp32_stream;
  std::vector<uint16_t> cos_host, sin_host;
  std::vector<float> cos_wide, sin_wide;
  std::vector<int64_t> before;
  std::vector<int32_t> cache_at;  // where each row lies in the attention caches
  row_seq_host_.clear();
  row_pos_host_.clear();
  row_slot_host_.clear();
  for (size_t s = 0; s < rows.size(); ++s) {
    const SessionRows& r = rows[s];
    if (r.session < 0 || r.session >= max_sessions_) throw std::runtime_error("rollout: session out of range");
    if (std::find(slot_host_.begin(), slot_host_.end(), r.session) != slot_host_.end()) throw std::runtime_error("rollout: a session appears twice in a call");
    const int64_t length = lengths_[static_cast<size_t>(r.session)];
    if (r.count <= 0 || length + r.count > max_len_) throw std::runtime_error("rollout: a session's rows do not fit its context");
    reserve_rows(r.session, length + r.count + 2 * kStageRows);  // and the rows a draft head may write past them
    slot_host_.push_back(r.session);
    before.push_back(length);
    if (r.commit > r.count) throw std::runtime_error("rollout: more committed rows than rows");
    commit.push_back(static_cast<int32_t>(r.commit < 0 ? r.count : r.commit));
    apply.push_back(pending_[static_cast<size_t>(r.session)]);
    for (int64_t t = 0; t < r.count; ++t) {
      row_session.push_back(static_cast<int32_t>(s));
      ids.push_back(r.ids[t]);
      if (r.embed_at != nullptr && r.embed_at[t] >= 0) {
        given_rows.push_back(static_cast<int32_t>(rows_ + t));
        const uint8_t* src = static_cast<const uint8_t*>(r.embeds) + static_cast<size_t>(r.embed_at[t]) * given_row_bytes;
        given.insert(given.end(), src, src + given_row_bytes);
      }
      row_seq_host_.push_back(length + t);
      row_pos_host_.push_back(Pos{r.pos[t], r.pos[r.count + t], r.pos[2 * r.count + t]});
      row_slot_host_.push_back(r.session);
      cache_at.push_back(static_cast<int32_t>(cache_row(r.session, length + t)));
    }
    // the attention takes a few query tokens per sequence: a session's rows go in as consecutive pieces over the
    // same cache, each seeing the keys up to its last token. Over a long context a piece takes twice the tokens (a
    // block of 128 rows): the cache is read once a piece, and a row's result does not depend on its piece
    const int64_t piece = wide_pieces && length >= kWidePieceKeys ? std::max<int64_t>(1, 128 / group) : piece_tokens_;
    for (int64_t from = 0; from < r.count; from += piece) {
      const int64_t to = std::min(r.count, from + piece);
      q_begin.push_back(q_begin.back() + static_cast<int32_t>(to - from));
      seq_len.push_back(static_cast<int32_t>(length + to));
      piece_tokens_max_ = std::max(piece_tokens_max_, to - from);
      total_keys_ += length + to;
      const std::vector<int32_t>& held = blocks_[static_cast<size_t>(r.session)];
      for (int64_t j = 0; j < table_width_; ++j) block_table.push_back(j < static_cast<int64_t>(held.size()) ? held[static_cast<size_t>(j)] : 0);
      ++pieces_;
    }
    rows_ += r.count;
    row_begin_host_.push_back(static_cast<int32_t>(rows_));
  }
  const int64_t R = rows_;
  // the rotary tables are the attention's alone: a span of Gated DeltaNet layers takes none
  bool attends = !spanned;
  for (int64_t i = layer_first; i < layer_last && !attends; ++i) attends = c.full_attention[static_cast<size_t>(i)];
  if (!attends) {
  } else if (stream) {
    rotary_tables(row_pos_host_, nullptr, nullptr, &cos_wide, &sin_wide);
  } else {
    rotary_tables(row_pos_host_, &cos_host, &sin_host, nullptr, nullptr);
  }
  const bool cut = shares() > 1;
  auto each = [&](auto&& work) {
    for (auto& owned : parts_) {
      DeviceScope scope(owned->device);
      work(*owned);
    }
  };
  // whatever the last call's pieces were still queued for; an asynchronous span call (span_async): the call before
  // last, which used the set of small arrays this one takes
  const bool async = spanned && span_async && !time_phases && (!cut || direct_ || parts_[0]->device == parts_[1]->device);
  auto call_bytes = [&](const Part& part) { return this->call_bytes(part, R); };  // activations of the call: a bump arena sized for it
  if (async) {
    span_prep_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - queue_start).count();
    const auto wait_start = std::chrono::steady_clock::now();
    each([&](Part& part) {
      if (part.span_inputs_done[span_parity_] != nullptr) event_synchronize(part.span_inputs_done[span_parity_]);
    });
    span_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
    bool grow = false;  // memory the queued calls may still use is replaced with the devices synchronized
    each([&](Part& part) {
      grow = grow || part.arena->capacity() < call_bytes(part) || (cut && part.exchange[0].nbytes() < static_cast<size_t>(R * c.hidden) * 4);
    });
    if (grow) {
      sync();
      each([&](Part& part) {
        if (cut && part.exchange[0].nbytes() < static_cast<size_t>(R * c.hidden) * 4)
          for (DeviceBuffer& b : part.exchange) b = DeviceBuffer(static_cast<size_t>(R * c.hidden) * 4);
      });
    }
  } else {
    sync();
  }
  // a sum across the shares made in columns: a call of many rows, its shares exchanging directly or all on one device
  const int64_t from = parts_.size() > 2 ? columns_from_more_ : columns_from_;
  by_columns_ = cut && from > 0 && R >= from && (direct_ || parts_.front()->device == parts_.back()->device) &&
                kernels::share_columns_fit(c.hidden, static_cast<int>(parts_.size()));
  if (by_columns_ && R > graph_rows_) {  // (up to graph_rows_ rows the buffers made once)
    const size_t need = static_cast<size_t>(R * c.hidden) * 2;
    bool small = false;
    each([&](Part& part) { small = small || part.columns.nbytes() < need; });
    if (small) {
      if (async) sync();  // (the others may still read the last span call's columns)
      each([&](Part& part) {
        if (part.columns.nbytes() < need) part.columns = DeviceBuffer(need);
      });
    }
  }
  each([&](Part& part) {
    CallBuffers& in = async ? part.span_inputs[span_parity_] : part.inputs;
    in.reset();
    if (batch_uploads_) in.defer();  // the call's small arrays in one copy
    part.slot.ptr = in.put(slot_host_);
    part.row_session.ptr = in.put(row_session);
    part.row_begin.ptr = in.put(row_begin_host_);
    part.commit.ptr = in.put(commit);
    part.apply.ptr = in.put(apply);
    part.q_begin.ptr = in.put(q_begin);
    part.seq_len.ptr = in.put(seq_len);
    part.block_table.ptr = in.put(block_table);
    part.cache_at.ptr = in.put(cache_at);
    part.cos.ptr = stream ? in.put(cos_wide) : in.put(cos_host);
    part.sin.ptr = stream ? in.put(sin_wide) : in.put(sin_host);
    if (part.index != 0) in.flush();  // (the first share's goes after the ids below)
    // (a layer's buffers are released when the layer is done)
    const size_t need = call_bytes(part);
    part.arena->release(0);
    if (part.arena->capacity() < need) part.arena->resize(need);
  });
  Part& lead = lead_part();
  {
    DeviceScope scope(lead.device);
    CallBuffers& in = async ? lead.span_inputs[span_parity_] : lead.inputs;
    ids_.ptr = in.put(ids);
    in.flush();
  }
  lap("call: host arrays and uploads");

  // The device work from the embedding to the head: queued launch by launch, or, for a call of a shape that has come
  // before, replayed from the graphs the devices captured of it.
  const auto device_work = [&]() {
  // the residual stream x: bf16, or fp32 with the embedding widened. The first share looks the rows up; the other
  // takes its copy of the stream from it.
  if (spanned) {  // the stream before the span's first layer, as given
    DeviceScope scope(lead.device);
    lead.x = nullptr;
    lead.inv = static_cast<float*>(lead.arena->alloc(static_cast<size_t>(R) * 4));
    lead.xf = lead.alloc_f32(R, c.hidden);
    copy_device_to_device(lead.xf, span_stream, static_cast<size_t>(R * c.hidden) * 4);
  } else {
    DeviceScope scope(lead.device);
    lead.x = lead.alloc(R, c.hidden);
    kernels::embedding_gather_bf16(lead.w("embed_tokens.weight"), static_cast<const int64_t*>(ids_.data()), lead.x, R, c.hidden);
    lead.xf = nullptr;
    lead.inv = static_cast<float*>(lead.arena->alloc(static_cast<size_t>(R) * 4));  // the rows' scales of a norm of the stream
    if (stream) {
      lead.xf = lead.alloc_f32(R, c.hidden);
      kernels::cast_bf16_to_f32(lead.x, lead.xf, R * c.hidden);
    }
    if (!given_rows.empty()) {  // (a span takes its stream as given: its rows' embeddings are not read)
      const Placed index{lead.inputs.put(given_rows)}, rows_given{lead.inputs.put(given)};
      if (stream) {
        kernels::scatter_rows_f32(lead.xf, static_cast<const int32_t*>(index.data()), static_cast<const float*>(rows_given.data()),
                                  static_cast<int64_t>(given_rows.size()), c.hidden);
        if (has_draft_) {  // the draft head reads the rows' embeddings in bf16
          std::vector<uint16_t> rounded(given.size() / 4);
          const float* wide = reinterpret_cast<const float*>(given.data());
          for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = f32_to_bf16(wide[i]);
          const Placed rows_rounded{lead.inputs.put(rounded)};
          kernels::scatter_rows_bf16(lead.x, static_cast<const int32_t*>(index.data()), static_cast<const uint16_t*>(rows_rounded.data()),
                                     static_cast<int64_t>(given_rows.size()), c.hidden);
        }
      } else {
        kernels::scatter_rows_bf16(lead.x, static_cast<const int32_t*>(index.data()), static_cast<const uint16_t*>(rows_given.data()),
                                   static_cast<int64_t>(given_rows.size()), c.hidden);
      }
    }
    if (has_draft_) {
      embed_ = stream ? lead.x : lead.alloc(R, c.hidden);  // the bf16 stream is overwritten by the layers: a copy of its start
      if (!stream) kernels::copy_rows(embed_, c.hidden * 2, lead.x, c.hidden * 2, c.hidden * 2, R);
    }
  }
  for (size_t p = 1; p < parts_.size(); ++p) {  // the stream to every other share
    Part& other = *parts_[p];
    {
      DeviceScope scope(other.device);
      other.x = nullptr;
      other.xf = nullptr;
      other.inv = static_cast<float*>(other.arena->alloc(static_cast<size_t>(R) * 4));
      if (stream) {
        other.xf = other.alloc_f32(R, c.hidden);
      } else {
        other.x = other.alloc(R, c.hidden);
      }
    }
    if (stream) {
      transfer(lead, lead.xf, other, other.xf, static_cast<size_t>(R * c.hidden) * 4);
    } else {
      transfer(lead, lead.x, other, other.x, static_cast<size_t>(R * c.hidden) * 2);
    }
  }
  const DType stream_dtype = stream ? DType::F32 : DType::BF16;
  const void* stream_ptr = stream ? static_cast<const void*>(lead.xf) : static_cast<const void*>(lead.x);
  // a norm of the stream into bf16; a bf16 layer output added to the stream
  auto norm = [&](Part& part, const std::string& weight, uint16_t* out) {
    if (stream) {
      kernels::row_inv_rms_f32(part.xf, part.inv, c.norm_eps, R, c.hidden);
      kernels::rms_norm_from_inv_f32_to_bf16(part.xf, part.inv, static_cast<const float*>(part.param(weight + ".f32").data.data()), out, R, c.hidden);
    } else {
      kernels::row_inv_rms(part.x, part.inv, c.norm_eps, R, c.hidden);
      kernels::rms_norm_from_inv_bf16(part.x, part.inv, part.w(weight), out, R, c.hidden);
    }
  };
  auto add = [&](Part& part, const uint16_t* y) {
    if (stream) {
      kernels::add_f32_bf16(part.xf, y, part.xf, R * c.hidden);
    } else {
      kernels::add_bf16(part.x, y, part.x, R * c.hidden);
    }
  };
  if (tap && !spanned) tap("embed", stream_ptr, stream_dtype, R, c.hidden);
  each([&](Part& part) {
    part.h = part.alloc(R, c.hidden);
    part.mix = part.alloc(R, c.hidden);
    if (async && cut) {  // the alternating buffers go on from the last call's: the peer may still read the last one
      part.own = static_cast<float*>(part.exchange[exchange_own_].data());
      part.peer = static_cast<float*>(part.exchange[1 - exchange_own_].data());
    } else {
      part.own = cut ? part.alloc_f32(R, c.hidden) : nullptr;
      part.peer = cut ? part.alloc_f32(R, c.hidden) : nullptr;  // direct exchange: the second of the alternating buffers
    }
    part.spare = part.peer;
  });
  lap("call: embedding");
  std::vector<size_t> marks(parts_.size());
  // A sublayer closes with its output added to the stream and the next norm of the stream. Over the fp32 stream that
  // is one launch a share (kernels::add_norm_f32_stream: the same codes as the kernels it stands for); with a tap set
  // the pieces are computed apart, so that the tap sees them.
  const bool fused = stream && !tap && kernels::add_norm_fits(c.hidden);
  auto close = [&](const std::string& next_norm, bool last) {
    std::vector<kernels::ShareTerms> ex;
    if (by_columns_) {  // the shares' columns first, all of them queued before the norms (one device: one queue)
      std::array<std::vector<kernels::ShareTerms>, 2> two = exchange_columns();
      each([&](Part& part) {
        kernels::sum_columns_to_bf16(two[0][static_cast<size_t>(part.index)], static_cast<int>(part.index), columns_of(part), R, c.hidden);
      });
      ex = std::move(two[1]);
    } else if (cut) {
      ex = exchange(true);
    }
    each([&](Part& part) {
      const float* weight = static_cast<const float*>(part.param(next_norm + ".f32").data.data());
      uint16_t* out = last ? part.final : part.h;
      if (cut) {
        kernels::add_norm_f32_stream_shares(ex[static_cast<size_t>(part.index)], nullptr, part.xf, weight, out, R, c.hidden, c.norm_eps);
      } else {
        kernels::add_norm_f32_stream(nullptr, nullptr, part.mix, part.xf, weight, out, R, c.hidden, c.norm_eps);
      }
    });
    if (cut) rotate();
    lap("layer: norms and residual adds");
  };
  each([&](Part& part) { part.final = part.alloc(R, c.hidden); });
  if (fused) {
    each([&](Part& part) { norm(part, layer_name(layer_first, "input_layernorm.weight"), part.h); });
    lap("layer: norms and residual adds");
  }
  for (int64_t i = layer_first; i < layer_last; ++i) {
    if (fused) {
      each([&](Part& part) {
        marks[static_cast<size_t>(part.index)] = part.arena->mark();
        if (c.full_attention[static_cast<size_t>(i)]) {
          attention_layer(part, i);
        } else {
          delta_layer(part, i);
        }
      });
      close(layer_name(i, "post_attention_layernorm.weight"), false);
      each([&](Part& part) { mlp(part, i); });
      const bool last = i + 1 == c.layers;
      close(last ? std::string("norm.weight") : layer_name(i + 1, "input_layernorm.weight"), last);
      each([&](Part& part) { part.arena->release(marks[static_cast<size_t>(part.index)]); });
      continue;
    }
    const bool given = spanned && span_given_mix != nullptr && i == layer_first;
    each([&](Part& part) {
      marks[static_cast<size_t>(part.index)] = part.arena->mark();
      if (given) return;
      norm(part, layer_name(i, "input_layernorm.weight"), part.h);
      lap("layer: norms and residual adds");
      if (c.full_attention[static_cast<size_t>(i)]) {
        attention_layer(part, i);
      } else {
        delta_layer(part, i);
      }
    });
    join(given ? span_given_mix : nullptr);
    const bool mixer_only = spanned && span_mixer_last && i + 1 == layer_last;
    each([&](Part& part) {
      if (tap && part.index == 0) tap("mix_" + std::to_string(i), part.mix, DType::BF16, R, c.hidden);
      if (mixer_only) return;
      add(part, part.mix);
      norm(part, layer_name(i, "post_attention_layernorm.weight"), part.h);
      lap("layer: norms and residual adds");
      mlp(part, i);
    });
    join();  // also without the MLP: the shares' exchanges keep their count and alternation (the sum is not read then)
    each([&](Part& part) {
      if (!mixer_only) {
        add(part, part.mix);
        if (stream_inject && stream) stream_inject(part.index, i, part.xf, R);
        if (tap && part.index == 0) tap("layer_" + std::to_string(i), stream_ptr, stream_dtype, R, c.hidden);
      }
      part.arena->release(marks[static_cast<size_t>(part.index)]);  // the next layer's launches queue behind this layer's: no wait
      lap("layer: norms and residual adds");
    });
  }
  if (!spanned) each([&](Part& part) {
    if (!fused) norm(part, "norm.weight", part.final);
    if (tap && part.index == 0) tap("final", part.final, DType::BF16, R, c.hidden);
    if (stream) {
      // bf16 operands, the fp32 accumulator kept
      part.logits = part.arena->alloc(static_cast<size_t>(R * part.vocab) * 4);
      product(part, part.final, part.w("lm_head.weight"), part.logits, R, c.hidden, part.vocab, true);
    } else {
      part.logits = linear(part, part.final, "lm_head.weight", R);
    }
    if (tap && !cut) tap("logits", part.logits, logits_dtype(), R, c.vocab);
  });
  lap("call: final norm and head");
  };
  const bool graphable = step_graphs_on_ && stream && !tap && !spanned && !time_phases && kernels::add_norm_fits(c.hidden) && (!cut || direct_) &&
                         given_rows.empty() && R <= graph_rows_ && parts_.size() <= static_cast<size_t>(kMaxShares);
  if (!graphable) {
    device_work();
  } else {
    // the attention's scratch for this call's launches, before any of them is captured (a new one waits for the device)
    each([&](Part& part) {
      const int64_t need = kernels::paged_attention_scratch_bytes(pieces_, part.kv_heads, part.heads / part.kv_heads, piece_tokens_max_, attention_bound(), kChunk);
      if (static_cast<int64_t>(part.scratch.nbytes()) < need) {
        cuda_synchronize();
        part.scratch = DeviceBuffer(static_cast<size_t>(need));
      }
    });
    const StepKey key = step_key(attention_bound());
    const auto found = step_graphs_.find(key);
    if (found != step_graphs_.end()) {
      replay_step(found->second);
    } else if (++step_seen_[key] < 2) {
      if (step_seen_.size() > 256) step_seen_.clear();  // shapes that came once
      device_work();
    } else {
      step_seen_.erase(key);
      capture_step(key, device_work);
    }
  }
  drawn_.queued = false;
  if (draws != nullptr) queue_draws(*draws->seeds, *draws->positions, draws->temperature);
  queue_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - queue_start).count();  // the draft head's fill waits
  if (has_draft_ && !spanned) {
    DeviceScope scope(lead.device);
    draft_fill_call(rows, before);
    for (size_t s = 0; s < rows.size(); ++s) {
      const int64_t kept = rows[s].commit < 0 ? rows[s].count : rows[s].commit;
      if (kept <= 0) continue;
      const int64_t last = row_begin_host_[s] + kept - 1;
      kernels::copy_rows(static_cast<uint16_t*>(last_final_.data()) + static_cast<int64_t>(rows[s].session) * c.hidden, c.hidden * 2, lead.final + last * c.hidden,
                         c.hidden * 2, c.hidden * 2, 1);
      last_pos_[static_cast<size_t>(rows[s].session)] = row_pos_host_[static_cast<size_t>(last)];
    }
  }
  if (async) {  // the call queued: the next takes the other set of small arrays, and own where this one left it
    if (cut) exchange_own_ = lead.own == lead.exchange[0].data() ? 0 : 1;
    each([&](Part& part) {
      if (part.span_inputs_done[span_parity_] == nullptr) part.span_inputs_done[span_parity_] = event_create();
      event_record(part.span_inputs_done[span_parity_]);
    });
    span_parity_ ^= 1;
  } else {
    sync();
    check_marks();
  }
  lap("call: the draft head's keys and values of the committed rows");
  for (LastCall& call : last_call_) call = LastCall{};
  for (size_t s = 0; s < rows.size(); ++s) {
    const int64_t kept = rows[s].commit < 0 ? rows[s].count : rows[s].commit;
    lengths_[static_cast<size_t>(rows[s].session)] += kept;
    pending_[static_cast<size_t>(rows[s].session)] = 0;  // the call applied them
    last_call_[static_cast<size_t>(rows[s].session)] = LastCall{row_begin_host_[s], kept, rows[s].count};
  }
}

void Rollout::accept(int32_t session, int64_t rows) {
  if (rows == 0) return;
  LastCall& call = last_call_.at(static_cast<size_t>(session));
  if (call.first < 0) throw std::runtime_error("rollout: the session had no rows in the last call");
  if (pending_[static_cast<size_t>(session)] != 0) throw std::runtime_error("rollout: rows of a call are kept once");
  if (rows < 0 || rows > std::min(call.count - call.commit, kStageRows)) throw std::runtime_error("rollout: more rows kept than the call staged");
  const int64_t last = call.first + call.commit + rows - 1;
  pending_[static_cast<size_t>(session)] = static_cast<int32_t>(rows);
  lengths_[static_cast<size_t>(session)] += rows;
  call.commit += rows;
  if (has_draft_) {  // the row the session's next row is fused with
    const Config& c = config_;
    Part& lead = lead_part();
    DeviceScope scope(lead.device);
    kernels::copy_rows(static_cast<uint16_t*>(last_final_.data()) + static_cast<int64_t>(session) * c.hidden, c.hidden * 2, lead.final + last * c.hidden,
                       c.hidden * 2, c.hidden * 2, 1);
    last_pos_[static_cast<size_t>(session)] = row_pos_host_[static_cast<size_t>(last)];
  }
}

const void* Rollout::logits() const {
  need_logits();
  if (parts_.size() != 1) throw std::runtime_error("rollout: logits() is the uncut model's; logits_bytes() gathers the shares'");
  return parts_[0]->logits;
}

std::vector<uint8_t> Rollout::logits_bytes() {
  need_logits();
  const size_t elem = dtype_size(logits_dtype());
  const int64_t V = config_.vocab;
  std::vector<uint8_t> all(static_cast<size_t>(rows_ * V) * elem);
  sync();
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    std::vector<uint8_t> share(static_cast<size_t>(rows_ * part.vocab) * elem);
    copy_device_to_host(share.data(), part.logits, share.size());
    for (int64_t r = 0; r < rows_; ++r)
      std::memcpy(all.data() + static_cast<size_t>(r * V + part.vocab_first) * elem, share.data() + static_cast<size_t>(r * part.vocab) * elem,
                  static_cast<size_t>(part.vocab) * elem);
  }
  return all;
}

void Rollout::set_heads(int64_t k) {
  if (k < 0 || k > 64) throw std::runtime_error("rollout: a head of 0 to 64 tokens");
  heads_ = k;
  drawn_.queued = false;  // draws already queued were queued without it
}

void Rollout::queue_draws(const std::vector<uint64_t>& seeds, const std::vector<int64_t>& positions, float temperature) {
  need_logits();
  if (static_cast<int64_t>(seeds.size()) != rows_ || static_cast<int64_t>(positions.size()) != rows_) throw std::runtime_error("rollout: one seed and one position per row of the last call");
  const int64_t R = rows_;
  const std::vector<float> temps(static_cast<size_t>(R), temperature);
  const bool wide = logits_dtype() == DType::F32;
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    CallBuffers& in = part.inputs;
    const uint64_t* seed = static_cast<const uint64_t*>(in.put(seeds));
    const int64_t* position = static_cast<const int64_t*>(in.put(positions));
    const float* temp = static_cast<const float*>(in.put(temps));
    const size_t scratch_bytes = static_cast<size_t>(kernels::sample_scratch_bytes(R));
    void* scratch = scratch_bytes > 0 ? in.take(scratch_bytes) : nullptr;
    int64_t* token = static_cast<int64_t*>(in.take(static_cast<size_t>(R) * 24));
    float* f = reinterpret_cast<float*>(token + R);
    if (shares() == 1) {  // the draws, then their log-probabilities from the tokens where they lie
      if (wide) {
        kernels::sample_gumbel_rows_f32(static_cast<const float*>(part.logits), seed, position, temp, token, R, config_.vocab, scratch);
        kernels::log_prob_rows_f32(static_cast<const float*>(part.logits), token, f, f + R, R, config_.vocab);
      } else {
        kernels::sample_gumbel_rows_bf16(static_cast<const uint16_t*>(part.logits), seed, position, temp, token, R, config_.vocab, scratch);
        kernels::log_prob_rows_bf16(static_cast<const uint16_t*>(part.logits), token, f, f + R, R, config_.vocab);
      }
    } else {
      // every share's winner under the same rule and noise with its sum, the share's (max, sum exp), and the logit of
      // its winner: the draw over the whole row is the winner with the larger sum, and that share holds its logit
      if (wide) {
        const float* z = static_cast<const float*>(part.logits);
        kernels::sample_gumbel_share_f32(z, part.vocab_first, seed, position, temp, token, f, R, part.vocab, scratch);
        kernels::max_sum_exp_rows_f32(z, f + R, f + 2 * R, R, part.vocab);
        kernels::pick_rows_f32(z, token, f + 3 * R, R, part.vocab, part.vocab_first);
      } else {
        const uint16_t* z = static_cast<const uint16_t*>(part.logits);
        kernels::sample_gumbel_share_bf16(z, part.vocab_first, seed, position, temp, token, f, R, part.vocab, scratch);
        kernels::max_sum_exp_rows_bf16(z, f + R, f + 2 * R, R, part.vocab);
        kernels::pick_rows_bf16(z, token, f + 3 * R, R, part.vocab, part.vocab_first);
      }
    }
    drawn_.out[static_cast<size_t>(part.index)] = token;
    if (heads_ > 0) {  // the share's k largest logits: the head over the whole row is taken from the shares' on the host
      float* values = static_cast<float*>(in.take(static_cast<size_t>(R * heads_) * 4));
      int32_t* index = static_cast<int32_t*>(in.take(static_cast<size_t>(R * heads_) * 4));
      void* top_scratch = in.take(static_cast<size_t>(kernels::top_rows_scratch_bytes(R, heads_)));
      const int64_t count = shares() == 1 ? config_.vocab : part.vocab, first = shares() == 1 ? 0 : part.vocab_first;
      if (wide) {
        kernels::top_rows_f32(static_cast<const float*>(part.logits), values, index, R, count, first, heads_, top_scratch);
      } else {
        kernels::top_rows_bf16(static_cast<const uint16_t*>(part.logits), values, index, R, count, first, heads_, top_scratch);
      }
      drawn_.head_values[static_cast<size_t>(part.index)] = values;
      drawn_.head_index[static_cast<size_t>(part.index)] = index;
    }
  }
  drawn_.queued = true;
  drawn_.read = false;
  drawn_.seeds = seeds;
  drawn_.positions = positions;
  drawn_.temperature = temperature;
}

void Rollout::read_draws() {
  const size_t R = static_cast<size_t>(rows_), P = parts_.size();
  std::vector<std::vector<int64_t>> token(P, std::vector<int64_t>(R));
  std::vector<std::vector<float>> f(P, std::vector<float>(4 * R));
  std::vector<uint8_t> block(R * 24);
  for (auto& owned : parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    DeviceScope scope(owned->device);
    copy_device_to_host(block.data(), drawn_.out[p], block.size());
    std::memcpy(token[p].data(), block.data(), R * 8);
    std::memcpy(f[p].data(), block.data() + R * 8, R * 16);
  }
  const size_t K = static_cast<size_t>(heads_);
  std::vector<std::vector<float>> head_values(P, std::vector<float>(R * K));
  std::vector<std::vector<int32_t>> head_index(P, std::vector<int32_t>(R * K));
  if (K > 0) {
    for (auto& owned : parts_) {
      const size_t p = static_cast<size_t>(owned->index);
      DeviceScope scope(owned->device);
      copy_device_to_host(head_values[p].data(), drawn_.head_values[p], R * K * 4);
      copy_device_to_host(head_index[p].data(), drawn_.head_index[p], R * K * 4);
    }
    drawn_.head_ids.assign(R * K, -1);
    drawn_.head_log_probs.assign(R * K, -INFINITY);
  }
  // a row's head: the k largest of the shares' own (a larger logit first, of equal ones the lower token), each less
  // the row's log sum exp the way the drawn token's is
  std::vector<std::pair<float, int32_t>> candidates;
  const auto head = [&](size_t r, const auto& log_prob_of) {
    candidates.clear();
    for (size_t p = 0; p < P; ++p)
      for (size_t j = 0; j < K; ++j)
        if (head_index[p][r * K + j] >= 0) candidates.emplace_back(head_values[p][r * K + j], head_index[p][r * K + j]);
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < std::min(K, candidates.size()); ++j) {
      drawn_.head_ids[r * K + j] = candidates[j].second;
      drawn_.head_log_probs[r * K + j] = log_prob_of(candidates[j].first);
    }
  };
  drawn_.tokens.assign(R, 0);
  drawn_.log_probs.assign(R, 0.0f);
  for (size_t r = 0; r < R; ++r) {
    if (P == 1) {
      drawn_.tokens[r] = token[0][r];
      drawn_.log_probs[r] = f[0][r];
      const float lse = f[0][R + r];  // log_prob_rows': a token's log-probability is its logit less this, in fp32
      if (K > 0) head(r, [&](float z) { return z - lse; });
      continue;
    }
    size_t winner = 0;  // shares in token order: a tie keeps the lower token
    for (size_t p = 1; p < P; ++p)
      if (f[p][r] > f[winner][r]) winner = p;
    drawn_.tokens[r] = token[winner][r];
    // the row's log sum exp from the shares' (max, sum exp) in share order, on the host in fp64
    double top = -INFINITY, sum = 0.0;
    for (size_t p = 0; p < P; ++p) top = std::max(top, static_cast<double>(f[p][R + r]));
    for (size_t p = 0; p < P; ++p) sum += static_cast<double>(f[p][2 * R + r]) * std::exp(static_cast<double>(f[p][R + r]) - top);
    const double lse = top + std::log(sum);
    drawn_.log_probs[r] = static_cast<float>(static_cast<double>(f[winner][3 * R + r]) - lse);
    if (K > 0) head(r, [&](float z) { return static_cast<float>(static_cast<double>(z) - lse); });
  }
  drawn_.read = true;
}

std::vector<int64_t> Rollout::sample(const std::vector<uint64_t>& seeds, const std::vector<int64_t>& positions, float temperature) {
  if (static_cast<int64_t>(seeds.size()) != rows_ || static_cast<int64_t>(positions.size()) != rows_) throw std::runtime_error("rollout: one seed and one position per row of the last call");
  if (!(drawn_.queued && drawn_.temperature == temperature && drawn_.seeds == seeds && drawn_.positions == positions)) queue_draws(seeds, positions, temperature);
  if (!drawn_.read) read_draws();
  lap("sampling: draws");
  return drawn_.tokens;
}

std::vector<float> Rollout::log_probs(const std::vector<int64_t>& targets) {
  need_logits();
  if (static_cast<int64_t>(targets.size()) != rows_) throw std::runtime_error("rollout: one target per row of the last call");
  if (drawn_.queued && drawn_.read && targets == drawn_.tokens) {  // of the draws: computed with them
    lap("sampling: log-probabilities");
    return drawn_.log_probs;
  }
  std::vector<float> host(static_cast<size_t>(rows_));
  if (shares() == 1) {
    Part& part = lead_part();
    const int64_t* ids = static_cast<const int64_t*>(part.inputs.put(targets));
    float* lp = static_cast<float*>(part.inputs.take(static_cast<size_t>(rows_) * 8));
    if (logits_dtype() == DType::F32) {
      kernels::log_prob_rows_f32(static_cast<const float*>(part.logits), ids, lp, lp + rows_, rows_, config_.vocab);
    } else {
      kernels::log_prob_rows_bf16(static_cast<const uint16_t*>(part.logits), ids, lp, lp + rows_, rows_, config_.vocab);
    }
    copy_device_to_host(host.data(), lp, host.size() * 4);
    lap("sampling: log-probabilities");
    return host;
  }
  // every share's (max, sum exp) and the target's logit from the share that holds it; the row's log sum exp from the
  // shares' in share order, on the host in fp64
  std::vector<float*> out(parts_.size());  // per share: max [rows], sum [rows], picked [rows]
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    std::vector<int64_t> local(targets.size());
    for (size_t r = 0; r < targets.size(); ++r) {
      const int64_t t = targets[r] - part.vocab_first;
      local[r] = t >= 0 && t < part.vocab ? t : -1;
    }
    const int64_t* index = static_cast<const int64_t*>(part.inputs.put(local));
    float* o = static_cast<float*>(part.inputs.take(static_cast<size_t>(rows_) * 12));
    out[static_cast<size_t>(part.index)] = o;
    if (logits_dtype() == DType::F32) {
      kernels::max_sum_exp_rows_f32(static_cast<const float*>(part.logits), o, o + rows_, rows_, part.vocab);
      kernels::pick_rows_f32(static_cast<const float*>(part.logits), index, o + 2 * rows_, rows_, part.vocab);
    } else {
      kernels::max_sum_exp_rows_bf16(static_cast<const uint16_t*>(part.logits), o, o + rows_, rows_, part.vocab);
      kernels::pick_rows_bf16(static_cast<const uint16_t*>(part.logits), index, o + 2 * rows_, rows_, part.vocab);
    }
  }
  std::vector<std::vector<float>> got(parts_.size(), std::vector<float>(static_cast<size_t>(rows_) * 3));
  for (auto& owned : parts_) {
    DeviceScope scope(owned->device);
    copy_device_to_host(got[static_cast<size_t>(owned->index)].data(), out[static_cast<size_t>(owned->index)], static_cast<size_t>(rows_) * 12);
  }
  for (int64_t r = 0; r < rows_; ++r) {
    double top = -INFINITY, sum = 0.0, target = 0.0;
    for (const auto& g : got) top = std::max(top, static_cast<double>(g[static_cast<size_t>(r)]));
    for (size_t p = 0; p < got.size(); ++p) {
      sum += static_cast<double>(got[p][static_cast<size_t>(rows_ + r)]) * std::exp(static_cast<double>(got[p][static_cast<size_t>(r)]) - top);
      const int64_t t = targets[static_cast<size_t>(r)] - parts_[p]->vocab_first;
      if (t >= 0 && t < parts_[p]->vocab) target = static_cast<double>(got[p][static_cast<size_t>(2 * rows_ + r)]);
    }
    host[static_cast<size_t>(r)] = static_cast<float>(target - (top + std::log(sum)));
  }
  lap("sampling: log-probabilities");
  return host;
}

std::vector<float> Rollout::log_probs_at(const std::vector<int64_t>& ids, int64_t per_row) {
  need_logits();
  if (per_row <= 0 || static_cast<int64_t>(ids.size()) != rows_ * per_row) throw std::runtime_error("rollout: per_row tokens for every row of the last call");
  const size_t R = static_cast<size_t>(rows_), K = static_cast<size_t>(per_row), P = parts_.size();
  const bool f32 = logits_dtype() == DType::F32;
  // every share: the rows' (max, sum exp) once, and the logits at the tokens it holds, a column of them a launch
  std::vector<float*> out(P);
  std::vector<int64_t> local(R);
  for (auto& owned : parts_) {
    Part& part = *owned;
    DeviceScope scope(part.device);
    float* o = static_cast<float*>(part.inputs.take((2 + K) * R * 4));
    out[static_cast<size_t>(part.index)] = o;
    if (P == 1) {  // one share: the row's log sum exp as log_prob_rows computes it (o + R; o: a token's, unused)
      std::fill(local.begin(), local.end(), 0);
      const int64_t* zero = static_cast<const int64_t*>(part.inputs.put(local));
      if (f32) {
        kernels::log_prob_rows_f32(static_cast<const float*>(part.logits), zero, o, o + R, rows_, config_.vocab);
      } else {
        kernels::log_prob_rows_bf16(static_cast<const uint16_t*>(part.logits), zero, o, o + R, rows_, config_.vocab);
      }
    } else if (f32) {
      kernels::max_sum_exp_rows_f32(static_cast<const float*>(part.logits), o, o + R, rows_, part.vocab);
    } else {
      kernels::max_sum_exp_rows_bf16(static_cast<const uint16_t*>(part.logits), o, o + R, rows_, part.vocab);
    }
    for (size_t j = 0; j < K; ++j) {
      for (size_t r = 0; r < R; ++r) {
        const int64_t t = ids[r * K + j] - part.vocab_first;
        local[r] = t >= 0 && t < part.vocab ? t : -1;
      }
      const int64_t* index = static_cast<const int64_t*>(part.inputs.put(local));
      if (f32) {
        kernels::pick_rows_f32(static_cast<const float*>(part.logits), index, o + (2 + j) * R, rows_, part.vocab);
      } else {
        kernels::pick_rows_bf16(static_cast<const uint16_t*>(part.logits), index, o + (2 + j) * R, rows_, part.vocab);
      }
    }
  }
  std::vector<std::vector<float>> got(P, std::vector<float>((2 + K) * R));
  for (auto& owned : parts_) {
    DeviceScope scope(owned->device);
    copy_device_to_host(got[static_cast<size_t>(owned->index)].data(), out[static_cast<size_t>(owned->index)], (2 + K) * R * 4);
  }
  // a token's log-probability: its logit less the row's log sum exp, the way a drawn token's and its head's are (one
  // share: in fp32 from the share's own; more: from the shares' in share order, in fp64)
  std::vector<float> host(R * K, -INFINITY);
  for (size_t r = 0; r < R; ++r) {
    double top = -INFINITY, sum = 0.0, lse = 0.0;
    if (P > 1) {
      for (const auto& g : got) top = std::max(top, static_cast<double>(g[r]));
      for (const auto& g : got) sum += static_cast<double>(g[R + r]) * std::exp(static_cast<double>(g[r]) - top);
      lse = top + std::log(sum);
    }
    for (size_t j = 0; j < K; ++j) {
      const int64_t id = ids[r * K + j];
      if (id < 0 || id >= config_.vocab) continue;  // no token: left at -inf
      for (size_t p = 0; p < P; ++p) {
        const int64_t t = id - parts_[p]->vocab_first;
        if (t < 0 || t >= parts_[p]->vocab) continue;
        const float z = got[p][(2 + j) * R + r];
        host[r * K + j] = P == 1 ? z - got[0][R + r] : static_cast<float>(static_cast<double>(z) - lse);
      }
    }
  }
  lap("sampling: log-probabilities");
  return host;
}

}  // namespace flashrt_train::qwen3_5
