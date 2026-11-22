#include "models/qwen3_5/optimizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <thread>

#include "core/safetensors.h"
#include "kernels/kernels.h"

namespace flashrt_train::qwen3_5 {
namespace {

// Runs f(first, last) over [0, n) in slices of a fixed size on a few threads; slices are independent.
template <typename F>
void parallel_slices(int64_t n, F&& f) {
  constexpr int64_t kGrain = int64_t{1} << 22;
  const int64_t slices = (n + kGrain - 1) / kGrain;
  if (slices <= 1) {
    f(int64_t{0}, n);
    return;
  }
  const int64_t threads = std::min<int64_t>(slices, std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
  std::vector<std::thread> pool;
  for (int64_t t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int64_t s = t; s < slices; s += threads) f(s * kGrain, std::min(n, (s + 1) * kGrain));
    });
  }
  for (auto& th : pool) th.join();
}

// The sum of squares of a host array in fp64: slices of a fixed size summed in order, the slices' sums in order
// (the same bits whatever the threads).
double sum_squares(const std::vector<float>& x) {
  constexpr int64_t kGrain = int64_t{1} << 22;
  const int64_t n = static_cast<int64_t>(x.size()), slices = (n + kGrain - 1) / kGrain;
  std::vector<double> part(static_cast<size_t>(std::max<int64_t>(slices, 1)), 0.0);
  parallel_slices(n, [&](int64_t first, int64_t last) {
    double s = 0.0;
    for (int64_t i = first; i < last; ++i) s += static_cast<double>(x[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
    part[static_cast<size_t>(first / kGrain)] = s;
  });
  double total = 0.0;
  for (const double p : part) total += p;
  return total;
}

bool trained(const std::string& name, const Param& p) { return !p.pieces.empty() && !name.starts_with("mtp."); }

int64_t width_of(const Param& p) { return numel(p.shape) / p.shape.at(0); }

// The checkpoint's tensors by name: the files' mappings and entries.
struct Sources {
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  std::map<std::string, std::pair<const SafetensorsFile*, const SafetensorsEntry*>> tensors;
  std::vector<std::string> order;  // the files' tensors in file order, then entry order

  explicit Sources(const std::string& dir) {
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      const std::string name = entry.path().filename().string();
      if (name.starts_with("model") && name.ends_with(".safetensors")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    for (const std::string& path : paths) {
      files.push_back(std::make_unique<SafetensorsFile>(path));
      for (const SafetensorsEntry& e : files.back()->entries()) {
        tensors[e.name] = {files.back().get(), &e};
        order.push_back(e.name);
      }
    }
  }
  // element (row, col) of a tensor in fp32
  float at(const std::pair<const SafetensorsFile*, const SafetensorsEntry*>& t, int64_t row, int64_t col) const {
    const SafetensorsEntry& e = *t.second;
    const int64_t width = numel(e.shape) / e.shape.at(0), i = row * width + col;
    const uint8_t* data = t.first->data(e);
    if (e.dtype == DType::F32) {
      float v;
      std::memcpy(&v, data + i * 4, 4);
      return v;
    }
    if (e.dtype == DType::BF16) {
      uint16_t v;
      std::memcpy(&v, data + i * 2, 2);
      return bf16_to_f32(v);
    }
    throw std::runtime_error("optimizer: " + e.name + " is neither bf16 nor fp32");
  }
};

}  // namespace

Optimizer::Optimizer(Rollout& rollout, const Config& config) : rollout_(rollout), config_(config) {
  // the trained parameters, by name then share; a whole one once with every share that holds it
  std::map<std::string, std::vector<int64_t>> holders;
  for (auto& owned : rollout_.parts_)
    for (const auto& [name, p] : owned->params)
      if (trained(name, p)) holders[name].push_back(owned->index);
  for (auto& [name, shares] : holders) {
    std::sort(shares.begin(), shares.end());
    const Param& first = rollout_.parts_[static_cast<size_t>(shares[0])]->param(name);
    if (first.whole) {
      State s;
      s.name = name;
      s.holders = shares;
      s.count = numel(first.shape);
      s.pieces = first.pieces;
      states_.push_back(std::move(s));
    } else {
      for (const int64_t share : shares) {
        const Param& p = rollout_.parts_[static_cast<size_t>(share)]->param(name);
        if (p.whole) throw std::runtime_error("optimizer: " + name + " is whole on one share and cut on another");
        State s;
        s.name = name;
        s.holders = {share};
        s.count = numel(p.shape);
        s.pieces = p.pieces;
        states_.push_back(std::move(s));
      }
    }
  }
  for (size_t i = 0; i < states_.size(); ++i)
    for (const int64_t share : states_[i].holders) index_[{states_[i].name, share}] = i;
  // the masters from the checkpoint, through the pieces; every element of a parameter from one piece
  const Sources sources(rollout_.model_dir());
  for (State& s : states_) {
    const Param& p = rollout_.parts_[static_cast<size_t>(s.holders[0])]->param(s.name);
    const int64_t width = width_of(p);
    s.master.assign(static_cast<size_t>(s.count), 0.0f);
    int64_t filled = 0;
    for (const Piece& piece : s.pieces) {
      const auto found = sources.tensors.find(piece.source);
      if (found == sources.tensors.end()) throw std::runtime_error("optimizer: the checkpoint has no " + piece.source);
      if (piece.cols != width) throw std::runtime_error("optimizer: a piece of " + s.name + " is not as wide as the parameter");
      for (int64_t r = 0; r < piece.rows; ++r)
        for (int64_t col = 0; col < piece.cols; ++col)
          s.master[static_cast<size_t>((piece.row + r) * width + col)] = sources.at(found->second, piece.source_row + r, piece.source_col + col);
      filled += piece.rows * piece.cols;
    }
    if (filled != s.count) throw std::runtime_error("optimizer: the pieces of " + s.name + " do not cover it");
    s.exp_avg.assign(static_cast<size_t>(s.count), 0.0f);
    s.exp_avg_sq.assign(static_cast<size_t>(s.count), 0.0f);
  }
}

Optimizer::State& Optimizer::state(int64_t share, const std::string& name) {
  const auto it = index_.find({name, share});
  if (it == index_.end()) throw std::runtime_error("optimizer: share " + std::to_string(share) + " has no trained parameter " + name);
  return states_[it->second];
}

void Optimizer::add(State& s, const float* host, int64_t count) {
  if (count != s.count) throw std::runtime_error("optimizer: a gradient of " + s.name + " of another size than the parameter");
  if (!s.has_grad) {
    s.grad.assign(host, host + count);
    s.has_grad = true;
    return;
  }
  float* g = s.grad.data();
  parallel_slices(count, [&](int64_t first, int64_t last) {
    for (int64_t i = first; i < last; ++i) g[i] += host[i];
  });
}

void Optimizer::accumulate(int64_t share, const std::string& name, const float* gradient, int64_t count) {
  State& s = state(share, name);
  std::vector<float> host(static_cast<size_t>(count));
  DeviceScope scope(rollout_.parts_.at(static_cast<size_t>(share))->device);
  copy_device_to_host(host.data(), gradient, static_cast<size_t>(count) * 4);
  add(s, host.data(), count);
}

void Optimizer::accumulate_host(int64_t share, const std::string& name, const float* gradient, int64_t count) { add(state(share, name), gradient, count); }

// The parameter's elements [first, first + n) in every share that holds it, from the updated masters (on `device`):
// bf16 parameters the masters rounded; an fp32 one (A_log, dt_bias) the masters as the profile keeps it (under
// fp32_stream rounded through bf16, as the rollout loads it); a norm's widened copy for the fp32 stream with them.
void Optimizer::write_back(State& s, const float* master_device, int64_t first, int64_t n, int device) {
  const bool through_bf16 = rollout_.profile() == Profile::fp32_stream;
  std::vector<float> master(static_cast<size_t>(n));
  {
    DeviceScope scope(device);
    copy_device_to_host(master.data(), master_device, static_cast<size_t>(n) * 4);
  }
  std::vector<uint16_t> rounded(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) rounded[static_cast<size_t>(i)] = f32_to_bf16(master[static_cast<size_t>(i)]);
  for (const int64_t share : s.holders) {
    auto& part = *rollout_.parts_[static_cast<size_t>(share)];
    DeviceScope scope(part.device);
    Param& p = part.params.at(s.name);
    if (p.dtype == DType::BF16) {
      copy_host_to_device(static_cast<uint16_t*>(p.data.data()) + first, rounded.data(), static_cast<size_t>(n) * 2);
      const auto wide = part.params.find(s.name + ".f32");
      if (wide != part.params.end()) {
        std::vector<float> widened(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) widened[static_cast<size_t>(i)] = bf16_to_f32(rounded[static_cast<size_t>(i)]);
        copy_host_to_device(static_cast<float*>(wide->second.data.data()) + first, widened.data(), static_cast<size_t>(n) * 4);
      }
    } else if (p.dtype == DType::F32) {
      std::vector<float> value(master);
      if (through_bf16)
        for (int64_t i = 0; i < n; ++i) value[static_cast<size_t>(i)] = bf16_to_f32(rounded[static_cast<size_t>(i)]);
      copy_host_to_device(static_cast<float*>(p.data.data()) + first, value.data(), static_cast<size_t>(n) * 4);
    } else {
      throw std::runtime_error("optimizer: " + s.name + " is neither bf16 nor fp32");
    }
  }
}

Optimizer::Result Optimizer::step(double lr) {
  Result r;
  // the global norm: a parameter's sum of squares in fp64, the parameters' in their order
  double squares = 0.0;
  for (const State& s : states_)
    if (s.has_grad) squares += sum_squares(s.grad);
  r.norm = std::sqrt(squares);
  if (!std::isfinite(r.norm)) {
    r.skipped = true;
  } else if (config_.max_grad_norm > 0.0) {
    // torch: clip_coef = max_norm / (total_norm + 1e-6), clamped at 1, in the norm's dtype (fp32)
    const float total = static_cast<float>(r.norm);
    r.coefficient = std::min(static_cast<float>(config_.max_grad_norm) / (total + 1e-6f), 1.0f);
  }
  if (!r.skipped) {
    ++steps_;
    // the device buffers of a slice, per device
    std::map<int, std::array<DeviceBuffer, 4>> slots;
    for (State& s : states_) {
      if (!s.has_grad) continue;
      ++s.step;
      ++r.parameters;
      const int device = rollout_.parts_[static_cast<size_t>(s.holders[0])]->device;
      DeviceScope scope(device);
      auto& b = slots[device];
      if (b[0].data() == nullptr)
        for (auto& buffer : b) buffer = DeviceBuffer(static_cast<size_t>(kSlice) * 4);
      for (int64_t first = 0; first < s.count; first += kSlice) {
        const int64_t n = std::min(kSlice, s.count - first);
        const size_t bytes = static_cast<size_t>(n) * 4;
        copy_host_to_device(b[0].data(), s.master.data() + first, bytes);
        copy_host_to_device(b[1].data(), s.grad.data() + first, bytes);
        copy_host_to_device(b[2].data(), s.exp_avg.data() + first, bytes);
        copy_host_to_device(b[3].data(), s.exp_avg_sq.data() + first, bytes);
        kernels::adamw_step_foreach(DType::F32, b[0].data(), b[1].data(), b[2].data(), b[3].data(), n, r.coefficient, lr, config_.beta1, config_.beta2, config_.eps,
                                    config_.weight_decay, s.step);
        copy_device_to_host(s.master.data() + first, b[0].data(), bytes);
        copy_device_to_host(s.exp_avg.data() + first, b[2].data(), bytes);
        copy_device_to_host(s.exp_avg_sq.data() + first, b[3].data(), bytes);
        write_back(s, static_cast<const float*>(b[0].data()), first, n, device);
      }
    }
    if (!rollout_.draft_list_host_.empty()) rollout_.set_draft_list(std::vector<int64_t>(rollout_.draft_list_host_));  // its rows of lm_head
  }
  for (State& s : states_) s.has_grad = false;
  return r;
}

void Optimizer::save(const std::string& dir) const {
  std::filesystem::create_directories(dir);
  const std::string from = rollout_.model_dir();
  const Sources sources(from);
  // the states that hold a piece of each source tensor
  std::map<std::string, std::vector<const State*>> by_source;
  for (const State& s : states_) {
    std::vector<std::string> seen;
    for (const Piece& piece : s.pieces)
      if (std::find(seen.begin(), seen.end(), piece.source) == seen.end()) {
        seen.push_back(piece.source);
        by_source[piece.source].push_back(&s);
      }
  }
  std::vector<SafetensorsTensor> tensors;
  for (const std::string& name : sources.order) {
    const SafetensorsEntry& e = *sources.tensors.at(name).second;
    tensors.push_back(SafetensorsTensor{name, e.dtype, e.shape, nullptr});
  }
  std::vector<uint8_t> bytes;  // the tensor being written
  write_safetensors(dir + "/model.safetensors", tensors, {{"format", "pt"}}, [&](size_t i) {
    SafetensorsTensor& t = tensors[i];
    const auto& source = sources.tensors.at(t.name);
    const auto trained_here = by_source.find(t.name);
    if (trained_here == by_source.end()) {  // as it was
      t.data = source.first->data(*source.second);
      return;
    }
    const int64_t n = numel(t.shape), width = n / t.shape.at(0);
    std::vector<float> values(static_cast<size_t>(n), 0.0f);
    std::vector<uint8_t> covered(static_cast<size_t>(n), 0);
    for (const State* s : trained_here->second) {
      for (const Piece& piece : s->pieces) {  // a piece is as wide as its parameter (checked when the masters were read)
        if (piece.source != t.name) continue;
        for (int64_t r = 0; r < piece.rows; ++r)
          for (int64_t col = 0; col < piece.cols; ++col) {
            const int64_t at = (piece.source_row + r) * width + piece.source_col + col;
            values[static_cast<size_t>(at)] = s->master[static_cast<size_t>((piece.row + r) * piece.cols + col)];
            covered[static_cast<size_t>(at)] = 1;
          }
      }
    }
    if (std::find(covered.begin(), covered.end(), 0) != covered.end()) throw std::runtime_error("optimizer: the masters do not cover " + t.name);
    if (t.dtype == DType::BF16) {
      bytes.resize(static_cast<size_t>(n) * 2);
      uint16_t* out = reinterpret_cast<uint16_t*>(bytes.data());
      for (int64_t j = 0; j < n; ++j) out[j] = f32_to_bf16(values[static_cast<size_t>(j)]);
    } else if (t.dtype == DType::F32) {
      bytes.resize(static_cast<size_t>(n) * 4);
      std::memcpy(bytes.data(), values.data(), bytes.size());
    } else {
      throw std::runtime_error("optimizer: " + t.name + " is neither bf16 nor fp32");
    }
    t.data = bytes.data();
  });
  for (const auto& entry : std::filesystem::directory_iterator(from)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("model") && name.ends_with(".safetensors")) continue;
    if (!entry.is_regular_file()) continue;
    std::filesystem::copy_file(entry.path(), std::filesystem::path(dir) / name, std::filesystem::copy_options::overwrite_existing);
  }
}

Optimizer::View Optimizer::view(int64_t share, const std::string& name) const {
  const auto it = index_.find({name, share});
  if (it == index_.end()) return {};
  const State& s = states_[it->second];
  return View{&s.master, &s.exp_avg, &s.exp_avg_sq, &s.grad, s.step, s.has_grad};
}

std::vector<std::pair<int64_t, std::string>> Optimizer::parameters() const {
  std::vector<std::pair<int64_t, std::string>> out;
  for (const State& s : states_) out.emplace_back(s.holders[0], s.name);
  return out;
}

}  // namespace flashrt_train::qwen3_5
