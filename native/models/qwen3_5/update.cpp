#include "models/qwen3_5/update.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include "kernels/kernels.h"

#include <cuda_runtime_api.h>

namespace flashrt_train::qwen3_5 {
namespace {

std::string layer_name(int64_t layer, const char* rest) { return "layers." + std::to_string(layer) + "." + rest; }

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// c [m, n] fp32 (+)= a^T b, a [rows, m] and b [rows, n] bf16: a weight's gradient from the adjoint of a product's
// output and the product's input.
void weight_grad(Blas& blas, const uint16_t* a, int64_t m, const uint16_t* b, int64_t n, int64_t rows, float* c, bool accumulate = true) {
  blas.matmul(DType::BF16, DType::F32, true, a, rows, m, m, rows * m, false, b, rows, n, n, rows * n, c, n, m * n, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

// dx [rows, in] fp32 (+)= dy [rows, out] w [out, in]: a product's input adjoint, the fp32 sums kept.
void input_grad(Blas& blas, const uint16_t* dy, const uint16_t* w, float* dx, int64_t rows, int64_t in, int64_t out, bool accumulate) {
  blas.matmul(DType::BF16, DType::F32, false, dy, rows, out, out, rows * out, false, w, out, in, in, out * in, dx, in, rows * in, 1, 1.0f, accumulate ? 1.0f : 0.0f);
}

// c [batch][m][n] fp32 = alpha op(a) op(b) + beta c over a batch of bf16 matrices, each array with its own stride
// from a batch element to the next (the elements may be the first rows of longer arrays).
void products(Blas& blas, bool ta, const uint16_t* a, int64_t a_rows, int64_t a_cols, int64_t a_stride, bool tb, const uint16_t* b, int64_t b_rows, int64_t b_cols,
              int64_t b_stride, float* c, int64_t c_cols, int64_t c_stride, int64_t batch, float alpha = 1.0f, float beta = 0.0f) {
  blas.matmul(DType::BF16, DType::F32, ta, a, a_rows, a_cols, a_cols, a_stride, tb, b, b_rows, b_cols, b_cols, b_stride, c, c_cols, c_stride, batch, alpha, beta);
}

}  // namespace

Update::Update(Rollout& rollout, int64_t chunk, int64_t stride) : rollout_(rollout), chunk_(chunk), stride_(stride) {
  if (rollout_.profile() != Profile::fp32_stream) throw std::runtime_error("update: the fp32_stream profile only");
  if (chunk_ <= 0) throw std::runtime_error("update: a chunk of no rows");
  if (stride_ < 0) throw std::runtime_error("update: a negative stride");
  if (const char* form = std::getenv("FRT_TRAIN_LM_DELTA_BACKWARD")) {
    if (std::string(form) != "plain" && std::string(form) != "columns") throw std::runtime_error("FRT_TRAIN_LM_DELTA_BACKWARD: plain or columns");
    plain_delta_ = std::string(form) == "plain";
  }
  grads_.resize(rollout_.parts_.size());
  pool_.resize(rollout_.parts_.size());
  sums_.resize(rollout_.parts_.size());
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    arenas_.push_back(std::make_unique<Arena>(size_t{64} << 20));
    blas_.push_back(std::make_unique<Blas>());  // the backward's products: the heuristic's choice for each shape
  }
}

Update::~Update() {
  {
    DeviceScope scope(rollout_.lead_part().device);
    tape_.clear();
    host_tape_.clear();
    adjoint_.reset();
    spare_.reset();
  }
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    grads_[static_cast<size_t>(owned->index)].clear();
    pool_[static_cast<size_t>(owned->index)].clear();
    sums_[static_cast<size_t>(owned->index)].reset();
    arenas_[static_cast<size_t>(owned->index)].reset();
    blas_[static_cast<size_t>(owned->index)].reset();
  }
}

void Update::zero() {
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    for (auto& [name, buffer] : grads_[static_cast<size_t>(owned->index)]) zero_device(buffer.data(), buffer.nbytes());
  }
}

float* Update::grad_buffer(Part& part, const std::string& name) {
  auto& grads = grads_[static_cast<size_t>(part.index)];
  auto it = grads.find(name);
  if (it == grads.end()) {
    const Param& p = part.param(name);
    it = grads.emplace(name, take_buffer(part, static_cast<size_t>(numel(p.shape)) * 4)).first;
  }
  return static_cast<float*>(it->second.data());
}

DeviceBuffer Update::take_buffer(Part& part, size_t nbytes) {
  auto& pool = pool_[static_cast<size_t>(part.index)];
  DeviceBuffer b;
  const auto found = pool.find(nbytes);
  if (found != pool.end()) {
    b = std::move(found->second);
    pool.erase(found);
  } else {
    b = DeviceBuffer(nbytes);
  }
  check_cuda(cudaMemsetAsync(b.data(), 0, nbytes, static_cast<cudaStream_t>(compute_stream())), "cudaMemsetAsync");
  return b;
}

const float* Update::grad(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  return it == grads.end() ? nullptr : static_cast<const float*>(it->second.data());
}

std::vector<float> Update::grad_host(int64_t share, const std::string& name) const {
  const auto& grads = grads_.at(static_cast<size_t>(share));
  const auto it = grads.find(name);
  if (it == grads.end()) return {};
  DeviceScope scope(rollout_.parts_[static_cast<size_t>(share)]->device);
  cuda_synchronize();
  std::vector<float> host(it->second.nbytes() / 4);
  copy_device_to_host(host.data(), it->second.data(), it->second.nbytes());
  return host;
}

float* Update::floats(Part& part, int64_t n) { return static_cast<float*>(arena(part).alloc(static_cast<size_t>(n) * 4)); }
uint16_t* Update::halves(Part& part, int64_t n) { return static_cast<uint16_t*>(arena(part).alloc(static_cast<size_t>(n) * 2)); }

void Update::reserve(Part& part, int64_t bytes) {
  Arena& a = arena(part);
  if (static_cast<int64_t>(a.capacity()) >= bytes) return;
  if (a.used() != 0) throw std::runtime_error("update: an arena asked to grow while in use");
  DeviceScope scope(part.device);
  cuda_synchronize();
  a.resize(static_cast<size_t>(bytes));
}

void Update::carry(Part& from, const void* src, Part& to, void* dst, size_t nbytes) {
  if (from.device == to.device) {
    DeviceScope scope(to.device);
    copy_device_to_device(dst, src, nbytes);
    return;
  }
  {
    DeviceScope scope(from.device);
    cuda_synchronize();
  }
  DeviceScope scope(to.device);
  copy_peer_async(dst, to.device, src, from.device, nbytes);
  cuda_synchronize();
}

std::vector<float> Update::adjoint() const {
  DeviceScope scope(rollout_.lead_part().device);
  cuda_synchronize();
  std::vector<float> host(adjoint_.nbytes() / 4);
  copy_device_to_host(host.data(), adjoint_.data(), adjoint_.nbytes());
  return host;
}

void Update::set_adjoint(const std::vector<float>& host) {
  if (host.size() * 4 != adjoint_.nbytes()) throw std::runtime_error("update: an adjoint of another size than the trajectory's");
  DeviceScope scope(rollout_.lead_part().device);
  copy_host_to_device(adjoint_.data(), host.data(), adjoint_.nbytes());
}

// ---- the forward ---------------------------------------------------------------------------------------------

bool Update::kept(int64_t boundary) const {
  const int64_t L = rollout_.config().layers;
  if (boundary == 0 || boundary == 2 * L) return true;
  return boundary % 2 == 0 && (boundary / 2) % stride_ == 0;
}

float* Update::tape(int64_t boundary) const {
  void* p = tape_.at(static_cast<size_t>(boundary)).data();
  if (p == nullptr) throw std::runtime_error("update: boundary " + std::to_string(boundary) + " of the stream is not on the device (span() first)");
  return static_cast<float*>(p);
}

void Update::hold(int64_t boundary) {
  DeviceBuffer& b = tape_[static_cast<size_t>(boundary)];
  if (b.data() == nullptr) b = DeviceBuffer(static_cast<size_t>(rows_ * rollout_.config().hidden) * 4);
}

void Update::forward(const SessionRows& rows, const std::vector<int64_t>& targets, std::vector<float>* log_probs, const std::vector<int64_t>* at_ids,
                     int64_t per_row, std::vector<float>* at_log_probs) {
  const Config& c = rollout_.config();
  const int64_t T = rows.count, H = c.hidden, L = c.layers;
  if (T <= 0 || static_cast<int64_t>(targets.size()) != T) throw std::runtime_error("update: one target per row of the trajectory");
  if (at_ids != nullptr && (per_row <= 0 || static_cast<int64_t>(at_ids->size()) != T * per_row)) throw std::runtime_error("update: per_row tokens for every row");
  Part& lead = rollout_.lead_part();
  rows_ = T;
  session_ = rows.session;
  input_ids_.assign(rows.ids, rows.ids + T);
  input_pos_.assign(rows.pos, rows.pos + 3 * T);
  ids_.assign(rows.ids, rows.ids + T);
  pos_.resize(static_cast<size_t>(T));
  for (int64_t r = 0; r < T; ++r) {
    pos_[static_cast<size_t>(r)] = {rows.pos[r], rows.pos[T + r], rows.pos[2 * T + r]};
    if (rows.embed_at != nullptr && rows.embed_at[r] >= 0) ids_[static_cast<size_t>(r)] = -1;
  }
  const size_t boundary_bytes = static_cast<size_t>(T * H) * 4;
  {
    DeviceScope scope(lead.device);
    tape_.clear();
    tape_.resize(static_cast<size_t>(2 * L + 1));
    host_tape_.clear();
    host_tape_.resize(static_cast<size_t>(2 * L + 1));
    span_first_ = span_last_ = -1;
    if (stride_ == 0) {
      for (int64_t b = 0; b < 2 * L + 1; ++b) hold(b);
    } else {
      for (int64_t b = 0; b < 2 * L + 1; ++b)
        if (kept(b)) host_tape_[static_cast<size_t>(b)].reset(new float[static_cast<size_t>(T * H)]);
    }
    adjoint_ = DeviceBuffer(boundary_bytes);
    spare_ = DeviceBuffer(boundary_bytes);
    zero_device(adjoint_.data(), adjoint_.nbytes());
  }
  if (log_probs != nullptr) log_probs->assign(static_cast<size_t>(T), 0.0f);
  if (at_log_probs != nullptr) at_log_probs->assign(static_cast<size_t>(T * std::max<int64_t>(per_row, 0)), 0.0f);

  int64_t first = 0, count = 0;  // the chunk the tap is called for
  // a boundary's rows of the chunk, as the forward gives them: on the device (stride 0) or into the kept host copy
  auto store = [&](int64_t boundary, const void* data) {
    const size_t at = static_cast<size_t>(first * H), bytes = static_cast<size_t>(count * H) * 4;
    if (stride_ == 0) {
      copy_device_to_device(tape(boundary) + at, data, bytes);
    } else if (kept(boundary)) {
      copy_device_to_host(host_tape_[static_cast<size_t>(boundary)].get() + at, data, bytes);
    }
  };
  rollout_.tap = [&](const std::string& name, const void* data, DType dtype, int64_t tap_rows, int64_t dim) {
    if (name == "final" || name == "logits") return;
    if (tap_rows != count || dim != H) throw std::runtime_error("update: a boundary of another shape than the chunk's");
    DeviceScope scope(lead.device);
    if (name == "embed") {
      if (dtype != DType::F32) throw std::runtime_error("update: the stream is not fp32");
      store(0, data);
    } else if (name.rfind("mix_", 0) == 0) {  // the stream between the layer's halves: its input + the mixer's output
      if (stride_ != 0) return;                // with a stride, a span computes it again
      const int64_t i = std::stoll(name.substr(4));
      const size_t at = static_cast<size_t>(first * H);
      kernels::add_f32_bf16(layer_input(i) + at, static_cast<const uint16_t*>(data), tape(1 + 2 * i) + at, count * H);
    } else if (name.rfind("layer_", 0) == 0) {
      store(2 + 2 * std::stoll(name.substr(6)), data);
    }
  };
  struct Untap {
    Rollout& r;
    ~Untap() { r.tap = nullptr; }
  } untap{rollout_};

  rollout_.reset(rows.session);
  const size_t given_bytes = static_cast<size_t>(H) * 4;
  for (first = 0; first < T; first += chunk_) {
    count = std::min(chunk_, T - first);
    std::vector<int64_t> pos(static_cast<size_t>(3 * count));
    for (int axis = 0; axis < 3; ++axis) std::copy_n(rows.pos + axis * T + first, count, pos.begin() + axis * count);
    SessionRows piece{rows.session, count, rows.ids + first, pos.data()};
    std::vector<int32_t> at;
    if (rows.embed_at != nullptr) {
      int32_t low = INT32_MAX;
      for (int64_t r = 0; r < count; ++r)
        if (rows.embed_at[first + r] >= 0) low = std::min(low, rows.embed_at[first + r]);
      if (low != INT32_MAX) {
        at.resize(static_cast<size_t>(count));
        for (int64_t r = 0; r < count; ++r) at[static_cast<size_t>(r)] = rows.embed_at[first + r] >= 0 ? rows.embed_at[first + r] - low : -1;
        piece.embeds = static_cast<const char*>(rows.embeds) + static_cast<size_t>(low) * given_bytes;
        piece.embed_at = at.data();
      }
    }
    rollout_.append({piece});
    if (log_probs != nullptr) {
      const std::vector<float> lp = rollout_.log_probs(std::vector<int64_t>(targets.begin() + first, targets.begin() + first + count));
      std::copy(lp.begin(), lp.end(), log_probs->begin() + first);
    }
    if (at_ids != nullptr && at_log_probs != nullptr) {
      const std::vector<float> lp = rollout_.log_probs_at(std::vector<int64_t>(at_ids->begin() + first * per_row, at_ids->begin() + (first + count) * per_row), per_row);
      std::copy(lp.begin(), lp.end(), at_log_probs->begin() + first * per_row);
    }
  }
  DeviceScope scope(lead.device);
  cuda_synchronize();
}

// The boundaries of the layers first .. last - 1 on the device: with a stride, computed again from the kept input of
// the span's first layer by the rollout's span of those layers over the trajectory's rows, chunk by chunk, into a
// session reset for it.
void Update::span(int64_t first, int64_t last) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, L = c.layers;
  if (first < 0 || last <= first || last > L) throw std::runtime_error("update: a span of no layers or past the model's");
  if (stride_ == 0 || (span_first_ == first && span_last_ == last)) return;
  if (first % stride_ != 0) throw std::runtime_error("update: a span that does not start at a kept boundary");
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  cuda_synchronize();
  for (DeviceBuffer& b : tape_) b.reset();
  span_first_ = span_last_ = -1;
  const int64_t in = first == 0 ? 0 : 2 * first;
  hold(in);
  copy_host_to_device(tape(in), host_tape_[static_cast<size_t>(in)].get(), static_cast<size_t>(T * H) * 4);
  for (int64_t i = first; i < last; ++i) {
    hold(1 + 2 * i);
    if (i + 1 < last || last == L) hold(2 + 2 * i);  // the next layer's input in the span, or the model's output
  }
  int64_t row = 0, count = 0;  // the chunk the tap is called for
  rollout_.tap = [&](const std::string& name, const void* data, DType dtype, int64_t tap_rows, int64_t dim) {
    if (tap_rows != count || dim != H) throw std::runtime_error("update: a boundary of another shape than the chunk's");
    DeviceScope tap_scope(lead.device);
    const size_t at = static_cast<size_t>(row * H);
    if (name.rfind("mix_", 0) == 0) {
      const int64_t i = std::stoll(name.substr(4));
      kernels::add_f32_bf16(layer_input(i) + at, static_cast<const uint16_t*>(data), tape(1 + 2 * i) + at, count * H);
    } else if (name.rfind("layer_", 0) == 0) {
      const int64_t b = 2 + 2 * std::stoll(name.substr(6));
      if (tape_[static_cast<size_t>(b)].data() != nullptr) {
        if (dtype != DType::F32) throw std::runtime_error("update: the stream is not fp32");
        copy_device_to_device(tape(b) + at, data, static_cast<size_t>(count * H) * 4);
      }
    }
  };
  struct Restore {
    Rollout& r;
    ~Restore() {
      r.tap = nullptr;
      r.span_stream = nullptr;
    }
  } restore{rollout_};
  rollout_.span_first = first;
  rollout_.span_last = last;
  rollout_.reset(session_);
  for (row = 0; row < T; row += chunk_) {
    count = std::min(chunk_, T - row);
    std::vector<int64_t> pos(static_cast<size_t>(3 * count));
    for (int axis = 0; axis < 3; ++axis) std::copy_n(input_pos_.begin() + axis * T + row, count, pos.begin() + axis * count);
    rollout_.span_stream = tape(in) + row * H;
    rollout_.append({SessionRows{session_, count, input_ids_.data() + row, pos.data()}});
  }
  cuda_synchronize();
  span_first_ = first;
  span_last_ = last;
}

// ---- pieces shared by the halves -------------------------------------------------------------------------------

// A share's view of a chunk: the stream rows and the adjoint rows on its device, h = the norm of the stream under
// `norm` (the half's input, the forward's bits) and gy = the adjoint rounded to bf16 (of the half's bf16 output).
Update::Chunk Update::open(Part& part, const std::string& norm, const float* x, const float* g, int64_t rows) {
  const Config& c = rollout_.config();
  const int64_t H = c.hidden;
  Part& lead = rollout_.lead_part();
  Chunk out;
  if (part.index != 0) {
    float* xs = floats(part, rows * H);
    float* gs = floats(part, rows * H);
    carry(lead, x, part, xs, static_cast<size_t>(rows * H) * 4);
    carry(lead, g, part, gs, static_cast<size_t>(rows * H) * 4);
    x = xs, g = gs;
  }
  DeviceScope scope(part.device);
  float* inv = floats(part, rows);
  out.x = x;
  out.h = halves(part, rows * H);
  out.gy = halves(part, rows * H);
  kernels::row_inv_rms_f32(x, inv, c.norm_eps, rows, H);
  kernels::rms_norm_from_inv_f32_to_bf16(x, inv, static_cast<const float*>(part.param(norm + ".f32").data.data()), out.h, rows, H);
  kernels::cast_f32_to_bf16(g, out.gy, rows * H);
  return out;
}

void Update::add_from(Part& part, float* dh, float*& total, int64_t rows) {
  const int64_t n = rows * rollout_.config().hidden;
  Part& lead = rollout_.lead_part();
  if (part.index == 0) {
    total = dh;
    return;
  }
  float* here = floats(lead, n);
  carry(part, dh, lead, here, static_cast<size_t>(n) * 4);
  DeviceScope scope(lead.device);
  kernels::add_f32(total, here, total, n);
}

// The norm out = bf16(x inv (1 + w)) over the fp32 stream: g_x = g_through + the norm's input adjoint for g_out, the
// adjoint of its output.
void Update::norm_backward(const std::string& weight, const float* x, const float* g_out, const float* g_through, float* g_x, int64_t rows) {
  const Config& c = rollout_.config();
  const int64_t H = c.hidden;
  Part& lead = rollout_.lead_part();
  DeviceScope scope(lead.device);
  float* inv = floats(lead, rows);
  float* dx = floats(lead, rows * H);
  kernels::row_inv_rms_f32(x, inv, c.norm_eps, rows, H);
  kernels::rms_norm_backward_f32(x, inv, static_cast<const float*>(lead.param(weight + ".f32").data.data()), g_out, dx, grad_buffer(lead, weight), rows, H, true);
  if (g_through != nullptr) {
    kernels::add_f32(g_through, dx, g_x, rows * H);
  } else {
    copy_device_to_device(g_x, dx, static_cast<size_t>(rows * H) * 4);
  }
}

// The rotary tables of the rows first .. first + rows, [rows, rot] fp32 each, on the share's device.
void Update::rotary(Part& part, int64_t first, int64_t rows, const float** cos, const float** sin) {
  const std::vector<Rollout::Pos> pos(pos_.begin() + first, pos_.begin() + first + rows);
  std::vector<float> c32, s32;
  rollout_.rotary_tables(pos, nullptr, nullptr, &c32, &s32);
  float* cd = floats(part, static_cast<int64_t>(c32.size()));
  float* sd = floats(part, static_cast<int64_t>(s32.size()));
  copy_host_to_device(cd, c32.data(), c32.size() * 4);
  copy_host_to_device(sd, s32.data(), s32.size() * 4);
  *cos = cd, *sin = sd;
}

// ---- the head and the final norm -------------------------------------------------------------------------------

void Update::head(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, L = c.layers;
  const size_t P = rollout_.parts_.size();
  if (static_cast<int64_t>(dense.size()) != T || rows.size() != tokens.size() || rows.size() != values.size()) throw std::runtime_error("update: the head's arguments do not fit the trajectory");
  Part& lead = rollout_.lead_part();
  const int64_t wide = std::max(chunk_, wide_chunk);  // the head's rows are independent of each other: calls of many
  // the listed places by call
  std::vector<std::vector<size_t>> places(static_cast<size_t>((T + wide - 1) / wide));
  for (size_t i = 0; i < rows.size(); ++i) places.at(static_cast<size_t>(rows[i] / wide)).push_back(i);
  int64_t widest = 0;
  for (auto& owned : rollout_.parts_) widest = std::max(widest, owned->vocab);
  for (auto& owned : rollout_.parts_) reserve(*owned, wide * (widest * 6 + H * 24) + (int64_t{8} << 20));
  const float* x_last = tape(2 * L);
  float* g = static_cast<float*>(adjoint_.data());
  for (int64_t first = 0; first < T; first += wide) {
    const int64_t R = std::min(wide, T - first);
    std::vector<size_t> marks;
    for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
    // the final states again (the forward's bits), the shares' logits, every row's log sum exp over the shares
    uint16_t* final = nullptr;
    {
      DeviceScope scope(lead.device);
      float* inv = floats(lead, R);
      final = halves(lead, R * H);
      kernels::row_inv_rms_f32(x_last + first * H, inv, c.norm_eps, R, H);
      kernels::rms_norm_from_inv_f32_to_bf16(x_last + first * H, inv, static_cast<const float*>(lead.param("norm.weight.f32").data.data()), final, R, H);
    }
    std::vector<const uint16_t*> finals(P);
    std::vector<float*> logits(P);
    std::vector<std::vector<float>> stats(P, std::vector<float>(static_cast<size_t>(2 * R)));
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      finals[p] = final;
      if (part.index != 0) {
        uint16_t* here = halves(part, R * H);
        carry(lead, final, part, here, static_cast<size_t>(R * H) * 2);
        finals[p] = here;
      }
      DeviceScope scope(part.device);
      logits[p] = floats(part, R * part.vocab);
      rollout_.product(part, finals[p], part.w("lm_head.weight"), logits[p], R, H, part.vocab, true);
      float* o = floats(part, 2 * R);
      kernels::max_sum_exp_rows_f32(logits[p], o, o + R, R, part.vocab);
      cuda_synchronize();
      copy_device_to_host(stats[p].data(), o, static_cast<size_t>(2 * R) * 4);
    }
    std::vector<float> lse(static_cast<size_t>(R));
    for (int64_t r = 0; r < R; ++r) {
      double top = -INFINITY, sum = 0.0;
      for (const auto& s : stats) top = std::max(top, static_cast<double>(s[static_cast<size_t>(r)]));
      for (const auto& s : stats) sum += static_cast<double>(s[static_cast<size_t>(R + r)]) * std::exp(static_cast<double>(s[static_cast<size_t>(r)]) - top);
      lse[static_cast<size_t>(r)] = static_cast<float>(top + std::log(sum));
    }
    // the gradient at the logits, rounded to bf16 as the adjoint of a bf16 product is; lm_head's gradient and the
    // final states' adjoint
    float* g_final = nullptr;
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      DeviceScope scope(part.device);
      float* lse_d = floats(part, R);
      float* coef = floats(part, R);
      copy_host_to_device(lse_d, lse.data(), static_cast<size_t>(R) * 4);
      copy_host_to_device(coef, dense.data() + first, static_cast<size_t>(R) * 4);
      uint16_t* dz = halves(part, R * part.vocab);
      kernels::scaled_softmax_rows_f32_to_bf16(logits[p], lse_d, coef, dz, R, part.vocab);
      std::vector<int64_t> at;
      std::vector<uint16_t> put;
      for (const size_t i : places[static_cast<size_t>(first / wide)]) {
        const int64_t t = tokens[i] - part.vocab_first;
        if (t < 0 || t >= part.vocab) continue;
        at.push_back((static_cast<int64_t>(rows[i]) - first) * part.vocab + t);
        put.push_back(to_bf16(values[i]));
      }
      if (!at.empty()) {
        int64_t* at_d = static_cast<int64_t*>(arena(part).alloc(at.size() * 8));
        uint16_t* put_d = halves(part, static_cast<int64_t>(put.size()));
        copy_host_to_device(at_d, at.data(), at.size() * 8);
        copy_host_to_device(put_d, put.data(), put.size() * 2);
        kernels::put_values_bf16(dz, at_d, put_d, static_cast<int64_t>(put.size()));
      }
      weight_grad(blas(part), dz, part.vocab, finals[p], H, R, grad_buffer(part, "lm_head.weight"));
      float* dh = floats(part, R * H);
      input_grad(blas(part), dz, part.w("lm_head.weight"), dh, R, H, part.vocab, false);
      add_from(part, dh, g_final, R);
    }
    norm_backward("norm.weight", x_last + first * H, g_final, nullptr, g + first * H, R);
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      cuda_synchronize();
      arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
    }
  }
}

// ---- the MLP half ----------------------------------------------------------------------------------------------

void Update::mlp(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden;
  const std::string norm = layer_name(layer, "post_attention_layernorm.weight");
  const float* x_mid = tape(1 + 2 * layer);
  const float* g_out = static_cast<const float*>(adjoint_.data());
  float* g_mid = static_cast<float*>(spare_.data());
  const int64_t wide = std::max(chunk_, wide_chunk);  // the MLP's rows are independent of each other: calls of many
  for (auto& owned : rollout_.parts_) reserve(*owned, wide * (H * 40 + owned->intermediate * 10) + (int64_t{8} << 20));
  for (int64_t first = 0; first < T; first += wide) {
    const int64_t R = std::min(wide, T - first);
    std::vector<size_t> marks;
    for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
    float* g_h = nullptr;  // the adjoint of the half's input (the norm's output), fp32 sums of the shares'
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const int64_t I = part.intermediate;
      const Chunk k = open(part, norm, x_mid + first * H, g_out + first * H, R);
      DeviceScope scope(part.device);
      // the half again: gate, up, act = bf16(bf16(silu(gate)) up)
      const uint16_t* wg = part.w(layer_name(layer, "mlp.gate_proj.weight"));
      const uint16_t* wu = part.w(layer_name(layer, "mlp.up_proj.weight"));
      const uint16_t* wd = part.w(layer_name(layer, "mlp.down_proj.weight"));
      uint16_t* gate = halves(part, R * I);
      uint16_t* up = halves(part, R * I);
      uint16_t* act = halves(part, R * I);
      rollout_.product(part, k.h, wg, gate, R, H, I, false);
      rollout_.product(part, k.h, wu, up, R, H, I, false);
      kernels::silu_mul_bf16(gate, up, act, R * I);
      // down [H, I]: its gradient, and the adjoint of act
      weight_grad(blas(part), k.gy, H, act, I, R, grad_buffer(part, layer_name(layer, "mlp.down_proj.weight")));
      uint16_t* d_act = act;  // act is read no more after the gradient above is queued
      blas(part).linear_input_grad(DType::BF16, k.gy, wd, d_act, R, I, H);
      // act = s up with s = bf16(silu(gate)): d_up = d_act s, d_gate = silu'(gate) (d_act up)
      uint16_t* s = halves(part, R * I);
      kernels::silu_bf16(gate, s, R * I);
      uint16_t* d_up = s;
      kernels::mul_bf16(d_act, s, d_up, R * I);
      uint16_t* d_gate = up;
      kernels::mul_bf16(d_act, up, d_gate, R * I);
      kernels::silu_backward_bf16(gate, d_gate, d_gate, R * I);
      weight_grad(blas(part), d_gate, I, k.h, H, R, grad_buffer(part, layer_name(layer, "mlp.gate_proj.weight")));
      weight_grad(blas(part), d_up, I, k.h, H, R, grad_buffer(part, layer_name(layer, "mlp.up_proj.weight")));
      float* dh = floats(part, R * H);
      input_grad(blas(part), d_gate, wg, dh, R, H, I, false);
      input_grad(blas(part), d_up, wu, dh, R, H, I, true);
      add_from(part, dh, g_h, R);
    }
    norm_backward(norm, x_mid + first * H, g_h, g_out + first * H, g_mid + first * H, R);
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      cuda_synchronize();
      arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
    }
  }
  flip();
}

void Update::mixer(int64_t layer) {
  if (rollout_.config().full_attention[static_cast<size_t>(layer)]) {
    attention(layer);
  } else {
    delta(layer);
  }
  flip();
}

// ---- the attention half ----------------------------------------------------------------------------------------

void Update::attention(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, hd = c.head_dim, rot = c.rotary_dim();
  const size_t P = rollout_.parts_.size();
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float* x_in = layer_input(layer);
  const float* g_mid = static_cast<const float*>(adjoint_.data());
  float* g_in = static_cast<float*>(spare_.data());
  // per share: the layer's keys and values head-major for the whole trajectory, and their adjoints
  std::vector<DeviceBuffer> keys(P), values(P), d_keys(P), d_values(P);
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const size_t p = static_cast<size_t>(part.index);
    const int64_t Hq = part.heads, n = part.kv_heads * T * hd, pitch = 2 * Hq * hd + 2 * part.kv_heads * hd;
    DeviceScope scope(part.device);
    keys[p] = DeviceBuffer(static_cast<size_t>(n) * 2);
    values[p] = DeviceBuffer(static_cast<size_t>(n) * 2);
    d_keys[p] = DeviceBuffer(static_cast<size_t>(n) * 4);
    d_values[p] = DeviceBuffer(static_cast<size_t>(n) * 4);
    zero_device(d_keys[p].data(), d_keys[p].nbytes());
    zero_device(d_values[p].data(), d_values[p].nbytes());
    reserve(part, chunk_ * (H * 40 + pitch * 8 + Hq * hd * 64 + Hq * T * 12) + (int64_t{8} << 20));
  }
  // a chunk's rows of a share: the stacked projections and, normalized and rotated, its queries, keys and values
  struct Rows {
    uint16_t* stacked = nullptr;
    uint16_t* q = nullptr;
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    const float* cos = nullptr;
    const float* sin = nullptr;
  };
  auto rows_of = [&](Part& part, const uint16_t* h, int64_t first, int64_t R) {
    const int64_t Hq = part.heads, Hk = part.kv_heads, q_row = Hq * hd, kv_row = Hk * hd, pitch = 2 * q_row + 2 * kv_row;
    Rows out;
    out.stacked = halves(part, R * pitch);
    rollout_.product(part, h, part.w(layer_name(layer, "self_attn.in_proj")), out.stacked, R, H, pitch, false);
    out.q = halves(part, R * q_row);
    out.k = halves(part, R * kv_row);
    out.v = halves(part, R * kv_row);
    std::vector<int32_t> identity(static_cast<size_t>(R));
    for (int64_t r = 0; r < R; ++r) identity[static_cast<size_t>(r)] = static_cast<int32_t>(r);
    int32_t* identity_d = static_cast<int32_t*>(arena(part).alloc(static_cast<size_t>(R) * 4));
    copy_host_to_device(identity_d, identity.data(), static_cast<size_t>(R) * 4);
    rotary(part, first, R, &out.cos, &out.sin);
    kernels::AttentionRows rows;
    rows.stacked = out.stacked;
    rows.pitch = pitch;
    rows.q_offset = 0;
    rows.k_offset = 2 * q_row;
    rows.v_offset = 2 * q_row + kv_row;
    rows.rows = R;
    rows.heads = Hq;
    rows.kv_heads = Hk;
    rows.head_dim = hd;
    rows.rot = rot;
    rows.q_weight = part.w(layer_name(layer, "self_attn.q_norm.weight"));
    rows.k_weight = part.w(layer_name(layer, "self_attn.k_norm.weight"));
    rows.cos = out.cos;
    rows.sin = out.sin;
    rows.eps = c.norm_eps;
    rows.q_out = out.q;
    rows.keys = out.k;
    rows.values = out.v;
    rows.cache_at = identity_d;
    kernels::attention_rows_bf16(rows);
    return out;
  };
  // the keys and values of every row, head-major
  for (int64_t first = 0; first < T; first += chunk_) {
    const int64_t R = std::min(chunk_, T - first);
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index), mark = arena(part).mark();
      const Chunk k = open(part, norm, x_in + first * H, g_mid + first * H, R);
      DeviceScope scope(part.device);
      const Rows rows = rows_of(part, k.h, first, R);
      kernels::rows_to_heads_bf16(rows.k, static_cast<uint16_t*>(keys[p].data()), T, first, R, part.kv_heads, hd);
      kernels::rows_to_heads_bf16(rows.v, static_cast<uint16_t*>(values[p].data()), T, first, R, part.kv_heads, hd);
      cuda_synchronize();
      arena(part).release(mark);
    }
  }
  // the chunks from the last: a chunk's queries see every key up to its own rows
  const int64_t chunks = (T + chunk_ - 1) / chunk_;
  for (int64_t index = chunks - 1; index >= 0; --index) {
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first), seen = first + R;
    std::vector<size_t> marks;
    for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
    float* g_h = nullptr;
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      const size_t p = static_cast<size_t>(part.index);
      const int64_t Hq = part.heads, Hk = part.kv_heads, group = Hq / Hk, q_row = Hq * hd, kv_row = Hk * hd, pitch = 2 * q_row + 2 * kv_row;
      const int64_t gR = group * R;  // a key head's queries: its query heads' rows, one head after the other
      const Chunk k = open(part, norm, x_in + first * H, g_mid + first * H, R);
      DeviceScope scope(part.device);
      Blas& blas = this->blas(part);
      const Rows rows = rows_of(part, k.h, first, R);
      const uint16_t* K = static_cast<const uint16_t*>(keys[p].data());
      const uint16_t* V = static_cast<const uint16_t*>(values[p].data());
      float* dK = static_cast<float*>(d_keys[p].data());
      float* dV = static_cast<float*>(d_values[p].data());
      // P = softmax(scale q K^T) over the keys a row sees; the attention's output P V
      uint16_t* qh = halves(part, R * q_row);
      kernels::rows_to_heads_bf16(rows.q, qh, R, 0, R, Hq, hd);
      float* probs = floats(part, Hq * R * seen);
      products(blas, false, qh, gR, hd, gR * hd, true, K, seen, hd, T * hd, probs, seen, gR * seen, Hk);
      kernels::softmax_rows_causal_f32(probs, scale, Hq * R, R, seen, first);
      uint16_t* probs_b = halves(part, Hq * R * seen);
      kernels::cast_f32_to_bf16(probs, probs_b, Hq * R * seen);
      float* att_h = floats(part, R * q_row);
      products(blas, false, probs_b, gR, seen, gR * seen, false, V, seen, hd, T * hd, att_h, hd, gR * hd, Hk);
      float* att_r = floats(part, R * q_row);
      kernels::heads_to_rows_range_f32(att_h, att_r, R, 0, R, Hq, hd);
      uint16_t* att = halves(part, R * q_row);
      kernels::cast_f32_to_bf16(att_r, att, R * q_row);
      // the gate and the output projection [H, q_row]
      const uint16_t* gate = rows.stacked + q_row;
      uint16_t* gated = halves(part, R * q_row);
      kernels::mul_sigmoid_rows_bf16(att, gate, pitch, gated, R, q_row);
      const uint16_t* wo = part.w(layer_name(layer, "self_attn.o_proj.weight"));
      weight_grad(blas, k.gy, H, gated, q_row, R, grad_buffer(part, layer_name(layer, "self_attn.o_proj.weight")));
      uint16_t* d_gated = gated;
      blas.linear_input_grad(DType::BF16, k.gy, wo, d_gated, R, q_row, H);
      float* d_att = floats(part, R * q_row);
      float* d_gate = floats(part, R * q_row);
      kernels::mul_sigmoid_backward_bf16(att, gate, pitch, d_gated, d_att, d_gate, R, q_row);
      // the attention's backward: the adjoint of P, of the logits, then of the queries, the keys and the values
      uint16_t* d_att_b = halves(part, R * q_row);
      kernels::cast_f32_to_bf16(d_att, d_att_b, R * q_row);
      uint16_t* d_att_h = halves(part, R * q_row);
      kernels::rows_to_heads_bf16(d_att_b, d_att_h, R, 0, R, Hq, hd);
      float* d_logits = floats(part, Hq * R * seen);
      products(blas, false, d_att_h, gR, hd, gR * hd, true, V, seen, hd, T * hd, d_logits, seen, gR * seen, Hk);
      kernels::softmax_backward_rows_f32(probs, d_logits, Hq * R, seen);
      uint16_t* d_logits_b = halves(part, Hq * R * seen);
      kernels::cast_f32_to_bf16(d_logits, d_logits_b, Hq * R * seen);
      float* dq_h = floats(part, R * q_row);
      products(blas, false, d_logits_b, gR, seen, gR * seen, false, K, seen, hd, T * hd, dq_h, hd, gR * hd, Hk, scale);
      products(blas, true, d_logits_b, gR, seen, gR * seen, false, qh, gR, hd, gR * hd, dK, hd, T * hd, Hk, scale, 1.0f);
      products(blas, true, probs_b, gR, seen, gR * seen, false, d_att_h, gR, hd, gR * hd, dV, hd, T * hd, Hk, 1.0f, 1.0f);
      // the chunk's own keys and values have now every query's part: back to rows, the rotation's transpose, the
      // norms of the raw queries and keys
      float* dq = floats(part, R * q_row);
      float* dk = floats(part, R * kv_row);
      float* dv = floats(part, R * kv_row);
      kernels::heads_to_rows_range_f32(dq_h, dq, R, 0, R, Hq, hd);
      kernels::heads_to_rows_range_f32(dK, dk, T, first, R, Hk, hd);
      kernels::heads_to_rows_range_f32(dV, dv, T, first, R, Hk, hd);
      kernels::partial_rotary_backward_f32(dq, rows.cos, rows.sin, R, Hq, hd, rot);
      kernels::partial_rotary_backward_f32(dk, rows.cos, rows.sin, R, Hk, hd, rot);
      auto head_norm_backward = [&](const std::string& weight, int64_t offset, int64_t heads, float* grad_out) {
        float* raw = floats(part, R * heads * hd);
        float* inv_h = floats(part, R * heads);
        float* w32 = floats(part, hd);
        float* out = floats(part, R * heads * hd);
        kernels::cast_rows_bf16_to_f32(rows.stacked + offset, pitch, raw, heads * hd, R, heads * hd);
        kernels::row_inv_rms_f32(raw, inv_h, c.norm_eps, R * heads, hd);
        kernels::cast_bf16_to_f32(part.w(weight), w32, hd);
        kernels::rms_norm_backward_f32(raw, inv_h, w32, grad_out, out, grad_buffer(part, weight), R * heads, hd, true);
        return out;
      };
      const float* dq_raw = head_norm_backward(layer_name(layer, "self_attn.q_norm.weight"), 0, Hq, dq);
      const float* dk_raw = head_norm_backward(layer_name(layer, "self_attn.k_norm.weight"), 2 * q_row, Hk, dk);
      // the stacked projections' adjoint [query | gate | key | value], rounded to bf16 as their output is
      uint16_t* d_stacked = halves(part, R * pitch);
      kernels::cast_f32_to_bf16_rows(dq_raw, q_row, d_stacked, pitch, R, q_row);
      kernels::cast_f32_to_bf16_rows(d_gate, q_row, d_stacked + q_row, pitch, R, q_row);
      kernels::cast_f32_to_bf16_rows(dk_raw, kv_row, d_stacked + 2 * q_row, pitch, R, kv_row);
      kernels::cast_f32_to_bf16_rows(dv, kv_row, d_stacked + 2 * q_row + kv_row, pitch, R, kv_row);
      weight_grad(blas, d_stacked, pitch, k.h, H, R, grad_buffer(part, layer_name(layer, "self_attn.in_proj")));
      float* dh = floats(part, R * H);
      input_grad(blas, d_stacked, part.w(layer_name(layer, "self_attn.in_proj")), dh, R, H, pitch, false);
      add_from(part, dh, g_h, R);
    }
    norm_backward(norm, x_in + first * H, g_h, g_mid + first * H, g_in + first * H, R);
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      cuda_synchronize();
      arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
    }
  }
  for (auto& owned : rollout_.parts_) {
    const size_t p = static_cast<size_t>(owned->index);
    DeviceScope scope(owned->device);
    keys[p].reset(), values[p].reset(), d_keys[p].reset(), d_values[p].reset();
  }
}

// ---- the Gated DeltaNet half -----------------------------------------------------------------------------------

void Update::delta(int64_t layer) {
  const Config& c = rollout_.config();
  const int64_t T = rows_, H = c.hidden, W = c.conv_width;
  const size_t P = rollout_.parts_.size();
  const std::string norm = layer_name(layer, "input_layernorm.weight");
  const float* x_in = layer_input(layer);
  const float* g_mid = static_cast<const float*>(adjoint_.data());
  float* g_in = static_cast<float*>(spare_.data());
  const int64_t chunks = (T + chunk_ - 1) / chunk_;
  // per share: the session's state and carried inputs before every chunk, the running ones, and what a chunk's
  // backward leaves the chunk before it (the state's adjoint, the convolution's)
  struct Kept {
    DeviceBuffer states, carried, state, carry, adjoint, tail, tail_next;
  };
  std::vector<Kept> kept(P);
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    Kept& k = kept[static_cast<size_t>(part.index)];
    const int64_t VH = part.value_heads, C = part.conv_channels(), state = VH * 128 * 128, carry = C * (W - 1), pitch = C + part.value_dim() + 2 * VH;
    DeviceScope scope(part.device);
    k.states = DeviceBuffer(static_cast<size_t>(chunks * state) * 4);
    k.carried = DeviceBuffer(static_cast<size_t>(chunks * carry) * 2);
    k.state = DeviceBuffer(static_cast<size_t>(state) * 4);
    k.carry = DeviceBuffer(static_cast<size_t>(carry) * 2);
    k.adjoint = DeviceBuffer(static_cast<size_t>(state) * 4);
    k.tail = DeviceBuffer(static_cast<size_t>((W - 1) * C) * 4);
    k.tail_next = DeviceBuffer(static_cast<size_t>((W - 1) * C) * 4);
    for (DeviceBuffer* b : {&k.state, &k.carry, &k.adjoint, &k.tail}) zero_device(b->data(), b->nbytes());
    reserve(part, chunk_ * (H * 40 + pitch * 8 + C * 24 + part.value_dim() * 24 + VH * (128 * 128 * 4 + 128 * 8 + 64)) + state * 4 + carry * 2 +
                      kernels::gated_delta_backward_scratch_floats(chunk_, part.key_heads, VH) * 4 + (int64_t{8} << 20));
  }
  // a chunk's rows of a share from the session's state and carried inputs before it: the stacked projections, the
  // convolution's output and the rule's (the forward's kernels; `state` and `carry` are advanced)
  struct Rows {
    uint16_t* stacked = nullptr;
    uint16_t* mixed = nullptr;
    uint16_t* core = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const uint16_t* norm_w = nullptr;
  };
  auto rows_of = [&](Part& part, const uint16_t* h, int64_t R, float* state, uint16_t* carry) {
    const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
    Rows out;
    out.stacked = halves(part, R * pitch);
    rollout_.product(part, h, part.w(layer_name(layer, "linear_attn.in_proj")), out.stacked, R, H, pitch, false);
    std::vector<int32_t> small(static_cast<size_t>(R) + 4, 0);  // row_session [R] zeros | slot 0 | row_begin 0, R | commit R
    small[static_cast<size_t>(R) + 2] = static_cast<int32_t>(R);
    small[static_cast<size_t>(R) + 3] = static_cast<int32_t>(R);
    int32_t* small_d = static_cast<int32_t*>(arena(part).alloc(small.size() * 4));
    copy_host_to_device(small_d, small.data(), small.size() * 4);
    out.mixed = halves(part, R * C);
    kernels::CausalConv conv;
    conv.x = out.stacked;
    conv.x_pitch = pitch;
    conv.weight = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
    conv.carried = carry;
    conv.slot = small_d + R;
    conv.row_session = small_d;
    conv.row_begin = small_d + R + 1;
    conv.commit = small_d + R + 3;
    conv.out = out.mixed;
    conv.sessions = 1;
    conv.rows = R;
    conv.channels = C;
    conv.width = W;
    kernels::causal_conv_silu_bf16(conv);
    out.a_log = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.A_log")).data.data());
    out.dt_bias = static_cast<const float*>(part.param(layer_name(layer, "linear_attn.dt_bias")).data.data());
    out.norm_w = part.w(layer_name(layer, "linear_attn.norm.weight"));
    out.core = halves(part, R * vd);
    kernels::GatedDeltaScan scan;
    scan.qkv = out.mixed;
    scan.z = out.stacked + C;
    scan.b = scan.z + vd;
    scan.a = scan.b + VH;
    scan.z_pitch = pitch;
    scan.gate_pitch = pitch;
    scan.a_log = out.a_log;
    scan.dt_bias = out.dt_bias;
    scan.norm_weight = out.norm_w;
    scan.state = state;
    scan.slot = small_d + R;
    scan.row_begin = small_d + R + 1;
    scan.commit = small_d + R + 3;
    scan.out = out.core;
    scan.sessions = 1;
    scan.key_heads = KH;
    scan.value_heads = VH;
    scan.norm_eps = c.norm_eps;
    kernels::gated_delta_scan_bf16(scan);
    return out;
  };
  // the mixer over the chunks, the state and the carried inputs before each kept
  for (int64_t index = 0; index < chunks; ++index) {
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first);
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Kept& k = kept[static_cast<size_t>(part.index)];
      const size_t mark = arena(part).mark();
      const Chunk ch = open(part, norm, x_in + first * H, g_mid + first * H, R);
      DeviceScope scope(part.device);
      copy_device_to_device(static_cast<char*>(k.states.data()) + static_cast<size_t>(index) * k.state.nbytes(), k.state.data(), k.state.nbytes());
      copy_device_to_device(static_cast<char*>(k.carried.data()) + static_cast<size_t>(index) * k.carry.nbytes(), k.carry.data(), k.carry.nbytes());
      rows_of(part, ch.h, R, static_cast<float*>(k.state.data()), static_cast<uint16_t*>(k.carry.data()));
      cuda_synchronize();
      arena(part).release(mark);
    }
  }
  // the chunks from the last
  for (int64_t index = chunks - 1; index >= 0; --index) {
    const int64_t first = index * chunk_, R = std::min(chunk_, T - first);
    std::vector<size_t> marks;
    for (auto& owned : rollout_.parts_) marks.push_back(arena(*owned).mark());
    float* g_h = nullptr;
    for (auto& owned : rollout_.parts_) {
      Part& part = *owned;
      Kept& k = kept[static_cast<size_t>(part.index)];
      const int64_t KH = part.key_heads, VH = part.value_heads, vd = part.value_dim(), C = part.conv_channels(), pitch = C + vd + 2 * VH;
      const Chunk ch = open(part, norm, x_in + first * H, g_mid + first * H, R);
      DeviceScope scope(part.device);
      Blas& blas = this->blas(part);
      const float* initial = static_cast<const float*>(k.states.data()) + index * VH * 128 * 128;
      const uint16_t* before = static_cast<const uint16_t*>(k.carried.data()) + index * C * (W - 1);
      float* state = floats(part, VH * 128 * 128);
      uint16_t* carry = halves(part, C * (W - 1));
      copy_device_to_device(state, initial, k.state.nbytes());
      copy_device_to_device(carry, before, k.carry.nbytes());
      const Rows rows = rows_of(part, ch.h, R, state, carry);
      const uint16_t* z = rows.stacked + C;
      const uint16_t* b = z + vd;
      const uint16_t* a = b + VH;
      // the output projection [H, vd]
      const uint16_t* w_out = part.w(layer_name(layer, "linear_attn.out_proj.weight"));
      weight_grad(blas, ch.gy, H, rows.core, vd, R, grad_buffer(part, layer_name(layer, "linear_attn.out_proj.weight")));
      uint16_t* d_core = rows.core;
      blas.linear_input_grad(DType::BF16, ch.gy, w_out, d_core, R, vd, H);
      // the rule back through the chunk's rows (FRT_TRAIN_LM_DELTA_BACKWARD=plain: the plain kernels, the reference)
      kernels::GatedDeltaBackward back;
      back.plain = plain_delta_;
      if (back.plain) {
        float* history = floats(part, kernels::gated_delta_history_floats(R, VH));
        kernels::gated_delta_history_bf16(rows.mixed, a, b, pitch, rows.a_log, rows.dt_bias, initial, history, R, KH, VH);
        back.history = history;
        back.d_q = floats(part, R * VH * 128);
        back.d_k = floats(part, R * VH * 128);
        back.d_v = floats(part, R * vd);
      } else {
        back.scratch = floats(part, kernels::gated_delta_backward_scratch_floats(R, KH, VH));
      }
      back.qkv = rows.mixed;
      back.a = a;
      back.b = b;
      back.z = z;
      back.z_pitch = pitch;
      back.gate_pitch = pitch;
      back.a_log = rows.a_log;
      back.dt_bias = rows.dt_bias;
      back.norm_weight = rows.norm_w;
      back.initial = initial;
      back.adjoint = static_cast<float*>(k.adjoint.data());
      back.d_out = d_core;
      back.d_mixed = floats(part, R * C);
      back.d_z = floats(part, R * vd);
      back.d_b = floats(part, R * VH);
      back.d_a = floats(part, R * VH);
      back.d_norm = floats(part, VH * 128);
      back.d_a_log = floats(part, VH);
      back.d_dt_bias = floats(part, VH);
      back.rows = R;
      back.key_heads = KH;
      back.value_heads = VH;
      back.norm_eps = c.norm_eps;
      kernels::gated_delta_backward_bf16(back);
      float* g_norm = grad_buffer(part, layer_name(layer, "linear_attn.norm.weight"));
      for (int64_t i = 0; i < VH; ++i) kernels::add_f32(g_norm, back.d_norm + i * 128, g_norm, 128);
      float* g_a_log = grad_buffer(part, layer_name(layer, "linear_attn.A_log"));
      float* g_dt_bias = grad_buffer(part, layer_name(layer, "linear_attn.dt_bias"));
      kernels::add_f32(g_a_log, back.d_a_log, g_a_log, VH);
      kernels::add_f32(g_dt_bias, back.d_dt_bias, g_dt_bias, VH);
      // the convolution, with the adjoints the chunk after this one left for the rows it reads
      float* d_conv_in = floats(part, R * C);
      kernels::CausalConvBackward conv;
      conv.x = rows.stacked;
      conv.x_pitch = pitch;
      conv.weight = part.w(layer_name(layer, "linear_attn.conv1d.weight"));
      conv.before = before;
      conv.d_out = back.d_mixed;
      conv.d_after = static_cast<const float*>(k.tail.data());
      conv.d_x = d_conv_in;
      conv.d_weight = grad_buffer(part, layer_name(layer, "linear_attn.conv1d.weight"));
      conv.d_head = static_cast<float*>(k.tail_next.data());
      conv.rows = R;
      conv.channels = C;
      conv.width = W;
      kernels::causal_conv_silu_backward_bf16(conv);
      std::swap(k.tail, k.tail_next);
      // the stacked projections' adjoint [qkv | z | b | a], rounded to bf16 as their output is
      uint16_t* d_stacked = halves(part, R * pitch);
      kernels::cast_f32_to_bf16_rows(d_conv_in, C, d_stacked, pitch, R, C);
      kernels::cast_f32_to_bf16_rows(back.d_z, vd, d_stacked + C, pitch, R, vd);
      kernels::cast_f32_to_bf16_rows(back.d_b, VH, d_stacked + C + vd, pitch, R, VH);
      kernels::cast_f32_to_bf16_rows(back.d_a, VH, d_stacked + C + vd + VH, pitch, R, VH);
      weight_grad(blas, d_stacked, pitch, ch.h, H, R, grad_buffer(part, layer_name(layer, "linear_attn.in_proj")));
      float* dh = floats(part, R * H);
      input_grad(blas, d_stacked, part.w(layer_name(layer, "linear_attn.in_proj")), dh, R, H, pitch, false);
      add_from(part, dh, g_h, R);
    }
    norm_backward(norm, x_in + first * H, g_h, g_mid + first * H, g_in + first * H, R);
    for (auto& owned : rollout_.parts_) {
      DeviceScope scope(owned->device);
      cuda_synchronize();
      arena(*owned).release(marks[static_cast<size_t>(owned->index)]);
    }
  }
  for (auto& owned : rollout_.parts_) {
    DeviceScope scope(owned->device);
    kept[static_cast<size_t>(owned->index)] = Kept{};
  }
}

// ---- the token embeddings and the whole --------------------------------------------------------------------------

void Update::embeddings() {
  const Config& c = rollout_.config();
  const int64_t T = rows_;
  // the rows by token, a token's rows in row order
  std::vector<int64_t> order;
  for (int64_t r = 0; r < T; ++r)
    if (ids_[static_cast<size_t>(r)] >= 0) order.push_back(r);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return ids_[static_cast<size_t>(a)] < ids_[static_cast<size_t>(b)]; });
  std::vector<int64_t> unique, offsets;
  for (size_t i = 0; i < order.size(); ++i) {
    const int64_t token = ids_[static_cast<size_t>(order[i])];
    if (unique.empty() || unique.back() != token) {
      unique.push_back(token);
      offsets.push_back(static_cast<int64_t>(i));
    }
  }
  if (unique.empty()) return;
  offsets.push_back(static_cast<int64_t>(order.size()));
  const int64_t count = static_cast<int64_t>(unique.size());
  Part& lead = rollout_.lead_part();
  reserve(lead, static_cast<int64_t>(order.size() + unique.size() + offsets.size() + 1) * 8 + (int64_t{1} << 20));
  DeviceScope scope(lead.device);
  const size_t mark = arena(lead).mark();
  auto put = [&](const std::vector<int64_t>& v) {
    int64_t* d = static_cast<int64_t*>(arena(lead).alloc(v.size() * 8));
    copy_host_to_device(d, v.data(), v.size() * 8);
    return d;
  };
  const int64_t* unique_d = put(unique);
  const int64_t* offsets_d = put(offsets);
  const int64_t* order_d = put(order);
  const int64_t* count_d = put({count});
  kernels::embedding_backward_accumulate_f32(static_cast<const float*>(adjoint_.data()), unique_d, offsets_d, order_d, grad_buffer(lead, "embed_tokens.weight"), count_d, count,
                                             c.hidden);
  cuda_synchronize();
  arena(lead).release(mark);
}

// The gradients whose names start with `prefix`: their squares counted (one sum a gradient, in the gradients' name
// order, each on the device in fp64 and added on the host in that order), and without keep handed over and their
// memory put back in the pool.
void Update::settle(const std::string& prefix) {
  for (auto& owned : rollout_.parts_) {
    Part& part = *owned;
    const size_t p = static_cast<size_t>(part.index);
    auto& grads = grads_[p];
    std::vector<std::string> names;
    for (const auto& [name, buffer] : grads)
      if (name.rfind(prefix, 0) == 0) names.push_back(name);
    if (names.empty()) continue;
    std::sort(names.begin(), names.end());
    DeviceScope scope(part.device);
    if (sums_[p].nbytes() < names.size() * 8) sums_[p] = DeviceBuffer(std::max<size_t>(names.size(), 64) * 8);
    double* sums = static_cast<double*>(sums_[p].data());
    const size_t mark = arena(part).mark();
    std::vector<int64_t> ranges(2 * names.size());
    for (size_t g = 0; g < names.size(); ++g) ranges[2 * g + 1] = static_cast<int64_t>(grads.at(names[g]).nbytes() / 4);
    int64_t* ranges_d = static_cast<int64_t*>(arena(part).alloc(ranges.size() * 8));
    copy_host_to_device(ranges_d, ranges.data(), ranges.size() * 8);
    for (size_t g = 0; g < names.size(); ++g)
      kernels::range_sum_squares_f32(static_cast<const float*>(grads.at(names[g]).data()), ranges_d + 2 * g, ranges_d + 2 * g + 1, sums + g, 1);
    std::vector<double> host(names.size());
    copy_device_to_host(host.data(), sums, host.size() * 8);  // waits for the sums
    arena(part).release(mark);
    for (const double v : host) squares_ += v;
    if (keep) continue;
    for (const std::string& name : names) {
      auto it = grads.find(name);
      if (taken) taken(part.index, name, static_cast<const float*>(it->second.data()), static_cast<int64_t>(it->second.nbytes() / 4));
      pool_[p].emplace(it->second.nbytes(), std::move(it->second));
      grads.erase(it);
    }
  }
}

void Update::backward(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values) {
  // FRT_TRAIN_LM_UPDATE_REPORT=1: where the backward's time goes, by kind of piece (every piece ends synchronized)
  const bool report = std::getenv("FRT_TRAIN_LM_UPDATE_REPORT") != nullptr;
  std::map<std::string, double> seconds;
  auto timed = [&](const char* kind, const std::function<void()>& piece) {
    const auto t0 = std::chrono::steady_clock::now();
    piece();
    seconds[kind] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  const Config& c = rollout_.config();
  const int64_t L = c.layers, k = stride_ == 0 ? L : stride_, spans = (L + k - 1) / k;
  for (int64_t s = spans - 1; s >= 0; --s) {
    const int64_t first = s * k, last = std::min(L, first + k);
    timed("span", [&] { span(first, last); });
    if (last == L) {
      timed("head", [&] { head(dense, rows, tokens, values); });
      timed("settle", [&] {
        settle("lm_head.weight");
        settle("norm.weight");
      });
    }
    for (int64_t layer = last - 1; layer >= first; --layer) {
      timed("mlp", [&] { mlp(layer); });
      timed(c.full_attention[static_cast<size_t>(layer)] ? "attention" : "delta", [&] { mixer(layer); });
      timed("settle", [&] { settle(layer_name(layer, "")); });
    }
  }
  timed("embeddings", [&] {
    embeddings();
    settle("embed_tokens.weight");
  });
  if (stride_ != 0) {  // the span's boundaries are of no more use
    DeviceScope scope(rollout_.lead_part().device);
    for (DeviceBuffer& b : tape_) b.reset();
    span_first_ = span_last_ = -1;
  }
  if (report) {
    double total = 0.0;
    for (const auto& [kind, sec] : seconds) total += sec;
    std::fprintf(stderr, "update backward: %lld rows, stride %lld, %.2f s:", static_cast<long long>(rows_), static_cast<long long>(stride_), total);
    for (const auto& [kind, sec] : seconds) std::fprintf(stderr, " %s %.2f", kind.c_str(), sec);
    std::fprintf(stderr, "\n");
  }
}

}  // namespace flashrt_train::qwen3_5
