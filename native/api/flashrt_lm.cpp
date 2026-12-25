#include "api/flashrt_lm.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "models/qwen3_5/decode.h"
#include "models/qwen3_5/optimizer.h"
#include "models/qwen3_5/update.h"
#include "models/qwen3_5/vision.h"

using namespace flashrt_train;

struct frt_lm {
  // shared with the updates and optimizers made from the decoder: the last of them to go takes it with it, whatever
  // the order a host destroys them in
  std::shared_ptr<qwen3_5::Rollout> rollout;
  std::unique_ptr<qwen3_5::Decoder> decoder;
  std::vector<qwen3_5::Stream> last;  // the streams of the last step, for propose
  std::vector<int32_t> head_ids;      // the heads of the last step's emitted tokens, stream after stream
  std::vector<float> head_log_probs;
  double step_seconds = 0.0, propose_seconds = 0.0;
};

struct frt_lm_update {
  std::shared_ptr<qwen3_5::Rollout> rollout;  // before the update: it goes after it
  std::unique_ptr<qwen3_5::Update> update;
  int64_t hidden = 0;
  int64_t place = -1;  // the next backward's trajectory's place in the batch (an ordered optimizer)
};

struct frt_lm_optimizer {
  std::shared_ptr<qwen3_5::Rollout> rollout;
  std::vector<std::shared_ptr<qwen3_5::Rollout>> replicas;  // (the others: they go after the optimizer too)
  std::unique_ptr<qwen3_5::Optimizer> optimizer;
};

struct frt_lm_vision {
  std::unique_ptr<qwen3_5::Vision> tower;
};

namespace {

thread_local std::string g_error;

template <typename Fn>
int guarded(Fn&& fn) {
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    g_error = e.what();
  } catch (...) {
    g_error = "unknown error";
  }
  return 1;
}

void need(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

extern "C" {

const char* frt_lm_last_error(void) { return g_error.c_str(); }
int frt_lm_abi_version(void) { return FRT_LM_ABI_VERSION; }

int frt_lm_create(const frt_lm_config* config, frt_lm** out) {
  return guarded([&] {
    need(config != nullptr && out != nullptr && config->model_dir != nullptr, "frt_lm_create: null argument");
    const std::string profile = config->profile != nullptr ? config->profile : "bf16";
    need(profile == "bf16" || profile == "fp32_stream", "frt_lm_create: profile must be bf16 or fp32_stream");
    std::vector<int> devices;
    for (int32_t i = 0; i < config->device_count; ++i) devices.push_back(config->devices[i]);
    auto lm = std::make_unique<frt_lm>();
    lm->rollout = std::make_shared<qwen3_5::Rollout>(config->model_dir, config->max_sessions, config->max_len, config->layers,
                                                     profile == "fp32_stream" ? qwen3_5::Profile::fp32_stream : qwen3_5::Profile::bf16, devices,
                                                     config->pool_rows);
    lm->decoder = std::make_unique<qwen3_5::Decoder>(*lm->rollout);
    *out = lm.release();
  });
}

void frt_lm_destroy(frt_lm* lm) { delete lm; }

int frt_lm_get_info(frt_lm* lm, frt_lm_info* info) {
  return guarded([&] {
    need(lm != nullptr && info != nullptr, "frt_lm_get_info: null argument");
    info->vocab = lm->rollout->config().vocab;
    info->hidden = lm->rollout->config().hidden;
    info->shares = static_cast<int32_t>(lm->rollout->shares());
    info->has_draft_head = lm->rollout->has_draft_head() ? 1 : 0;
    info->embed_is_f32 = lm->rollout->profile() == qwen3_5::Profile::fp32_stream ? 1 : 0;
  });
}

int frt_lm_reset(frt_lm* lm, int32_t session) {
  return guarded([&] {
    need(lm != nullptr, "frt_lm_reset: null decoder");
    lm->rollout->reset(session);
  });
}

int frt_lm_length(frt_lm* lm, int32_t session, int64_t* length) {
  return guarded([&] {
    need(lm != nullptr && length != nullptr, "frt_lm_length: null argument");
    *length = lm->rollout->length(session);
  });
}

int frt_lm_resize_pool(frt_lm* lm, int64_t rows) {
  return guarded([&] {
    need(lm != nullptr && rows > 0, "frt_lm_resize_pool: null argument or no rows");
    lm->rollout->resize_pool(rows);
  });
}

int frt_lm_free_rows(frt_lm* lm, int64_t* rows) {
  return guarded([&] {
    need(lm != nullptr && rows != nullptr, "frt_lm_free_rows: null argument");
    *rows = lm->rollout->free_rows();
  });
}

int frt_lm_fork(frt_lm* lm, int32_t from, int32_t to) {
  return guarded([&] {
    need(lm != nullptr, "frt_lm_fork: null decoder");
    lm->rollout->fork(from, to);
  });
}

int frt_lm_set_draft_list(frt_lm* lm, const int64_t* ids, int64_t count) {
  return guarded([&] {
    need(lm != nullptr && (count == 0 || ids != nullptr), "frt_lm_set_draft_list: null argument");
    lm->rollout->set_draft_list(std::vector<int64_t>(ids, ids + count));
  });
}

int frt_lm_copy_weights(frt_lm* to, frt_lm* from) {
  return guarded([&] {
    need(to != nullptr && from != nullptr, "frt_lm_copy_weights: null decoder");
    to->rollout->copy_weights_from(*from->rollout);
  });
}

int frt_lm_set_draft_window(frt_lm* lm, int64_t rows) {
  return guarded([&] {
    need(lm != nullptr && rows >= 0, "frt_lm_set_draft_window: null handle or a negative window");
    lm->rollout->set_draft_window(rows);
  });
}

int frt_lm_step(frt_lm* lm, const frt_lm_rows* context, int32_t contexts, frt_lm_stream* streams, int32_t count, float temperature,
                const int64_t* stops, int32_t stop_count) {
  return guarded([&] {
    need(lm != nullptr && (contexts == 0 || context != nullptr) && (count == 0 || streams != nullptr), "frt_lm_step: null argument");
    need(contexts > 0 || count > 0, "frt_lm_step: nothing to do");
    const double t0 = now();
    std::vector<qwen3_5::SessionRows> rows;
    for (int32_t i = 0; i < contexts; ++i) {
      const frt_lm_rows& c = context[i];
      need(c.count > 0 && c.ids != nullptr && c.pos != nullptr, "frt_lm_step: a context without rows");
      qwen3_5::SessionRows r{c.session, c.count, c.ids, c.pos, c.embeds, c.embed_at};
      rows.push_back(r);
    }
    std::vector<qwen3_5::Stream> s(static_cast<size_t>(count));
    std::vector<std::vector<int64_t>> drafts(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
      const frt_lm_stream& in = streams[i];
      need(in.drafts >= 0 && in.drafts <= FRT_LM_MAX_DRAFTS, "frt_lm_step: too many drafts");
      s[static_cast<size_t>(i)].session = in.session;
      s[static_cast<size_t>(i)].seed = in.seed;
      s[static_cast<size_t>(i)].next = in.next;
      s[static_cast<size_t>(i)].position = in.position;
      s[static_cast<size_t>(i)].limit = in.limit;
      drafts[static_cast<size_t>(i)].assign(in.draft, in.draft + in.drafts);
    }
    const std::vector<int64_t> stop(stops, stops + (stops != nullptr ? stop_count : 0));
    const std::vector<qwen3_5::Emitted> e = lm->decoder->step(s, drafts, temperature, stop, rows);
    for (int32_t i = 0; i < count; ++i) {
      frt_lm_stream& out = streams[i];
      const qwen3_5::Emitted& got = e[static_cast<size_t>(i)];
      out.emitted = static_cast<int32_t>(got.tokens.size());
      for (size_t j = 0; j < got.tokens.size(); ++j) {
        out.tokens[j] = got.tokens[j];
        out.log_probs[j] = got.log_probs[j];
      }
      out.next = s[static_cast<size_t>(i)].next;
      out.position = s[static_cast<size_t>(i)].position;
      out.drafts = 0;
    }
    lm->head_ids.clear();
    lm->head_log_probs.clear();
    for (const qwen3_5::Emitted& got : e) {
      lm->head_ids.insert(lm->head_ids.end(), got.head_ids.begin(), got.head_ids.end());
      lm->head_log_probs.insert(lm->head_log_probs.end(), got.head_log_probs.begin(), got.head_log_probs.end());
    }
    lm->last = s;
    lm->step_seconds += now() - t0;
  });
}

int frt_lm_score(frt_lm* lm, const frt_lm_rows* context, int32_t contexts, const int64_t* targets, float* log_probs) {
  return guarded([&] {
    need(lm != nullptr && context != nullptr && contexts > 0 && targets != nullptr && log_probs != nullptr, "frt_lm_score: null argument");
    std::vector<qwen3_5::SessionRows> rows;
    int64_t total = 0;
    for (int32_t i = 0; i < contexts; ++i) {
      const frt_lm_rows& c = context[i];
      need(c.count > 0 && c.ids != nullptr && c.pos != nullptr, "frt_lm_score: a context without rows");
      rows.push_back(qwen3_5::SessionRows{c.session, c.count, c.ids, c.pos, c.embeds, c.embed_at});
      total += c.count;
    }
    lm->rollout->append(rows);
    const std::vector<float> got = lm->rollout->log_probs(std::vector<int64_t>(targets, targets + total));
    for (int64_t i = 0; i < total; ++i) log_probs[i] = got[static_cast<size_t>(i)];
    lm->last.clear();
  });
}

int frt_lm_score_at(frt_lm* lm, const int64_t* ids, int64_t rows, int32_t per_row, float* log_probs) {
  return guarded([&] {
    need(lm != nullptr && ids != nullptr && log_probs != nullptr && rows > 0 && per_row > 0, "frt_lm_score_at: null argument");
    const std::vector<float> got = lm->rollout->log_probs_at(std::vector<int64_t>(ids, ids + rows * per_row), per_row);
    std::copy(got.begin(), got.end(), log_probs);
  });
}

int frt_lm_propose(frt_lm* lm, frt_lm_stream* streams, int32_t count, int32_t drafts, int32_t sampled, float temperature) {
  return guarded([&] {
    need(lm != nullptr && (count == 0 || streams != nullptr), "frt_lm_propose: null argument");
    need(drafts >= 0 && drafts <= FRT_LM_MAX_DRAFTS, "frt_lm_propose: too many drafts");
    need(static_cast<size_t>(count) == lm->last.size(), "frt_lm_propose: the streams of the last step, all of them, in its order");
    for (int32_t i = 0; i < count; ++i) streams[i].drafts = 0;
    if (count == 0 || drafts == 0 || !lm->rollout->has_draft_head()) return;
    const double t0 = now();
    const std::vector<std::vector<int64_t>> d = lm->decoder->propose(lm->last, drafts, sampled != 0, temperature);
    for (int32_t i = 0; i < count; ++i) {
      streams[i].drafts = static_cast<int32_t>(d[static_cast<size_t>(i)].size());
      for (size_t j = 0; j < d[static_cast<size_t>(i)].size(); ++j) streams[i].draft[j] = d[static_cast<size_t>(i)][j];
    }
    lm->propose_seconds += now() - t0;
  });
}

int frt_lm_times(frt_lm* lm, double* queue_seconds, double* step_seconds, double* propose_seconds) {
  return guarded([&] {
    need(lm != nullptr, "frt_lm_times: null decoder");
    if (queue_seconds != nullptr) *queue_seconds = lm->rollout->queue_seconds;
    if (step_seconds != nullptr) *step_seconds = lm->step_seconds;
    if (propose_seconds != nullptr) *propose_seconds = lm->propose_seconds;
  });
}

int frt_lm_set_heads(frt_lm* lm, int32_t k) {
  return guarded([&] {
    need(lm != nullptr && k >= 0 && k <= 64, "frt_lm_set_heads: null decoder, or a head of more than 64 tokens");
    lm->rollout->set_heads(k);
  });
}

int frt_lm_heads(frt_lm* lm, int32_t* ids, float* log_probs, int64_t capacity, int64_t* tokens) {
  return guarded([&] {
    need(lm != nullptr && tokens != nullptr, "frt_lm_heads: null argument");
    const int64_t k = lm->rollout->heads();
    const int64_t n = k > 0 ? static_cast<int64_t>(lm->head_ids.size()) / k : 0;
    *tokens = n;
    if (n == 0) return;
    need(ids != nullptr && log_probs != nullptr && capacity >= n, "frt_lm_heads: arrays for fewer tokens than the last step emitted");
    std::copy(lm->head_ids.begin(), lm->head_ids.end(), ids);
    std::copy(lm->head_log_probs.begin(), lm->head_log_probs.end(), log_probs);
  });
}

int frt_lm_graphs(frt_lm* lm, int64_t* captured, int64_t* replayed, int64_t* given_up) {
  return guarded([&] {
    need(lm != nullptr, "frt_lm_graphs: null decoder");
    if (captured != nullptr) *captured = lm->rollout->step_captures;
    if (replayed != nullptr) *replayed = lm->rollout->step_replays;
    if (given_up != nullptr) *given_up = lm->rollout->step_refused;
  });
}

int frt_lm_update_create(frt_lm* lm, int64_t chunk, int64_t stride, frt_lm_update** out) {
  return guarded([&] {
    need(lm != nullptr && out != nullptr, "frt_lm_update_create: null argument");
    auto u = std::make_unique<frt_lm_update>();
    u->rollout = lm->rollout;
    u->update = std::make_unique<qwen3_5::Update>(*lm->rollout, chunk, stride);
    u->hidden = lm->rollout->config().hidden;
    *out = u.release();
  });
}

void frt_lm_update_destroy(frt_lm_update* update) { delete update; }

int frt_lm_update_forward(frt_lm_update* update, const frt_lm_rows* rows, const int64_t* targets, float* log_probs, const int64_t* at_ids, int32_t per_row,
                          float* at_log_probs) {
  return guarded([&] {
    need(update != nullptr && rows != nullptr && targets != nullptr && log_probs != nullptr, "frt_lm_update_forward: null argument");
    need(rows->count > 0 && rows->ids != nullptr && rows->pos != nullptr, "frt_lm_update_forward: a trajectory without rows");
    need((at_ids == nullptr) == (at_log_probs == nullptr) && (at_ids == nullptr || per_row > 0), "frt_lm_update_forward: the tokens to score and their output go together");
    const qwen3_5::SessionRows r{rows->session, rows->count, rows->ids, rows->pos, rows->embeds, rows->embed_at};
    const std::vector<int64_t> t(targets, targets + rows->count);
    std::vector<int64_t> at;
    if (at_ids != nullptr) at.assign(at_ids, at_ids + rows->count * per_row);
    std::vector<float> lp, at_lp;
    update->update->forward(r, t, &lp, at_ids != nullptr ? &at : nullptr, per_row, at_ids != nullptr ? &at_lp : nullptr);
    std::copy(lp.begin(), lp.end(), log_probs);
    if (at_ids != nullptr) std::copy(at_lp.begin(), at_lp.end(), at_log_probs);
  });
}

int frt_lm_update_backward(frt_lm_update* update, const float* dense, const int32_t* place_rows, const int64_t* place_tokens, const float* place_values,
                           int64_t places, int32_t keep) {
  return guarded([&] {
    need(update != nullptr && dense != nullptr && places >= 0 && (places == 0 || (place_rows != nullptr && place_tokens != nullptr && place_values != nullptr)),
         "frt_lm_update_backward: null argument");
    const int64_t n = update->update->rows();
    need(n > 0, "frt_lm_update_backward: no trajectory was given to the forward");
    update->update->keep = keep != 0;
    update->update->backward(std::vector<float>(dense, dense + n), std::vector<int32_t>(place_rows, place_rows + places),
                             std::vector<int64_t>(place_tokens, place_tokens + places), std::vector<float>(place_values, place_values + places));
  });
}

int frt_lm_update_squares(frt_lm_update* update, double* squares, int32_t reset) {
  return guarded([&] {
    need(update != nullptr && squares != nullptr, "frt_lm_update_squares: null argument");
    *squares = update->update->squares();
    if (reset != 0) update->update->clear_squares();
  });
}

int frt_lm_update_adjoint(frt_lm_update* update, float* out, int64_t capacity) {
  return guarded([&] {
    need(update != nullptr && out != nullptr, "frt_lm_update_adjoint: null argument");
    need(capacity >= update->update->rows() * update->hidden, "frt_lm_update_adjoint: an array for fewer rows than the trajectory's");
    const std::vector<float> a = update->update->adjoint();
    std::copy(a.begin(), a.end(), out);
  });
}

int frt_lm_update_set_stride(frt_lm_update* update, int64_t stride) {
  return guarded([&] {
    need(update != nullptr, "frt_lm_update_set_stride: null update");
    update->update->set_stride(stride);
  });
}

int frt_lm_update_set_boundary_dir(frt_lm_update* update, const char* dir) {
  return guarded([&] {
    need(update != nullptr, "frt_lm_update_set_boundary_dir: null update");
    update->update->set_boundary_dir(dir != nullptr ? dir : "");
  });
}

int frt_lm_update_adjoint_rows(frt_lm_update* update, const int64_t* rows, int64_t count, float* out) {
  return guarded([&] {
    need(update != nullptr && count >= 0 && (count == 0 || (rows != nullptr && out != nullptr)), "frt_lm_update_adjoint_rows: null argument");
    update->update->adjoint_rows(rows, count, out);
  });
}

int frt_lm_update_gradient(frt_lm_update* update, int32_t share, const char* name, float* out, int64_t capacity, int64_t* count) {
  return guarded([&] {
    need(update != nullptr && name != nullptr && count != nullptr, "frt_lm_update_gradient: null argument");
    const std::vector<float> g = update->update->grad_host(share, name);
    *count = static_cast<int64_t>(g.size());
    if (out != nullptr && capacity >= *count) std::copy(g.begin(), g.end(), out);
  });
}

void frt_lm_update_zero(frt_lm_update* update) {
  if (update != nullptr) update->update->zero();
}

int frt_lm_optimizer_create(frt_lm* lm, const frt_lm_optimizer_config* config, frt_lm_optimizer** out) {
  return guarded([&] {
    need(lm != nullptr && config != nullptr && out != nullptr, "frt_lm_optimizer_create: null argument");
    qwen3_5::Optimizer::Config c;
    c.beta1 = config->beta1, c.beta2 = config->beta2, c.eps = config->eps, c.weight_decay = config->weight_decay, c.max_grad_norm = config->max_grad_norm;
    if (config->state_dir != nullptr) c.state_dir = config->state_dir;
    need(config->grad_host_bytes >= 0, "frt_lm_optimizer_create: a negative budget for the gradients");
    c.grad_host_bytes = config->grad_host_bytes;
    auto o = std::make_unique<frt_lm_optimizer>();
    o->rollout = lm->rollout;
    o->optimizer = std::make_unique<qwen3_5::Optimizer>(*lm->rollout, c);
    *out = o.release();
  });
}

void frt_lm_optimizer_destroy(frt_lm_optimizer* optimizer) { delete optimizer; }

int frt_lm_update_set_optimizer(frt_lm_update* update, frt_lm_optimizer* optimizer) {
  return guarded([&] {
    need(update != nullptr, "frt_lm_update_set_optimizer: null update");
    if (optimizer == nullptr) {
      update->update->taken = nullptr;
      update->update->taken_rows = nullptr;
      update->update->settled_group = nullptr;
      return;
    }
    qwen3_5::Optimizer* o = optimizer->optimizer.get();
    const qwen3_5::Rollout* r = update->rollout.get();  // (the optimizer's first decoder or one of its replicas)
    const int64_t* place = &update->place;           // (the update outlives its handover functions)
    update->update->taken = [o, r, place](int64_t share, const std::string& name, const float* gradient, int64_t count) {
      o->accumulate(*r, share, name, gradient, count, *place);
    };
    update->update->taken_rows = [o, r, place](int64_t share, const std::string& name, const float* gradient, int64_t width, const std::vector<int64_t>& rows) {
      o->accumulate_rows(*r, share, name, gradient, width, rows, *place);
    };
    update->update->settled_group = [o, r] { o->settled(*r); };
  });
}

int frt_lm_optimizer_step(frt_lm_optimizer* optimizer, double lr, frt_lm_optimizer_result* result) {
  return guarded([&] {
    need(optimizer != nullptr && result != nullptr, "frt_lm_optimizer_step: null argument");
    const qwen3_5::Optimizer::Result r = optimizer->optimizer->step(lr);
    *result = frt_lm_optimizer_result{r.norm, r.coefficient, r.skipped ? 1 : 0, r.parameters, r.predicted, r.changed, r.predicted_tower, r.changed_tower};
  });
}

int frt_lm_optimizer_set_grad_host_bytes(frt_lm_optimizer* optimizer, int64_t bytes) {
  return guarded([&] {
    need(optimizer != nullptr && bytes >= 0, "frt_lm_optimizer_set_grad_host_bytes: null optimizer or a negative budget");
    optimizer->optimizer->set_grad_host_bytes(bytes);
  });
}

int frt_lm_optimizer_set_grad_device_bytes(frt_lm_optimizer* optimizer, int64_t share, int64_t bytes) {
  return guarded([&] {
    need(optimizer != nullptr && bytes >= 0, "frt_lm_optimizer_set_grad_device_bytes: null optimizer or a negative budget");
    optimizer->optimizer->set_grad_device_bytes(share, bytes);
  });
}

int frt_lm_optimizer_grad_device_used(frt_lm_optimizer* optimizer, int64_t* bytes) {
  return guarded([&] {
    need(optimizer != nullptr && bytes != nullptr, "frt_lm_optimizer_grad_device_used: null argument");
    *bytes = optimizer->optimizer->grad_device_used();
  });
}

int frt_lm_optimizer_grad_placement(frt_lm_optimizer* optimizer, int64_t* host_bytes, int64_t* file_bytes) {
  return guarded([&] {
    need(optimizer != nullptr && host_bytes != nullptr && file_bytes != nullptr, "frt_lm_optimizer_grad_placement: null argument");
    const auto [host, file] = optimizer->optimizer->grad_placement();
    *host_bytes = host;
    *file_bytes = file;
  });
}

int frt_lm_optimizer_save(frt_lm_optimizer* optimizer, const char* dir) {
  return guarded([&] {
    need(optimizer != nullptr && dir != nullptr, "frt_lm_optimizer_save: null argument");
    optimizer->optimizer->save(dir);
  });
}

int frt_lm_vision_create(const char* model_dir, int32_t device, frt_lm_vision** out) {
  return guarded([&] {
    need(model_dir != nullptr && out != nullptr, "frt_lm_vision_create: null argument");
    auto v = std::make_unique<frt_lm_vision>();
    v->tower = std::make_unique<qwen3_5::Vision>(model_dir, device);
    *out = v.release();
  });
}

void frt_lm_vision_destroy(frt_lm_vision* tower) { delete tower; }

int frt_lm_vision_get_info(frt_lm_vision* tower, frt_lm_vision_info* info) {
  return guarded([&] {
    need(tower != nullptr && info != nullptr, "frt_lm_vision_get_info: null argument");
    const qwen3_5::VisionConfig& c = tower->tower->config();
    *info = frt_lm_vision_info{c.patch, c.temporal, c.merge, c.channels, c.out_hidden};
  });
}

int frt_lm_vision_copy_parameters(frt_lm_vision* to, frt_lm_vision* from) {
  return guarded([&] {
    need(to != nullptr && from != nullptr, "frt_lm_vision_copy_parameters: null tower");
    to->tower->copy_parameters_from(*from->tower);
  });
}

int frt_lm_vision_set_helpers(frt_lm_vision* tower, const int32_t* devices, int32_t count) {
  return guarded([&] {
    need(tower != nullptr && count >= 0 && (count == 0 || devices != nullptr), "frt_lm_vision_set_helpers: null argument");
    tower->tower->set_helpers(std::vector<int>(devices, devices + count));
  });
}

int frt_lm_vision_encode(frt_lm_vision* tower, const float* pixels, const int64_t* grid_thw, int32_t images, float* out) {
  return guarded([&] {
    need(tower != nullptr && images >= 0 && (images == 0 || (pixels != nullptr && grid_thw != nullptr && out != nullptr)), "frt_lm_vision_encode: null argument");
    tower->tower->encode(pixels, grid_thw, images, out);
  });
}

int frt_lm_vision_backward(frt_lm_vision* tower, const float* pixels, const int64_t* grid_thw, int32_t images, const float* d_out) {
  return guarded([&] {
    need(tower != nullptr && images >= 0 && (images == 0 || (pixels != nullptr && grid_thw != nullptr && d_out != nullptr)), "frt_lm_vision_backward: null argument");
    tower->tower->backward(pixels, grid_thw, images, d_out);
  });
}

void frt_lm_vision_zero(frt_lm_vision* tower) {
  if (tower != nullptr) tower->tower->zero_grads();
}

int frt_lm_vision_gradient(frt_lm_vision* tower, const char* name, float* out, int64_t capacity, int64_t* count) {
  return guarded([&] {
    need(tower != nullptr && name != nullptr && count != nullptr, "frt_lm_vision_gradient: null argument");
    const float* g = tower->tower->grad(name);
    *count = 0;
    if (g == nullptr) return;
    for (const auto& [n, c] : tower->tower->parameters())
      if (n == name) *count = c;
    if (out != nullptr && capacity >= *count) {
      DeviceScope scope(tower->tower->device());
      cuda_synchronize();
      copy_device_to_host(out, g, static_cast<size_t>(*count) * 4);
    }
  });
}

int frt_lm_optimizer_add_vision(frt_lm_optimizer* optimizer, frt_lm_vision* tower) {
  return guarded([&] {
    need(optimizer != nullptr && tower != nullptr, "frt_lm_optimizer_add_vision: null argument");
    optimizer->optimizer->add_tower(*tower->tower);
  });
}

int frt_lm_optimizer_add_replica(frt_lm_optimizer* optimizer, frt_lm* lm, frt_lm_vision* tower) {
  return guarded([&] {
    need(optimizer != nullptr && lm != nullptr, "frt_lm_optimizer_add_replica: null argument");
    optimizer->optimizer->add_replica(*lm->rollout, tower != nullptr ? tower->tower.get() : nullptr);
    optimizer->replicas.push_back(lm->rollout);
  });
}

int frt_lm_optimizer_set_ordered(frt_lm_optimizer* optimizer, int32_t ordered) {
  return guarded([&] {
    need(optimizer != nullptr, "frt_lm_optimizer_set_ordered: null optimizer");
    optimizer->optimizer->set_ordered(ordered != 0);
  });
}

int frt_lm_update_set_place(frt_lm_update* update, int64_t place) {
  return guarded([&] {
    need(update != nullptr && place >= 0, "frt_lm_update_set_place: null update or a negative place");
    update->place = place;
  });
}

int frt_lm_optimizer_abort(frt_lm_optimizer* optimizer) {
  return guarded([&] {
    need(optimizer != nullptr, "frt_lm_optimizer_abort: null optimizer");
    optimizer->optimizer->abort();
  });
}

int frt_lm_optimizer_end_place(frt_lm_optimizer* optimizer, int64_t place) {
  return guarded([&] {
    need(optimizer != nullptr && place >= 0, "frt_lm_optimizer_end_place: null optimizer or a negative place");
    optimizer->optimizer->end_place(place);
  });
}

int frt_lm_optimizer_take_tower(frt_lm_optimizer* optimizer, frt_lm_vision* tower, int64_t place) {
  return guarded([&] {
    need(optimizer != nullptr && tower != nullptr, "frt_lm_optimizer_take_tower: null argument");
    optimizer->optimizer->take_tower(*tower->tower, place);
  });
}

}  // extern "C"
