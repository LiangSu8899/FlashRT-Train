// train_pi05: supervised training of pi0.5 without a framework and without Python.
//
// The engine's step (native/api/flashrt_train.h, through the shared library and nothing else) over a set of
// pre-processed batches (native/runtime/batches.h), with what a run needs around it: the learning-rate schedule, a
// log line per step, the run's state saved as it goes and at a signal, a resume from it, the trained weights written
// out. It owns no data pipeline: a host writes the batches once (flashrt_train/batches.py, or its own writer of the
// same layout). The same batches through the Python binding take the same steps bit for bit
// (tools/pi05/train_app_check.py).
//
//   train_pi05 --checkpoint model.safetensors --batches DIR --steps N [--profile openpi_bf16] [--adamw foreach]
//              [--lr 2.5e-5 --warmup-steps 1000 --decay-steps 30000 --decay-lr 2.5e-6 --schedule factor|openpi] [--beta1 --beta2 --eps
//              --weight-decay --max-grad-norm] [--frozen a,b] [--device 0] [--arena-gib 0] [--gemm-algo heuristic]
//              [--state DIR --state-every K] [--resume] [--weights-out FILE] [--log FILE]
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/flashrt_train.h"
#include "runtime/batches.h"
#include "runtime/json.h"
#include "runtime/schedule.h"
#include "runtime/state.h"

using namespace flashrt_train::runtime;

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

void check(int code, const char* what) {
  if (code != 0) throw std::runtime_error(std::string(what) + ": " + frt_last_error());
}

struct Args {
  std::map<std::string, std::string> values;
  explicit Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument " + key);
      if (key == "--resume") {
        values[key] = "1";
      } else {
        if (i + 1 >= argc) throw std::runtime_error(key + " needs a value");
        values[key] = argv[++i];
      }
    }
  }
  bool has(const std::string& key) const { return values.count(key) != 0; }
  std::string str(const std::string& key, const std::string& fallback = "") const {
    const auto it = values.find(key);
    return it == values.end() ? fallback : it->second;
  }
  std::string required(const std::string& key) const {
    if (!has(key)) throw std::runtime_error(key + " is required");
    return values.at(key);
  }
  double number(const std::string& key, double fallback) const { return has(key) ? std::strtod(values.at(key).c_str(), nullptr) : fallback; }
  int64_t integer(const std::string& key, int64_t fallback) const { return has(key) ? std::strtoll(values.at(key).c_str(), nullptr, 10) : fallback; }
};

void* device_alloc(frt_trainer* trainer, size_t nbytes) {
  void* p = nullptr;
  check(frt_device_alloc(trainer, nbytes, &p), "device memory");
  return p;
}

int run(int argc, char** argv) {
  const Args args(argc, argv);
  const std::string checkpoint = args.required("--checkpoint");
  const BatchSet set = BatchSet::open(args.required("--batches"));
  const int64_t steps = args.integer("--steps", 0);
  const std::string state_dir = args.str("--state"), log_path = args.str("--log"), weights_out = args.str("--weights-out");
  const int64_t state_every = args.integer("--state-every", 0);
  if (steps <= 0) throw std::runtime_error("--steps must be positive");
  if ((state_every > 0 || args.has("--resume")) && state_dir.empty()) throw std::runtime_error("--state names the directory of the run's state");

  frt_trainer_config config;
  frt_trainer_config_default(&config);
  const std::string profile = args.str("--profile", config.profile), adamw = args.str("--adamw", config.adamw);
  const std::string gemm_algo = args.str("--gemm-algo"), frozen = args.str("--frozen");
  config.model_path = checkpoint.c_str();
  config.profile = profile.c_str();
  config.adamw = adamw.c_str();
  config.text_tokens = set.text_tokens;
  config.suffix_len = set.horizon;
  config.cameras = set.cameras;
  config.beta1 = args.number("--beta1", config.beta1);
  config.beta2 = args.number("--beta2", config.beta2);
  config.eps = args.number("--eps", config.eps);
  config.weight_decay = args.number("--weight-decay", config.weight_decay);
  config.max_grad_norm = args.number("--max-grad-norm", config.max_grad_norm);
  config.arena_bytes = static_cast<size_t>(args.number("--arena-gib", 0.0) * static_cast<double>(size_t{1} << 30));
  config.device = static_cast<int>(args.integer("--device", 0));
  if (!gemm_algo.empty()) config.gemm_algo = gemm_algo.c_str();
  if (!frozen.empty()) config.frozen = frozen.c_str();
  config.optimizer = 1;
  Schedule schedule;
  schedule.lr = args.number("--lr", schedule.lr);
  schedule.warmup_steps = args.integer("--warmup-steps", schedule.warmup_steps);
  schedule.decay_steps = args.integer("--decay-steps", schedule.decay_steps);
  schedule.decay_lr = args.number("--decay-lr", schedule.decay_lr);
  const std::string schedule_form = args.str("--schedule", "factor");
  if (schedule_form != "factor" && schedule_form != "openpi") throw std::runtime_error("--schedule is factor or openpi");
  schedule.openpi = schedule_form == "openpi";

  frt_trainer* trainer = nullptr;
  check(frt_trainer_create(&config, &trainer), "creating the trainer");
  int64_t first = 0;
  if (args.has("--resume")) {
    const Json extra = load_state(trainer, state_dir);
    first = extra.at("step").as_int();
    std::printf("resumed from %s: step %lld, %lld optimizer steps taken\n", state_dir.c_str(), static_cast<long long>(first),
                static_cast<long long>(frt_trainer_optimizer_steps(trainer)));
  }

  // the batch on the device: the pixels as read (or the images as the step takes them), the tokens, the actions, the noise
  const int64_t B = set.batch, C = set.cameras, plane = set.height * set.width;
  const size_t image_bytes = static_cast<size_t>(B * 3 * plane) * 2;
  void* pixels = set.images_u8 ? device_alloc(trainer, set.camera_bytes()) : nullptr;
  std::vector<void*> images(static_cast<size_t>(C));
  for (auto& image : images) image = device_alloc(trainer, image_bytes);
  void* tokens = device_alloc(trainer, set.token_bytes());
  void* actions = device_alloc(trainer, set.action_bytes());
  void* noise = device_alloc(trainer, set.action_bytes());

  FILE* log = log_path.empty() ? nullptr : std::fopen(log_path.c_str(), args.has("--resume") ? "a" : "w");
  if (!log_path.empty() && !log) throw std::runtime_error("cannot write " + log_path);
  const auto save = [&](int64_t next_step) {
    Json extra = Json::object();
    extra.set("step", Json::number(next_step));
    extra.set("batches", Json::string(set.directory));
    save_state(trainer, state_dir, extra);
  };

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::printf("train_pi05: %lld batches of %lld in %s (%s images, %lld cameras); steps %lld to %lld; profile %s, AdamW %s\n",
              static_cast<long long>(set.batches), static_cast<long long>(B), set.directory.c_str(), set.images_u8 ? "uint8" : "bf16",
              static_cast<long long>(C), static_cast<long long>(first), static_cast<long long>(steps), profile.c_str(), adamw.c_str());
  std::fflush(stdout);
  BatchReader reader(set, first);
  const auto t0 = std::chrono::steady_clock::now();
  int64_t step = first;
  for (; step < steps && !g_stop; ++step) {
    const auto t_step = std::chrono::steady_clock::now();
    const Batch& batch = reader.next();
    for (int64_t c = 0; c < C; ++c) {
      const uint8_t* src = batch.images + static_cast<size_t>(c) * set.camera_bytes();
      if (set.images_u8) {
        check(frt_copy(trainer, pixels, src, set.camera_bytes()), "copying pixels");
        check(frt_images_to_model(trainer, static_cast<const uint8_t*>(pixels), images[static_cast<size_t>(c)], B, set.height, set.width), "mapping pixels");
      } else {
        check(frt_copy(trainer, images[static_cast<size_t>(c)], src, image_bytes), "copying images");
      }
    }
    check(frt_copy(trainer, tokens, batch.tokens, set.token_bytes()), "copying tokens");
    check(frt_copy(trainer, actions, batch.actions, set.action_bytes()), "copying actions");
    check(frt_copy(trainer, noise, batch.noise, set.action_bytes()), "copying noise");
    frt_step_inputs in;
    std::memset(&in, 0, sizeof in);
    in.batch = B;
    for (int64_t c = 0; c < C; ++c) in.images[c] = images[static_cast<size_t>(c)];
    in.lang_tokens = static_cast<const int64_t*>(tokens);
    in.lang_masks = batch.masks;
    in.actions = actions;
    in.actions_dtype = FRT_F32;
    in.noise = static_cast<const float*>(noise);
    in.time = batch.time;
    in.image_masks = batch.image_masks;
    const double lr = schedule.at(step);
    frt_step_result result;
    check(frt_trainer_step(trainer, &in, lr, &result), "the step");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step).count();
    if (log) {
      std::fprintf(log, "{\"step\": %lld, \"batch\": %lld, \"loss\": %.17g, \"grad_norm\": %.9g, \"clip\": %.9g, \"lr\": %.17g, \"ms\": %.3f}\n",
                   static_cast<long long>(step), static_cast<long long>(batch.index), result.loss_mean, static_cast<double>(result.grad_total_norm),
                   static_cast<double>(result.clip_coefficient), lr, ms);
      std::fflush(log);
    }
    if (step == first || (step + 1) % 100 == 0 || step + 1 == steps) {
      std::printf("step %lld: loss %.6f, gradient norm %.4f, lr %.3e, %.1f ms\n", static_cast<long long>(step), result.loss_mean,
                  static_cast<double>(result.grad_total_norm), lr, ms);
      std::fflush(stdout);
    }
    if (state_every > 0 && (step + 1) % state_every == 0 && step + 1 < steps) save(step + 1);
  }
  check(frt_trainer_synchronize(trainer), "synchronizing");
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!state_dir.empty()) save(step);
  if (step == steps && !weights_out.empty()) write_weights(trainer, weights_out);
  std::printf("%s at step %lld after %.1f s; %lld optimizer steps; parameters crc32 %08x\n", step == steps ? "done" : "stopped by a signal",
              static_cast<long long>(step), seconds, static_cast<long long>(frt_trainer_optimizer_steps(trainer)), parameters_crc(trainer));
  if (log) std::fclose(log);
  for (void* p : images) frt_device_free(trainer, p);
  for (void* p : {pixels, tokens, actions, noise}) frt_device_free(trainer, p);
  frt_trainer_destroy(trainer);
  return step == steps ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "train_pi05: %s\n", e.what());
    return 1;
  }
}
