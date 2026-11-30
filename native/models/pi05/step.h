#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/arena.h"
#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "core/weights.h"
#include "models/pi05/config.h"
#include "models/pi05/inputs.h"
#include "models/pi05/objective.h"

namespace flashrt_train {
namespace pi05 {

// Tensors kept from the forward for the backward pass. Like the eager step with per-layer checkpointing, only layer
// inputs are kept; layer internals are recomputed during the backward unless the activation plan saved them.
struct StepState {
  int64_t batch = 0;
  // The three cameras run through the SigLIP tower as one batch of 3 * B images (camera-major rows).
  // With image history the rows are (camera, sample, frame) for the layers that see every frame: 3 * B * frames.
  std::vector<DTensor> siglip_inputs;  // [layer] -> [3 * B (* frames), 256, 1152], after the temporal embedding
  DTensor siglip_outputs;              // tower output before post_layernorm, [3 * B, 256, 1152]
  DTensor frame_posemb;                // image history: bf16 [frames, 1152] temporal embedding
  DTensor causal_frames;               // image history: u8 [3 * B * 256 * heads, frames, frames] causal mask
  std::vector<DTensor> joint_prefix_inputs;                          // [layer] -> [B, P, 2048]
  std::vector<DTensor> joint_suffix_inputs;                          // [layer] -> [B, blocks * S, 1024]
  DTensor suffix_final;                                              // after the last joint layer
  std::vector<DTensor> x;                                            // [block] action_in_proj inputs [B, S, A] (its weights' dtype)
  std::vector<DTensor> time_embedding, conditions;                   // [block] [B, 1024] (the time MLP's dtype)
  std::vector<DTensor> dense_conditions;  // [block] the conditions as the adaptive-norm dense layers read them: the same
                                          // tensors, or bf16 casts when those layers compute in bf16 from fp32 conditions
                                          // (Profile::kOpenpiJax)
  std::vector<DTensor> final_modulation, final_normed, pi;           // [block]; pi [B, S, A] in the action head's dtype
  DTensor loss_mask, loss_count;  // the step's loss weights (StepInputs::loss_mask) and f32 [1] max(bf16(sum(w)), 1); empty without
  DTensor mask_a, mask_b, rope_cos, rope_sin;
  DTensor mask_s;  // block A's action-token query rows of mask_a, [B, S, K_P]: the attention backward over those rows alone
                   // (joint layers whose VLM half is frozen); empty when no layer runs it
  DTensor key_count, key_count_s;  // with the stated attention: int32 [B] valid prefix keys of every sample, and that plus the action rows
  DTensor key_index, key_rank;     // and int32 [B, prefix]: a sample's valid prefix columns in order, every column's place among them (-1: none)
  DTensor loss_elements;
  int64_t text_len = 0;  // text columns kept in the prefix (Step::set_dynamic_text)
  DTensor text_ids;      // [B * text_len] token ids of the kept columns
  DTensor time_dev;      // f32 [B] copy of StepInputs::time (objectives that use per-sample times)
  // Host part of the step (Step::prepare).
  bool prepared = false;         // prepare() allocated and uploaded this state's host-derived inputs
  bool tables_uploaded = false;  // masks and RoPE tables filled (else forward() fills them while the towers run)
  bool defer_loss_read = false;  // forward() leaves StepOutputs::loss_mean at 0 (read later with Step::loss_mean)
  // Text-embedding backward grouping of the token ids: unique ids, group offsets into the positions ordered by id, and
  // the unique count; host copies and device uploads sized for the batch.
  std::vector<int64_t> embed_unique, embed_offsets, embed_order;
  // Soft prompt: row ids (dataset_id * tokens + t) of every prompt token, and their groups for the ordered backward scatter.
  DTensor soft_ids, soft_unique_ids, soft_group_offsets, soft_group_order, soft_unique_count;
  std::vector<int64_t> soft_unique, soft_offsets, soft_order;
  DTensor embed_unique_ids, embed_group_offsets, embed_group_order, embed_unique_count;
  // Per-layer internals kept by the forward when the activation plan saves them (owned by Step's types; the tensors live
  // in the arena like everything above). The backward consumes them: run it once per forward.
  std::shared_ptr<void> saved;
};

// A rollout's prefix: what an observation leaves for the action expert. The prefix runs through the language model
// once; every layer's rotated keys and values are kept, with room for the action tokens' rows that each velocity
// evaluation writes behind them. The tensors live in the step's arena (released by the caller with its mark).
struct PolicyState {
  int64_t batch = 0;
  int64_t text_len = 0;
  std::vector<DTensor> k, v;       // [layer] -> bf16 [B, prefix + suffix, 256]: prefix rows from policy_prefix, action rows per evaluation
  // With the stated attention: the same keys and values compact (a sample's valid prefix rows in their order, its action
  // rows right behind them), the valid prefix rows of every sample (int32 [B]) and that plus the action rows, and the
  // columns of those rows (int32 [B, prefix]: in order, and every column's place among them, -1 for none).
  std::vector<DTensor> kc, vc;
  DTensor key_count, key_count_s, key_index, key_rank;
  DTensor mask_s;                  // u8 [B, S, key pitch]: what the action tokens attend (the valid prefix and each other)
  DTensor rope_cos, rope_sin;      // bf16 [B, prefix + suffix, 256]: every token's rotary tables (the backward's layout)
  DTensor rope_cos_s, rope_sin_s;  // bf16 [B, S, 256]: the action tokens' rows of them, contiguous
  DTensor feature;                 // f32 [B, language model width]: the mean over the valid prefix tokens of the last
                                   // hidden state the schedule computes (the last layer's input; that layer only gives
                                   // keys and values). A value function's input; set by policy_prefix, not by policy_import.
  bool has_feature = false;
};

// What a prefix takes from its masks alone (what attends what, which rows hold a token, every token's rotary rows),
// on the device for the calls that share the masks: policy_prefix copies it into its state instead of building it on
// the host and uploading it, so such a call queues device work only (a captured prefix replays it).
struct PolicyTables {
  bool ready = false;
  DeviceBuffer mask_p, valid_p, mask_s, rope_cos, rope_sin;
};

// What the times of a rollout's evaluations leave for the action expert: the modulation of every adaptive norm (a
// layer's input norm, its post-attention norm; the final norm), for every (evaluation, sample) at once. It depends on
// the times and the weights alone, so a sampler computes it once for its whole schedule. In the step's arena.
struct PolicyConditions {
  int64_t batch = 0;
  int steps = 0;
  std::vector<DTensor> modulation;  // [2 * layers + 1] -> [steps * batch, 3 * expert dim] in the adaptive norms' dtype
};

// The native π0.5 training step: forward, backward and the host part of a step, on weights held in a ModelWeights
// buffer, with activations in an Arena. One instance per (config, objective); the objective decides the suffix blocks
// and the loss, the step owns the backbone.
class Step {
 public:
  Step(const ModelWeights& weights, Blas& blas, Arena& arena, const Config& config, const Objective& objective);

  const Config& config() const { return config_; }
  int blocks() const { return blocks_; }

  // Activation memory budget. The forward keeps what the backward needs for as many layer parts as fit, in order of
  // recompute time saved per byte: joint layer cores, then their VLM MLP activations, then SigLIP layers, then (with
  // FRT_TRAIN_KEPT_LOGITS=last) the joint layers' attention logits; the backward recomputes the rest. 0 recomputes everything (like eager with per-layer checkpointing). Gradients are bit-identical
  // for every budget: the recompute repeats the forward's calls exactly.
  static constexpr size_t kSaveEverything = static_cast<size_t>(-1);
  // Automatic budget: the first step at a batch size recomputes everything and measures the arena's high-water mark;
  // later steps at that batch size keep activations in whatever the arena has above it (less a margin). Gradients are
  // the same bits whatever is kept.
  static constexpr size_t kAutoBudget = static_cast<size_t>(-2);
  void set_activation_budget(size_t bytes) { activation_budget_ = bytes; }
  // The budget plan_activations uses for a batch size (kAutoBudget resolved; 0 while calibrating).
  size_t activation_budget_for(int64_t batch) const {
    if (activation_budget_ != kAutoBudget) return activation_budget_;
    return batch == auto_budget_batch_ ? auto_budget_bytes_ : 0;
  }
  bool fused_gate_up(const ParamView& gate, const ParamView& up) const;  // whether these two run as one GEMM
  size_t activation_budget() const { return activation_budget_; }

  struct ActivationPlan {
    std::vector<bool> joint_core, joint_mlp;  // [joint layer]
    std::vector<bool> joint_logits;           // [joint layer] the core's attention logits kept (only with the core)
    std::vector<bool> siglip;                 // [vision layer], the three cameras as one batch
    size_t bytes = 0;                                     // what the kept parts hold
  };
  ActivationPlan plan_activations(int64_t batch) const;  // at the text length of the last prepared step

  // Cut the text columns no sample uses (padding past the batch's last valid token), so the prefix shrinks from
  // 3 * 256 + text_tokens to 3 * 256 + text_len tokens. Padding contributes nothing to the loss or the gradients: the
  // step's math is unchanged, while its GEMMs run on fewer rows (another fp32 accumulation order, the class of cuBLASLt
  // algorithm noise). Off by default: the host's full layout, bit-identical to the reference. `bucket` rounds the kept
  // length up to a multiple (extra columns are padding too), so batches of slightly different prompt lengths share
  // shapes, plans and a captured step graph.
  void set_dynamic_text(bool on, int64_t bucket = 1) {
    dynamic_text_ = on;
    text_bucket_ = bucket > 0 ? bucket : 1;
  }
  int64_t soft_len() const { return config_.soft_prompt_tokens; }  // learned prompt tokens after the text (0: none)
  int64_t prefix_len() const { return config_.cameras * arch::kVisionTokens + text_len_ + soft_len(); }
  int64_t joint_len() const { return prefix_len() + blocks_ * config_.suffix_len; }
  // Row pitch of the attention logits / probabilities / masks over the K_A = prefix + suffix keys. The kernels and the
  // GEMMs accept a padded pitch (both blocks). Rows sit on a pitch rounded up to 8 keys (see key_pitch): the backward's
  // transposed reads of the probabilities then run cuBLASLt's aligned kernels. A power-of-two pitch is avoided (1018
  // keys go to 1032, not 1024): a power-of-two row stride measured a slower forward on an A100.
  // FRT_TRAIN_KEY_PITCH=packed restores packed rows (another accumulation order, the earlier digests).
  // Key extent of the joint attention GEMMs: the pitch (a multiple of 8, cuBLASLt's aligned kernels) when the padding
  // keys can be read (the keys of block B's tokens follow block A's in every sample) and FRT_TRAIN_KEY_EXTENT allows
  // it; the probabilities' and logit gradients' padding columns are zeroed, so the products are unchanged.
  int64_t key_extent() const {
    const int64_t keys = prefix_len() + config_.suffix_len, pitch = key_pitch();
    return padded_key_extent_ && pitch <= joint_len() ? pitch : keys;
  }
  int64_t key_pitch() const {
    const int64_t keys = prefix_len() + config_.suffix_len;
    if (!aligned_key_pitch_) return keys;
    const int64_t pitch = (keys + 7) / 8 * 8;
    return (pitch & (pitch - 1)) == 0 ? pitch + 8 : pitch;  // not a power of two
  }
  // The two switches below default to the environment (FRT_TRAIN_KEY_PITCH, FRT_TRAIN_MLP_GATE_UP) and are set by a host
  // before the first step; both are Tier-2 choices (see docs/EQUIVALENCE.md).
  void set_aligned_key_pitch(bool on) { aligned_key_pitch_ = on; }
  void set_fused_gate_up(bool on) { fused_gate_up_ = on; }
  void set_fused_temporal_attention(bool on) { fused_temporal_attention_ = on; }
  void set_fused_vision_attention(bool on) { fused_vision_attention_ = on; }
  void set_padded_key_extent(bool on) { padded_key_extent_ = on; }
  // Joint attention scores in fp32 (FRT_TRAIN_ATTENTION_LOGITS=fp32): Q K^T stored unrounded and scaled in fp32 up to
  // the softmax, the rounding point of the host's fused attention kernels (SDPA); off (bf16, the default): the scores
  // rounded to bf16 and scaled in bf16, the rounding point of the host's eager attention. Probabilities, their
  // gradient and the score gradient are bf16 either way. A Tier-2 choice (docs/EQUIVALENCE.md).
  void set_fp32_attention_logits(bool on) { fp32_attention_logits_ = on; }
  // The joint attention by the kernel of stated arithmetic or by the library's products (FRT_TRAIN_JOINT_ATTENTION's
  // default), set before a step is prepared: a test reads the two arithmetics side by side in one process.
  void set_joint_attention_stated(bool on) { attention_stated_ = on; }
  bool aligned_key_pitch() const { return aligned_key_pitch_; }
  bool fp32_attention_logits() const { return fp32_attention_logits_; }
  bool fused_gate_up() const { return fused_gate_up_; }
  bool fused_temporal_attention() const { return fused_temporal_attention_; }
  bool fused_vision_attention() const { return fused_vision_attention_; }
  bool padded_key_extent() const { return padded_key_extent_; }
  static bool default_aligned_key_pitch();
  static bool default_fused_gate_up();
  static bool default_policy_fused();
  static bool default_fp32_attention_logits();
  static bool default_fused_temporal_attention();
  static bool default_fused_vision_attention();
  static bool default_padded_key_extent();
  static bool default_backward_keys_padded();
  static bool default_rope_phase_f64();
  static bool default_geglu_logistic();
  static bool default_gated_residual_one_rounding();
  static bool default_bias_after_rounding();
  static bool default_action_in_rounded();
  static bool default_layer_norm_tree();
  static bool default_rms_norm_tree();
  static bool default_ada_norm_tree();
  static bool default_patch_embed_bf16();
  static bool default_time_path_ordered();
  static bool default_action_tail_ordered();
  static bool default_joint_attention_stated();

  // Host part of a step: resets `state`, reads the token ids (synchronizes) and fills the inputs derived on the host (time
  // embeddings, text-embedding backward indices and, with `tables`, attention masks and RoPE tables) through queued
  // uploads. Its tensors are the step's first arena allocations, so they land at the same addresses whenever the arena is
  // at the same mark. After it, forward() and backward() only queue device work, as graph capture requires.
  void prepare(const StepInputs& in, StepState& state, bool tables = true);
  // Mean of a finished forward's loss elements (reads them to the host).
  double loss_mean(const StepState& state) const;

  // Training forward; prepares `state` itself unless prepare() already ran (and then fills the masks and RoPE tables while
  // the towers run). Saved tensors live in the arena until the caller releases it.
  StepOutputs forward(const StepInputs& in, StepState& state, const CaptureFn& capture = {}, const ForwardHooks& hooks = {});
  // Writes d(mean loss)/d(param) into `grads` (each parameter's dtype, in the weights' gradient layout): every in-graph
  // gradient is written by its first producer and accumulated by the others, so `grads` needs no zeroing between
  // steps (only its alignment padding, never written, must start zero: zero the buffer once after allocation).
  // `capture` receives activation gradients at the reference dump's boundaries:
  // grad.action_out_in.<b>, grad.joint.<l>.{prefix,suffix}_out, grad.prefix_embs, grad.suffix_embs.<b>,
  // grad.adarms_cond.<b>, grad.adarms_mod.<l>.{input,post}.<b>, grad.adarms_mod.final.<b>, grad.image_features.cam<c>.
  void backward(const StepInputs& in, const StepState& state, DeviceBuffer& grads, const CaptureFn& capture = {});
  // ---- the policy schedule (rollout) ----
  // The same forward on the inference schedule: the observation's prefix once (policy_prefix), then the velocity of
  // any number of (x, t) evaluations against its keys and values (policy_velocity). Every call is the training
  // forward's arithmetic on a subset of its rows: with Blas::set_invariant the velocity is, bit for bit, the action
  // head's output of the training forward at the same x and t, in a batch of any size and order.
  // Plain tower (one frame), no soft prompt, bf16 streams, the full text layout (dynamic text off).
  // policy_prefix allocates `policy`'s tensors first, so the caller's arena mark taken before it frees them.
  // `tables`: filled by the first call (from the host, as without them) and read by the later ones; the caller keeps
  // one per set of masks.
  void policy_prefix(const StepInputs& in, PolicyState& policy, PolicyTables* tables = nullptr);
  // The kept prefix from keys and values ([layer] at `layer_stride` bytes: bf16 [B, prefix + suffix, 256], the model's
  // column order) and the last layer's input (bf16 [B, hidden_rows, 2048], the prefix's first rows with every real
  // token, for the feature) another engine computed on this
  // layout, the masks' tables built here as policy_prefix builds them.
  void policy_prefix_given(int64_t batch, const void* keys, const void* values, int64_t layer_stride, const void* hidden, int64_t hidden_rows,
                           const std::vector<uint8_t>& lang_masks, const std::vector<uint8_t>& image_masks, PolicyState& policy);
  // v (f32 [B, S, A]) = the action head's output at x (f32 or bf16 [B, S, A]) and the per-sample times (host).
  // With `tape` the evaluation keeps what its backward needs, laid out as the training forward's state: backward(in,
  // *tape, grads) then gives the gradients of a loss on v (the policy objective's cotangent) without the prefix being
  // run again. That needs every prefix parameter frozen (policy_tape_ready); the tape's tensors stay in the arena
  // above the caller's mark, and it must be consumed before the next evaluation against the same `policy` (the
  // action rows of its keys and values are the tape's).
  void policy_velocity(PolicyState& policy, const DTensor& x, const std::vector<float>& times, const DTensor& v, StepState* tape = nullptr);
  // The same evaluation with the time embedding already on the device ([B, expert dim] in policy_time_dtype(), as
  // policy_time_embedding uploads it): it only queues device work, so a sampler can capture its steps as one graph.
  DType policy_time_dtype() const;
  void policy_time_embedding(const std::vector<float>& times, void* dst) const;
  // `shared` (no tape): the conditioning of this evaluation from a schedule's policy_conditions (its row `step`) instead
  // of computed here from time_embedding (which is then not read); the same bits where policy_shares_conditions.
  void policy_velocity(PolicyState& policy, const DTensor& x, const DTensor& time_embedding, const DTensor& v, StepState* tape = nullptr,
                       const PolicyConditions* shared = nullptr, int step = 0);
  // The rollout's form of the evaluation (policy_fused): the conditioning of the whole schedule computed once
  // (policy_conditions, from the time embeddings of every (evaluation, sample), [steps * B, expert dim]), then each
  // evaluation with the elementwise work between the action expert's products fused into one launch each. The
  // products are the calls above's and the fused kernels are bit-exact, so v is the same bits; there is no tape.
  // Under a GEMM choice that depends on the row count (not Blas::invariant) the conditions of several evaluations in
  // one call would not be the per-evaluation call's bits: policy_hoists says whether a schedule may share one call.
  bool policy_fused() const;
  bool policy_hoists() const;
  // Whether a schedule's conditions in one call are each evaluation's bits for the calls above too: the hoisting rule
  // of policy_hoists, or the time path's ordered linears (a row's sums depend on that row alone).
  bool policy_shares_conditions() const;
  // `shared`: every sample of an evaluation has the same time (the schedule's), so the conditioning may run once an
  // evaluation where the time path allows it (time_rows_shared).
  PolicyConditions policy_conditions(const DTensor& time_embedding, int steps, int64_t batch, bool shared = false);
  void policy_velocity(PolicyState& policy, const DTensor& x, const PolicyConditions& conditions, int step, const DTensor& v);
  // Whether nothing in the prefix trains (vision tower, projector, embeddings, every language-model layer): the forms
  // whose kept keys and values stay the model's across updates (the action expert alone, or adapters over it).
  bool policy_tape_ready() const;
  // One sample's prefix as a flat record (every layer's keys and values, the action tokens' mask, the rotary tables):
  // what a replay buffer keeps per observation so that an update never runs the prefix again.
  int64_t policy_record_bytes() const;
  // records: device [B, policy_record_bytes()]. export copies the kept prefix out; import builds `policy` from records
  // of any batch and order (its tensors allocated first, like policy_prefix).
  void policy_export(const PolicyState& policy, void* records) const;
  // `rows` (device int64 [batch]): records is then a store and the batch its records rows[0 .. batch - 1], one copy
  void policy_import(int64_t batch, const void* records, PolicyState& policy, const int64_t* rows = nullptr);

  // In-graph parameters the last backward found no producer for: their gradient was zeroed (a tied head stored as its
  // own tensor, for instance). Empty for the pi05 checkpoints the engine is validated on.
  const std::vector<std::string>& unproduced_gradients() const { return grads_unproduced_; }
  // Called by backward() as soon as every gradient of the parameters whose names start with `prefix` is final (each
  // joint layer's VLM and expert halves, each vision layer): a host overlaps their reduction with the rest of the
  // backward. Gradients outside these prefixes are final when backward() returns.
  using GradientsReadyFn = std::function<void(const std::string& prefix)>;
  void set_gradients_ready_hook(GradientsReadyFn hook) { gradients_ready_ = std::move(hook); }

 private:
  struct SiglipCache;
  struct ExpertBlockCache;
  struct JointCache;
  struct SavedActivations;

  const ModelWeights& weights_;
  Blas& blas_;
  Arena& arena_;
  Config config_;
  const Objective& objective_;
  int blocks_ = 1;
  bool f32_stream_ = false;  // the VLM's residual streams (SigLIP, language model) in fp32 (Profile::kF32MasterAutocast)
  bool aligned_key_pitch_ = default_aligned_key_pitch();
  DTensor st_causal_frames_;  // image history: the current step's causal mask over frames (StepState::causal_frames)
  bool fused_gate_up_ = default_fused_gate_up();
  bool fp32_attention_logits_ = default_fp32_attention_logits();
  bool fused_temporal_attention_ = default_fused_temporal_attention();  // image history: the frame attention as one kernel
  bool fused_vision_attention_ = default_fused_vision_attention();      // SigLIP attention as fused kernels on token-major rows
  bool padded_key_extent_ = default_padded_key_extent();  // joint attention GEMMs over the key pitch (zero padding keys), not K_A
  bool backward_keys_padded_ = default_backward_keys_padded();  // the VLM rows' attention backward products over keys padded to the pitch
  bool rope_phase_f64_ = default_rope_phase_f64();        // the rotary tables from a float64 phase (FRT_TRAIN_ROPE_TABLES=f64)
  bool geglu_logistic_ = default_geglu_logistic();        // GeGLU in the logistic form, one rounding (FRT_TRAIN_GEGLU=logistic)
  bool gated_residual_one_rounding_ = default_gated_residual_one_rounding();  // bf16(x + y * gate), one rounding (FRT_TRAIN_GATED_RESIDUAL=one)
  bool bias_after_rounding_ = default_bias_after_rounding();  // SigLIP's and the projector's biases after the product's rounding (FRT_TRAIN_LINEAR_BIAS=rounded)
  bool action_in_rounded_ = default_action_in_rounded();  // the action projection: product, rounding, bias, rounding (FRT_TRAIN_ACTION_IN=rounded)
  bool layer_norm_tree_ = default_layer_norm_tree();  // SigLIP's LayerNorm in the tree form (FRT_TRAIN_LAYER_NORM=tree)
  bool rms_norm_tree_ = default_rms_norm_tree();      // the language model's RMS norm in the tree form (FRT_TRAIN_RMS_NORM=tree)
  bool ada_norm_tree_ = default_ada_norm_tree();      // the action expert's adaptive norm in the tree form (FRT_TRAIN_ADA_NORM=tree)
  bool patch_embed_bf16_ = default_patch_embed_bf16();  // the patch embedding as a bf16 product (FRT_TRAIN_PATCH_EMBED=bf16)
  bool time_path_ordered_ = default_time_path_ordered();      // the time path's linears as ordered chains (FRT_TRAIN_TIME_PATH=ordered)
  bool action_tail_ordered_ = default_action_tail_ordered();  // the action head as an ordered chain (FRT_TRAIN_ACTION_TAIL=ordered)
  bool attention_stated_ = default_joint_attention_stated();  // the joint attention by the kernel of stated arithmetic (FRT_TRAIN_JOINT_ATTENTION=stated)
  // The stated attention of `rows` query rows a sample (heads included) over the sample's first counts[b] keys of k and
  // v (compact, kv_group elements a sample); q and out q_group elements a sample. With p32 (fp32 [B, rows, probs pitch])
  // also the probabilities in the step's key layout: a prefix column holds the compact key of its rank (int32 [B,
  // prefix], kernels::compact_keys_u8's), the `tail` keys behind counts[b] the columns from the prefix length on; probs
  // (bf16 [B, rows, key pitch], optional) their rounding. A sample's rows land at rows dst_row0 .. of its dst_rows in
  // p32 and probs (0: the rows are the tensors').
  void attention_stated(const void* q, const void* k, const void* v, void* out, const DTensor& counts, int64_t batch, int64_t rows, int64_t q_group,
                        int64_t kv_group, const DTensor* p32 = nullptr, const DTensor* probs = nullptr, int64_t tail = 0, int64_t dst_rows = 0,
                        int64_t dst_row0 = 0, const DTensor* rank = nullptr);
  // The stated attention of one group of the joint layout's query rows (the training forward's and the backward's):
  // group 0 the prefix rows over the sample's valid prefix keys; 1 block A's action rows, 2 block B's, over those keys
  // and the block's own. A sample's keys are gathered compact (its valid prefix rows in their order, then the block's
  // rows); every query row is computed in place. q_rot [B, J, heads, 256], k_rot and v_all [B, J, 256], out [B, J,
  // width] (the group's rows are written). p32, probs, dst_rows, dst_row0 as attention_stated's.
  void joint_attention_stated(const StepState& st, const DTensor& q_rot, const DTensor& k_rot, const DTensor& v_all, const DTensor& out, int group,
                              const DTensor* p32 = nullptr, const DTensor* probs = nullptr, int64_t dst_rows = 0, int64_t dst_row0 = 0);
  // The bf16 norms in the step's form, with the statistics the backward reads (the kernels' signatures).
  void layer_norm_rows(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                       int64_t rows, int64_t dim);
  void rms_norm_rows(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim);
  // after_projection: the norm that reads the action projection's output (the first of an evaluation)
  void ada_norm_rows(const uint16_t* x, float* inv, const DTensor& modulation, uint16_t* out, uint16_t* gate_out, int64_t batch, int64_t len,
                     int64_t dim, bool after_projection);
  void row_inv_rms_expert(const uint16_t* x, float* inv, int64_t rows, int64_t dim, bool after_projection);
  // The action projection of x (in the layer's dtype) into the expert's bf16 stream, in the step's form.
  DTensor action_in(const DTensor& x);
  // The projection's operand: x in the layer's dtype; in the rounded form of an fp32 layer, x rounded to bf16 (the
  // value the product reads and the backward's weight gradient takes).
  DTensor action_operand(const DTensor& x);
  // An fp32 linear whose inner sum has a stated order (kernels::linear_ordered_f32, `lanes` lanes); x fp32 or bf16.
  void linear_ordered_into(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& y, int lanes);
  DTensor linear_ordered(const DTensor& x, const std::string& prefix, bool has_bias, int64_t out_features, int lanes);
  // A linear of the time path with its bias, and the action head over the final norm's bf16 rows, in the step's form.
  DTensor time_linear(const DTensor& x, const std::string& prefix, int64_t out_features);
  // time_linear of several layers over the same x: the ordered ones in one launch where linear_ordered_list_fits.
  std::vector<DTensor> time_linears(const DTensor& x, const std::vector<std::string>& prefixes, int64_t out_features);
  // The adaptive norms' dense layers in the conditions' order: each layer's input and post-attention norm, then the final.
  std::vector<std::string> modulation_prefixes() const;
  void action_head(const DTensor& normed, const DTensor& pi);
  // A bf16 linear with its bias: in the product's epilogue, or (bias_late) added to the product rounded to bf16.
  DTensor linear_bias(const DTensor& x, const std::string& prefix, int64_t out_features, bool bias_late);
  const uint16_t* bias_bf16(const std::string& prefix) const;  // the bias of a linear that computes in bf16
  // The action expert's gated residual in the step's form (kernels::gated_residual_bf16's signature).
  void gated_residual(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch, int64_t len, int64_t dim);
  // GeGLU and its backward in the step's form: the kernels' packed and strided-row signatures.
  void geglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n);
  void geglu_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, uint16_t* out, int64_t out_stride, int64_t rows, int64_t width);
  void geglu_backward(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate, int64_t n);
  void geglu_backward_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                           uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows, int64_t width);
  // The backward writing the forward's product too (prod with its own stride), in one pass.
  void geglu_backward_with_product_rows(const uint16_t* gate, const uint16_t* up, int64_t in_stride, const uint16_t* grad_out, int64_t grad_out_stride,
                                        uint16_t* prod, int64_t prod_stride, uint16_t* grad_up, uint16_t* grad_gate, int64_t grad_stride, int64_t rows,
                                        int64_t width);
  uint16_t* grads_ = nullptr;
  std::unordered_set<std::string> grads_written_;  // stored names of the parameters whose gradient this backward has written
  std::vector<std::string> grads_unproduced_;      // in-graph parameters no producer wrote this step (their gradient is zeroed)
  GradientsReadyFn gradients_ready_;
  // Marks a parameter's gradient as written (by its stored name, so aliases and the "model." prefix resolve to one
  // entry) and tells whether it already was: then the producer accumulates.
  bool touch(const std::string& name) { return !grads_written_.insert(weights_.get(name).name).second; }
  bool ln_touch(const std::string& weight, const std::string& bias);
  size_t activation_budget_ = 0;
  size_t auto_budget_bytes_ = 0;    // kAutoBudget: the budget measured for auto_budget_batch_
  int64_t auto_budget_batch_ = -1;
  bool calibrating_budget_ = false;  // this step measures the recompute-everything high-water mark
  bool dynamic_text_ = false;
  int64_t text_bucket_ = 1;
  int64_t text_len_ = 0;  // set by prepare()

  // Page-locked staging for the step's uploads, grow-only. Uploads are queued copies that read these buffers when the
  // device gets to them, so each slot is written once per step.
  enum StagingSlot {
    kStageMaskA, kStageMaskB, kStageCos, kStageSin, kStageUnique, kStageOffsets, kStageOrder, kStageCount, kStageTokens, kStageTime,
    kStageSoftIds, kStageSoftUnique, kStageSoftOffsets, kStageSoftOrder, kStageSoftCount, kStageMaskS,
    kStageTimeEmbed0, kStageSlots = kStageTimeEmbed0 + 8  // one time-embedding slot per block
  };
  std::array<PinnedBuffer, kStageSlots> staging_;
  void* staging(int slot, size_t nbytes);
  void upload_tables(const StepInputs& in, StepState& state);

  DTensor alloc(DType dtype, std::vector<int64_t> shape);
  DTensor zeros(DType dtype, std::vector<int64_t> shape);
  DTensor copy_of(const DTensor& src);
  // The prefix embeddings ([B, P, 2048] in the VLM stream's dtype): the SigLIP tower over the three cameras as one
  // batch, the projector, the text (and soft prompt) embeddings. `plan` / `saved` keep tower layers for a backward;
  // without `for_backward` nothing of the tower is kept (the policy schedule).
  DTensor embed_prefix(const StepInputs& in, StepState& state, const ActivationPlan* plan, SavedActivations* saved, bool for_backward,
                       const CaptureFn& capture, const ForwardHooks& hooks);
  // The policy schedule's layer halves: the language model's half over the prefix rows (keys and values into
  // `policy`), and the action expert's half over the action rows against them.
  // `valid` ([batch, rows] bytes): the rows that hold a token; the others' keys and values are stored as zeros
  void policy_vlm_layer(const DTensor& prefix_in, DTensor& prefix_out, int64_t layer, const DTensor& mask_p, const DTensor& cos_p,
                        const DTensor& sin_p, PolicyState& policy, const DTensor* valid = nullptr);
  void policy_expert_layer(const DTensor& suffix_in, DTensor& suffix_out, int64_t layer, const DTensor& mod_in, const DTensor& mod2, PolicyState& policy,
                           JointCache* keep = nullptr);
  // The time path over an evaluation's distinct times: with the ordered time path a row's result depends on that row
  // alone, so the conditioning of the distinct times, its rows then placed where the samples are (spread_rows: by
  // `index`, device [rows], or `repeat` copies of each row in turn), is the per-sample call's bits; a schedule's samples
  // share their time, an update's transitions come from a few of the schedule's steps.
  bool time_rows_shared() const;  // the ordered time path with no adapter on its linears
  DTensor spread_rows(const DTensor& distinct, const int64_t* index, int64_t repeat, int64_t rows);
  void policy_velocity_rows(PolicyState& policy, const DTensor& x, const DTensor& time_embedding, const DTensor& distinct, const int64_t* index,
                            const DTensor& v, StepState* tape, const PolicyConditions* shared, int step);
  void policy_allocate(int64_t batch, PolicyState& policy, bool zero_keys = true);  // the state's tensors (keys and values zeroed)
  void policy_compact_keys(PolicyState& policy);
  void policy_host_tables(const std::vector<uint8_t>& lang_masks, const std::vector<uint8_t>& image_masks, int64_t batch, int64_t rows,
                          std::vector<uint8_t>& host_p, std::vector<uint8_t>& host_s, std::vector<uint8_t>& host_valid,
                          std::vector<uint16_t>& cos_host, std::vector<uint16_t>& sin_host);  // with the stated attention: the compact keys from the action tokens' mask
  bool policy_fused_ = default_policy_fused();  // rollouts through the fused boundaries (FRT_TRAIN_POLICY_FUSED=0: the unfused calls)
  std::vector<uint16_t> policy_rope_cos_, policy_rope_sin_;  // host: the rotary table row of every position from -1 [positions + 1, 256]
  void* param(const std::string& name) const;
  uint16_t* grad(const std::string& name) const;
  DTensor param_tensor(const std::string& name) const;  // with the parameter's shape and dtype
  DTensor grad_tensor(const std::string& name) const;
  // The gradient slot of a parameter the backward writes unconditionally (norm weights and biases), or arena scratch of
  // its shape when the parameter is frozen (the gradient is computed and dropped).
  DTensor grad_slot(const std::string& name);

  // ---- partial-parameter forms ----
  // A PEFT LoRA pair over a linear: y = base(x) + B(A(x_f32)) * scaling in fp32, rounded to the base output's dtype;
  // keyed by the linear's stored weight name. The base weight is frozen (PEFT) unless the host says otherwise.
  struct Lora {
    std::string a, b;  // "<linear>.lora_A.weight" [r, in], "<linear>.lora_B.weight" [out, r]
  };
  std::unordered_map<std::string, Lora> lora_;
  const Lora* lora(const std::string& weight_name) const {
    const auto it = lora_.find(weight_name);
    return it == lora_.end() ? nullptr : &it->second;
  }
  void lora_forward(const DTensor& x, const Lora& l, const DTensor& y);
  // dA, dB (+)= their gradients; the pair's input gradient joins dx (bf16: through the host's cast, rounded, then summed)
  void lora_backward(const DTensor& x, const Lora& l, const DTensor& dy, DTensor* dx);
  // What the frozen parameters leave out of the backward, derived from ParamView::in_graph at construction: the
  // gradient of a frozen parameter is never formed, and a region whose parameters and inputs are all frozen is not
  // walked (its activation gradients reach nothing). Gradients of the trainable parameters are the full step's.
  bool tower_backward_ = true;          // some vision-tower parameter trains
  int64_t tower_backward_from_ = 0;     // the lowest tower layer with a trainable parameter (nothing below it is walked)
  bool tower_embed_backward_ = true;    // the patch / position embeddings train
  bool projector_backward_ = true;      // the projector trains (its weight gradient; the tower below it may still be frozen)
  bool prefix_grad_ = true;             // the prefix embeddings' gradient reaches something trainable
  std::vector<bool> vlm_backward_;      // [joint layer] the VLM half's backward runs: its parameters or something below it train
  bool restricted_attention_ = false;   // some joint layer runs the attention backward over the action tokens' rows only
  // The tensor in `dtype`: itself when it already is, else a cast copy (the host's bf16 <-> f32 cast points).
  DTensor as_dtype(const DTensor& t, DType dtype);
  // Linear layers run in their weights' dtype; x (and y) must be in it.
  // The dtype a linear named `prefix` computes and writes in: bf16 when its weights carry a bf16 shadow (autocast), else
  // the weights' dtype; operand_ptr gives the pointer a GEMM reads (the shadow when there is one).
  DType compute_dtype(const std::string& prefix) const;
  const void* operand_ptr(const std::string& name) const;
  void linear_into(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& y, int64_t in_features = 0);
  DTensor linear(const DTensor& x, const std::string& prefix, bool has_bias, int64_t out_features, int64_t in_features = 0);
  // Accumulates weight/bias grads; writes (or accumulates into) dx when non-null.
  void linear_backward(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& dy, DTensor* dx,
                       bool accumulate_dx, int64_t in_features = 0);
  // The input gradient of a linear whose input was cast from an fp32 stream: the bf16 gradient is widened and added
  // into (or written to) the fp32 `dx`.
  // The backward of an adaptive-norm dense layer (prefix) of block blk: dW, db, and d_cond accumulated in the conditions'
  // dtype (through the cast when the layer computes in bf16 from fp32 conditions).
  void dense_backward(const StepState& st, int blk, const std::string& prefix, const DTensor& d_mod, std::vector<DTensor>& d_cond);
  void linear_backward_f32_input(const DTensor& x, const std::string& prefix, bool has_bias, const DTensor& dy, const DTensor& dx,
                                 bool accumulate_dx, int64_t in_features = 0);
  DTensor gather_block(const DTensor& suffix, int block);

  // outputs = false (the backward's recompute) fills only the cache and skips work whose sole consumer is the layer
  // output (SigLIP fc2, the whole VLM MLP, the final residuals); the output tensors are not touched. The joint layer's
  // attention probabilities and VLM MLP activations are never cached: the backward recomputes them with the same calls
  // as the forward (attention over all samples at once with one suffix block, else per sample; the MLP per chunk of
  // samples), keeping activation memory per layer small.
  // lean (forward only): the kept cache leaves out what the backward rebuilds elementwise (softmax probabilities from
  // the logits, the GELU output from its input).
  // batch = the tower rows of this layer (3 * B, or 3 * B * frames while the layer sees every frame of the history).
  void siglip_layer(const DTensor& h_in, DTensor& h_out, int64_t batch, int64_t layer, SiglipCache& cache, bool outputs = true,
                    bool lean = false);
  void siglip_layer_backward(const DTensor& h_in, const SiglipCache& cache, int64_t batch, int64_t layer, const DTensor& d_out,
                             DTensor& d_in);
  // Image history: the causal attention over the frames of each token position (layer_norm1 and the layer's attention
  // weights), its output (the spatial attention's input) into cache.t_out; `sequences` = 3 * B, `frames` per sequence.
  void siglip_temporal(const DTensor& h_in, int64_t sequences, int64_t frames, int64_t layer, SiglipCache& cache, bool lean);
  void temporal_attention_backward_split(const SiglipCache& c, int64_t S, int64_t F, int64_t Q, float scale, const DTensor& d_attn, DTensor& d_q,
                                         DTensor& d_k, DTensor& d_v);
  void siglip_temporal_backward(const DTensor& h_in, const SiglipCache& cache, int64_t sequences, int64_t frames, int64_t layer,
                                const DTensor& d_out, DTensor& d_in);
  int64_t frames() const { return config_.image_frames; }
  // the first tower layer that sees the current frame only (the host's drop_past_after; 0 = two thirds of the depth)
  int64_t vision_drop_layer() const { return config_.mem_drop_after > 0 ? config_.mem_drop_after : arch::kVisionLayers * 2 / 3; }
  int64_t vision_frames_at(int64_t layer) const { return frames() > 1 && layer < vision_drop_layer() ? frames() : 1; }
  bool temporal_layer(int64_t layer) const { return vision_frames_at(layer) > 1 && (layer + 1) % config_.mem_attention_every == 0; }
  // Block B's keys and values for every sample ([B, K_A, HD] each): the prefix rows, then the block's own rows.
  void gather_block_b_kv(const JointCache& cache, const DTensor& k_b, const DTensor& v_b, int64_t rows);  // rows: scratch rows per sample (>= K_A)
  void joint_layer(const DTensor& prefix_in, const DTensor& suffix_in, DTensor& prefix_out, DTensor& suffix_out, int64_t layer,
                   const StepState& state, JointCache& cache, bool outputs = true, bool save = false, bool save_mlp = false,
                   bool save_logits = true);
  void joint_layer_backward(const DTensor& prefix_in, const DTensor& suffix_in, const JointCache& cache, int64_t layer,
                            const StepState& state, DTensor& d_prefix, DTensor& d_suffix, std::vector<DTensor>& d_cond,
                            const CaptureFn& capture = {});
};

// Forward-only entry point (forward parity gates); runs the training forward and discards the saved state.
class Forward {
 public:
  Forward(const ModelWeights& weights, Blas& blas, Arena& arena, const Config& config, const Objective& objective)
      : step_(weights, blas, arena, config, objective) {}

  StepOutputs run(const StepInputs& inputs, const CaptureFn& capture = {}, const ForwardHooks& hooks = {});

 private:
  Step step_;
};

}  // namespace pi05
}  // namespace flashrt_train
