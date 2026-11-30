// FlashRT-Train C ABI: one training step of a model from a host that owns the data pipeline and the tensors.
//
// The host loads a checkpoint into a trainer, then feeds every step's inputs as device pointers (its own framework's
// tensors) and host-side masks and times, and gets the loss and the clip statistics back. Parameters, gradients and
// optimizer states live in the trainer's device buffers; the host reads or writes them by parameter (checkpointing).
//
// Every function returns 0 on success or a nonzero code; frt_last_error() describes the last failure on this thread.
// Device work runs on the trainer's device (frt_trainer_config::device; every call makes it the current device) and its
// compute stream; a step synchronizes the device before it returns unless a stream was given with
// frt_trainer_set_stream (then the host synchronizes or orders its own work on that stream).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FRT_TRAIN_ABI_VERSION 22

typedef struct frt_trainer frt_trainer;

/* Element dtypes of the pointers the host hands over. */
enum frt_dtype { FRT_BF16 = 0, FRT_F32 = 1, FRT_I64 = 2 };

typedef struct frt_trainer_config {
  const char* model_path;      /* safetensors checkpoint */
  const char* profile;         /* precision profile: "openpi_bf16" | "all_bf16" | "f32_autocast" | "openpi_jax" */
  const char* objective;       /* registered objective name ("flow_matching", or one a private build registers) */
  const char* adamw;           /* "foreach" | "fused_bf16" | "fused_fp32_master": the host optimizer's implementation (its rounding) */
  int64_t text_tokens;         /* tokenized prompt length the host pads to */
  int64_t suffix_len;          /* action horizon: tokens per suffix block */
  double beta1, beta2, eps, weight_decay, max_grad_norm; /* max_grad_norm <= 0: no clipping */
  size_t arena_bytes;          /* activation arena; 0 = free device memory minus arena_margin_bytes */
  size_t arena_margin_bytes;   /* with arena_bytes 0: memory left to the host (default 1 GiB when 0) */
  size_t activation_budget;    /* bytes of activations kept for the backward; (size_t)-2 (default): automatic, the first step
                                  at a batch size recomputes everything and measures what the arena has to spare;
                                  (size_t)-1 keeps everything, 0 recomputes all */
  int dynamic_text;            /* 1: cut the text columns no sample uses (another accumulation order; see Step) */
  int64_t text_bucket;         /* with dynamic_text: round the kept length up to a multiple */
  int optimizer;               /* 1: allocate AdamW states and let frt_trainer_step update; 0: forward + backward only */
  int device;                  /* CUDA device ordinal the trainer lives on; -1 = the calling thread's current device */
  int shard_optimizer;         /* 1 (default): with a communicator, each rank holds and updates 1/world of the optimizer
                                  states and the updated parameters are broadcast (ZeRO stages 1-2); 0: replicated */
  /* Tier-2 choices (another accumulation order, gated; docs/EQUIVALENCE.md). NULL: the environment variable of the same
     name (FRT_TRAIN_GEMM_ALGO, FRT_TRAIN_MLP_GATE_UP, FRT_TRAIN_KEY_PITCH), else the default named first. */
  const char* gemm_algo;       /* "heuristic" | "autotune" | "invariant": cuBLASLt's first choice per call shape; its timed
                                  choice per shape; or one algorithm per operator whatever the call's row count, so a
                                  sample's result does not depend on the batch it is computed in (rollouts and on-policy
                                  updates on the same bits) */
  const char* mlp_gate_up;     /* "fused" | "split" */
  const char* key_pitch;       /* "aligned" | "packed" */
  int64_t soft_prompt_tokens;  /* learned prompt tokens appended after the text (model.soft_prompt_embeddings rows of the
                                  sample's dataset id); 0 (default): none, the parameter stays out of the graph */
  int64_t image_frames;        /* image history (MEM space-time SigLIP): frames per camera, oldest to current; images are then
                                  [batch, image_frames, 3, 224, 224]. 1 (default): the plain tower */
  int64_t mem_attention_every; /* image history: a causal attention over the frames every this many tower layers (default 4) */
  int64_t mem_drop_after;      /* image history: tower layer after which only the current frame continues (0, default: two
                                  thirds of the depth, 18) */
  const char* attention_logits; /* "bf16" | "fp32": the joint attention's scores rounded to bf16 before the softmax (the
                                  host's eager attention) or kept in fp32 (its fused SDPA kernels). A Tier-2 choice;
                                  NULL: FRT_TRAIN_ATTENTION_LOGITS, else bf16 */
  /* Partial-parameter forms. The step computes no gradient and keeps no optimizer state for a frozen parameter, and
     leaves out every part of the backward that only frozen parameters would need (a frozen vision tower: no tower
     backward; a frozen PaliGemma: no VLM backward, the attention backward over the action tokens' rows only). */
  const char* frozen;          /* comma-separated name fragments; a parameter whose name contains one is frozen (the host's
                                  requires_grad=False sets: "vision_tower", "paligemma." ...); NULL: none */
  const char* adapter;         /* a PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors): its low-rank
                                  pairs become trainable fp32 parameters "<linear>.lora_A.weight" / "<linear>.lora_B.weight" and
                                  every base parameter is frozen, as PEFT does; NULL: none */
  int64_t gemm_reference_width; /* with gemm_algo "invariant": the width, in samples, whose algorithms every width runs. A
                                  linear over r rows per sample runs the algorithm cuBLASLt picks for r times this many
                                  rows; that width costs nothing over the heuristic and the others pay for running its
                                  choice. 0: one fixed row count for every operator. -1 (default):
                                  FRT_TRAIN_GEMM_REFERENCE_WIDTH, else 8 */
  int64_t cameras;             /* camera slots the model runs, the first of the architecture's three: 3 (default), or fewer
                                  for a robot without the trailing ones. They are then not computed at all (no tower
                                  rows, no prefix tokens) where a masked camera is computed and ignored: the same
                                  function, another accumulation order in the attention (Tier 2). images[] beyond the
                                  count are not read and image_masks is [B, cameras] */
} frt_trainer_config;

/* Fills every field with its default (no checkpoint, flow_matching, openpi_bf16, foreach, openpi hyper-parameters). */
void frt_trainer_config_default(frt_trainer_config* config);

typedef struct frt_step_inputs {
  int64_t batch;
  const void* images[3];      /* device bf16 [B, 3, 224, 224], mapped to [-1, 1] */
  const int64_t* lang_tokens; /* device [B, text_tokens] */
  const uint8_t* lang_masks;  /* HOST [B, text_tokens], 1 = valid token */
  const void* actions;        /* device [B, suffix_len, A] in actions_dtype (what the host feeds its forward) */
  int actions_dtype;          /* FRT_BF16 or FRT_F32 */
  const float* noise;         /* device f32 [B, suffix_len, A] */
  const float* time;          /* HOST f32 [B] flow-matching times, or NULL for objectives that fix their times */
  const void* loss_mask;      /* device [B, suffix_len, A] per-element loss weights (the host's padding mask) in loss_mask_dtype, or NULL:
                                 with it the loss is sum(loss * w) / max(bf16(sum(w)), 1) as the host forms it from a bf16 mask */
  int loss_mask_dtype;        /* FRT_BF16 or FRT_F32 */
  const int64_t* dataset_id;  /* HOST [B] dataset id per sample (soft prompt), or NULL without a soft prompt */
  const uint8_t* image_masks; /* HOST [B, cameras], 1 = the camera is present (the host's image_masks); NULL: all present */
} frt_step_inputs;

typedef struct frt_step_result {
  double loss_mean;
  float grad_total_norm;   /* as the host's clip reports it (only with the optimizer) */
  float clip_coefficient;  /* min(max_grad_norm / (total + 1e-6), 1) (only with the optimizer) */
  int64_t optimizer_steps; /* steps taken so far */
} frt_step_result;

typedef struct frt_param_info {
  const char* name;      /* owned by the trainer */
  int dtype;             /* frt_dtype of the device values */
  int ndim;
  int64_t shape[8];
  int64_t numel;
  void* data;            /* device pointer to the parameter */
  void* grad;            /* device pointer to its gradient (same dtype), NULL for a parameter outside the training graph (frozen,
                            or one the step never reaches) */
  void* exp_avg;         /* AdamW first moment (NULL without the optimizer or outside the graph) */
  void* exp_avg_sq;      /* AdamW second moment */
  int state_dtype;       /* frt_dtype of the moments: the parameter's, or FRT_F32 under "fused_fp32_master" */
  void* master;          /* fp32 master copy of the parameter ("fused_fp32_master" only), else NULL */
} frt_param_info;

int frt_trainer_create(const frt_trainer_config* config, frt_trainer** out);
void frt_trainer_destroy(frt_trainer* trainer);
const char* frt_last_error(void);
int frt_abi_version(void);

/* Device work on this CUDA stream (cudaStream_t) instead of the trainer's own; NULL restores the default. The host owns
   the ordering: the inputs must be ready on that stream and the outputs are ready on it when the step returns. */
int frt_trainer_set_stream(frt_trainer* trainer, void* cuda_stream);

/* Forward, backward and (with the optimizer) clip and AdamW at learning rate `lr`. Gradients of the step are left in
   the gradient buffers (frt_param_info::grad). */
int frt_trainer_step(frt_trainer* trainer, const frt_step_inputs* inputs, double lr, frt_step_result* result);

/* Forward and backward only (gradients left in the buffers), whatever the optimizer setting. */
int frt_trainer_forward_backward(frt_trainer* trainer, const frt_step_inputs* inputs, frt_step_result* result);

/* Clip and AdamW on the gradients of the last forward_backward, or on the accumulated ones (requires the optimizer).
   In a group with a sharded optimizer the updated parameters are gathered from their owners before it returns. */
int frt_trainer_optimizer_step(frt_trainer* trainer, double lr, frt_step_result* result);

/* Gradient accumulation (off at creation). While on, every backward (frt_trainer_forward_backward, frt_policy_backward)
   adds its gradients to a running sum, parameter by parameter in the gradient's dtype: the host's `.grad = new` on the
   first backward after frt_trainer_zero_gradients and `.grad += new` on the following ones. The optimizer step and
   frt_trainer_read_grad then use the sum, and the step leaves it in place, as the host's optimizer does. The host
   scales its loss by the number of backwards it averages. frt_trainer_step refuses while it is on. Turning it off
   drops the sum.
   In a group (frt_trainer_set_comm, more than one rank) the backwards are not reduced one by one: every rank
   accumulates its own, any number of them, of any batch, none included, and frt_trainer_optimizer_step, called on
   every rank, reduces the sums once (each divided by the world size, then summed over the ranks) before it clips and
   updates. The sum is then the group's, and frt_trainer_zero_gradients must come before the next backward. A host
   whose ranks hold different shares of one batch scales each rank's loss by world / (the whole batch). */
int frt_trainer_set_gradient_accumulation(frt_trainer* trainer, int on);
/* Empties the running sum: the next backward starts a new one (the host's optimizer.zero_grad()). */
int frt_trainer_zero_gradients(frt_trainer* trainer);

/* The synchronized profile, for a host that drives the engine call by call. It is on when FRT_TRAIN_SYNC_PROFILE is set
   in the environment as the library first asks (frt_profile_enabled: 1 or 0); then every range and leaf operation
   synchronizes the device at entry and exit and accumulates wall time, process-wide, and the engine's timings are no
   longer those of a normal run. frt_profile_reset empties the tables; frt_profile_report prints them to stdout,
   ranges and operations apart, each sorted by time, every figure divided by `per` (decisions, optimizer steps). */
int frt_profile_enabled(void);
void frt_profile_reset(void);
void frt_profile_report(double per);

/* In-graph parameters whose gradient the last backward found no producer for (zeroed), newline-separated; "" if none. */
const char* frt_trainer_unproduced_gradients(frt_trainer* trainer);

int64_t frt_trainer_param_count(const frt_trainer* trainer);
int frt_trainer_param_info(const frt_trainer* trainer, int64_t index, frt_param_info* out);
/* Index of a parameter by name (checkpoint aliases and the "model." prefix resolve), -1 if absent. */
int64_t frt_trainer_param_index(const frt_trainer* trainer, const char* name);
/* Device-to-device copies of a parameter's values (checkpointing); `nbytes` must equal the parameter's size. After
   writing parameters of a profile with bf16 shadows, the shadows are refreshed. */
int frt_trainer_read_param(const frt_trainer* trainer, int64_t index, void* dst_device, size_t nbytes);
int frt_trainer_write_param(frt_trainer* trainer, int64_t index, const void* src_device, size_t nbytes);
/* Bytes [offset, offset + nbytes) of a parameter to `dst` / from `src`, which may be device memory or host memory
   (page-locked or not): a checkpoint streams through a small host buffer instead of a device copy of its largest
   parameter. Between steps; the copy is complete when the call returns. The write that ends at the parameter's last
   byte refreshes its bf16 shadow, if it has one; like frt_trainer_write_param it leaves the optimizer's state alone. */
int frt_trainer_read_param_bytes(const frt_trainer* trainer, int64_t index, uint64_t offset, void* dst, uint64_t nbytes);
int frt_trainer_write_param_bytes(frt_trainer* trainer, int64_t index, uint64_t offset, const void* src, uint64_t nbytes);

/* The optimizer's state, for a checkpoint that resumes exactly. Per trained parameter, three states: FRT_STATE_EXP_AVG and
   FRT_STATE_EXP_AVG_SQ (AdamW's moments, in the parameter's dtype, or fp32 under adamw "fused_fp32_master"), and
   FRT_STATE_MASTER (the fp32 master copy the stored parameter is the rounding of; "fused_fp32_master" only).
   frt_trainer_state_bytes is a state's size, 0 where it does not exist (a parameter out of the graph or frozen, no
   optimizer, no master). The state is addressed by parameter and byte, the same on every rank and for any number of
   ranks; what differs is which bytes a trainer holds. frt_trainer_state_range gives them, [*begin, *end) of each of the
   parameter's states: all of them on one device or with a replicated optimizer; once frt_trainer_set_comm has sharded
   the optimizer, this rank's slice (the ranks' slices partition the state; a slice may be empty). Reads and writes
   take a range inside the held bytes, to or from device or host memory, between steps, complete on return.
   A resume builds the trainer as the saving run did, joins the group, then writes the parameters, the held bytes of
   every state and the step count (the next step's bias correction follows from it); given the same inputs it then
   takes the saving run's steps bit for bit. Because the addressing does not depend on the ranks, states saved by one
   group can be restored into a group of another size, each rank writing the bytes it holds from whichever file has them.
   frt_trainer_reset_optimizer_state is a new optimizer over the parameters as they are (zero moments, step count 0,
   masters widened from the parameters): after writing parameters alone, a warm start from them. */
enum frt_state { FRT_STATE_EXP_AVG = 0, FRT_STATE_EXP_AVG_SQ = 1, FRT_STATE_MASTER = 2 };
size_t frt_trainer_state_bytes(const frt_trainer* trainer, int64_t index, int which);
int frt_trainer_state_range(const frt_trainer* trainer, int64_t index, uint64_t* begin, uint64_t* end);
int frt_trainer_read_state(const frt_trainer* trainer, int64_t index, int which, uint64_t offset, void* dst, uint64_t nbytes);
int frt_trainer_write_state(frt_trainer* trainer, int64_t index, int which, uint64_t offset, const void* src, uint64_t nbytes);
int64_t frt_trainer_optimizer_steps(const frt_trainer* trainer);
int frt_trainer_set_optimizer_steps(frt_trainer* trainer, int64_t steps);
int frt_trainer_reset_optimizer_state(frt_trainer* trainer);

/* Device-to-device copy of a parameter's gradient from the last backward (its dtype), for gates and inspection. */
int frt_trainer_read_grad(const frt_trainer* trainer, int64_t index, void* dst_device, size_t nbytes);

/* Data parallelism: every rank holds the whole model and its own optimizer; after each backward the ranks' gradients
   are averaged the way DeepSpeed does it (each rank's bf16 gradient divided by the world size, then summed in bf16),
   so every rank takes the same step. Rank 0 makes the communicator id (frt_comm_unique_id_size bytes) and the host
   delivers it to every rank before frt_trainer_set_comm. 0 bytes: this build has no NCCL. */
size_t frt_comm_unique_id_size(void);
int frt_comm_unique_id(void* out);
int frt_trainer_set_comm(frt_trainer* trainer, int world, int rank, const void* unique_id);
int frt_trainer_comm_world(const frt_trainer* trainer);  /* 1 without a communicator */
int frt_trainer_comm_rank(const frt_trainer* trainer);   /* 0 without a communicator */

/* ---- The policy: rollouts and on-policy updates on one arithmetic ----
   The same forward on the inference schedule. frt_policy_prefix runs an observation's prefix through the vision tower
   and the language model once and keeps every layer's keys and values; frt_policy_velocity evaluates the action
   expert at any (x, t) against them; frt_policy_sample integrates a rollout. With gemm_algo "invariant" a sample's
   velocity is the same bits at any batch width and order, and the same bits the training forward computes for it:
   a trainer that recomputes a rolled-out transition gets the rollout's number. */
typedef struct frt_policy_observation {
  int64_t batch;
  const void* images[3];      /* device bf16 [B, 3, 224, 224], mapped to [-1, 1] */
  const int64_t* lang_tokens; /* device [B, text_tokens] */
  const uint8_t* lang_masks;  /* HOST [B, text_tokens], 1 = valid token */
  const uint8_t* image_masks; /* HOST [B, cameras], 1 = the camera is present (the host's image_masks); NULL: all present. An
                                 absent camera's tokens are padding (not attended, not counted in the positions); its
                                 image is still read, so pass any valid image */
} frt_policy_observation;

/* The observation's prefix, kept in the trainer until the next frt_policy_prefix or frt_policy_release. */
int frt_policy_prefix(frt_trainer* trainer, const frt_policy_observation* observation);
/* The kept prefix from keys, values and the last layer's input another engine computed on this layout (an inference
   engine computing this schedule's arithmetic): keys / values device bf16, layer l at keys + l * layer_stride bytes,
   [batch, prefix + suffix, 256] each in the model's column order (the prefix rows read, the action rows not); hidden
   device bf16 [batch, hidden_rows, 2048], the last layer's input on the prefix's first hidden_rows rows (every real
   token among them; the feature's mean); lang_masks host u8 [batch,
   text_tokens], image_masks host u8 [batch, cameras] or null. Then as after frt_policy_prefix: features, export,
   velocities, the sampler. */
int frt_policy_prefix_given(frt_trainer* trainer, int64_t batch, const void* keys, const void* values, int64_t layer_stride,
                            const void* hidden, int64_t hidden_rows, const uint8_t* lang_masks, const uint8_t* image_masks);
/* v = the policy's velocity at x (device f32 [B, suffix_len, A]) and the per-sample times (HOST f32 [B]), into v
   (device f32 [B, suffix_len, A]), for the kept prefix. */
int frt_policy_velocity(frt_trainer* trainer, const float* x, const float* time, float* v);
/* A rollout of `steps` Euler steps from `noise` (device f32 [B, suffix_len, A]) at t = 1 down to 0, dt = -1 / steps:
   x <- (x + dt * v(x, t)) + sigma[s] * step_noise[s]. sigma (HOST f32 [steps]) and step_noise (device f32
   [steps, B, suffix_len, A]) are both NULL for the deterministic sampler; trace_x / trace_v (device f32
   [steps, B, suffix_len, A], or NULL) receive every step's input x and velocity; actions (device f32
   [B, suffix_len, A]) the final x. */
int frt_policy_sample(frt_trainer* trainer, const float* noise, int steps, const float* sigma, const float* step_noise, float* actions,
                      float* trace_x, float* trace_v);
/* A rollout on a schedule the host gives: step s evaluates v at (x, times[s]) and sets
   x <- (a[s] * x + b[s] * v) + sigma[s] * step_noise[s], every product and sum rounded on its own in fp32 (a host that
   forms a * x + b * v in fp32 has the mean's bits). times, a, b (HOST f32 [steps]) are required; sigma (HOST f32
   [steps]) and step_noise (device f32 [steps, B, suffix_len, A]) are both NULL for a deterministic schedule. The
   flow-SDE transitions of on-policy methods are of this form (the mean mixes the denoised and the noise predictions);
   frt_policy_sample is the case times = 1, 1 - 1/steps, ..., a = 1, b = -1/steps. The trace and actions are as there.
   Runs eagerly (the sampler graph covers frt_policy_sample). */
int frt_policy_sample_schedule(frt_trainer* trainer, const float* noise, int steps, const float* times, const float* a, const float* b,
                               const float* sigma, const float* step_noise, float* actions, float* trace_x, float* trace_v);
/* The kept prefix's feature: for every observation of the last frt_policy_prefix, the mean over its real prefix tokens
   (present cameras, valid text) of the last hidden state the schedule computes (the last language-model layer's input),
   into out (device f32 [B, frt_policy_feature_dim()]). What a value function reads; with the prefix frozen it carries
   no gradient. Not available after frt_policy_import_prefix (records hold keys and values only). */
int64_t frt_policy_feature_dim(const frt_trainer* trainer);
int frt_policy_prefix_features(frt_trainer* trainer, float* out);
/* Runs frt_policy_sample's steps as one device graph (on != 0). The first rollout at a layout (batch, steps, sampler,
   trace) runs as before, the second captures its velocity steps, the following replay them: the same kernels on the
   same operands, so the same bits, without the per-launch cost that dominates a rollout at low width. A new prefix of
   the same batch reuses the graph; an optimizer step does too (the graph reads the parameter buffers). A call copies
   its noise into the sampler's buffers and its actions and trace out of them. Off by default;
   FRT_TRAIN_POLICY_GRAPH=1 turns it on at creation. */
int frt_policy_set_graph(frt_trainer* trainer, int on);
int frt_policy_release(frt_trainer* trainer);
/* The kept prefix as flat records, one per sample (device [B, frt_policy_record_bytes()]): what a replay buffer stores
   per observation. frt_policy_import_prefix makes records of any batch and order the kept prefix again, so velocities
   and updates of recorded transitions never run the vision tower and the language model a second time. Records stay
   the model's while no prefix parameter changes (frt_policy_forward_kept checks that nothing in the prefix trains). */
int64_t frt_policy_record_bytes(const frt_trainer* trainer);
int frt_policy_export_prefix(frt_trainer* trainer, void* records);
int frt_policy_import_prefix(frt_trainer* trainer, int64_t batch, const void* records);
/* The same from a store: `records` is device memory of records frt_policy_record_bytes() apart and the kept prefix
   becomes its records rows[0 .. batch - 1] (device int64), in that order, without a gathered copy in between. */
int frt_policy_import_rows(frt_trainer* trainer, int64_t batch, const void* records, const int64_t* rows);

/* The on-policy update (a trainer created with objective "policy"): the training forward at the host's x
   (frt_step_inputs::actions, in actions_dtype) and times, its velocity into v (device f32 [B, suffix_len, A]); the host
   forms its loss from v (and from what the rollout recorded) and hands back d loss / d v (device f32
   [B, suffix_len, A]); the backward leaves the gradients in the buffers for frt_trainer_optimizer_step. The inputs'
   device tensors must stay valid until the backward returns; frt_step_inputs::noise is not read. */
int frt_policy_forward(frt_trainer* trainer, const frt_step_inputs* inputs, float* v);
/* The same update against the kept prefix (frt_policy_prefix or frt_policy_import_prefix), for the forms that freeze
   the whole prefix (the action expert, or adapters over it, train): the action expert's forward at x (device f32
   [B, suffix_len, A]) and the times (HOST f32 [B]) with what its backward needs kept, the velocity into v. The same
   bits as frt_policy_forward and as the rollout, at a fraction of the work. */
int frt_policy_forward_kept(frt_trainer* trainer, const float* x, const float* time, float* v);
/* The backward of the open forward (either kind) from the host's d loss / d v. */
int frt_policy_backward(frt_trainer* trainer, const float* cotangent, frt_step_result* result);

int64_t frt_trainer_prefix_len(const frt_trainer* trainer);  /* 3 * 256 + text length of the last prepared step */
int frt_trainer_synchronize(frt_trainer* trainer);

/* ---- A loop without a tensor framework ----
   What a host needs when no framework holds its tensors: memory on the trainer's device, copies in and out of it, rows
   picked out of a store, and the arithmetic of an on-policy update that is not the model's. Every pointer below is
   device memory on the trainer's device unless it says HOST. The arithmetic is stated operation by operation
   (native/kernels/kernels.h, "an on-policy update's own arithmetic"): each product, sum and quotient rounded on its own
   in fp32, in the order a tensor framework evaluates the same expression, so a host that forms the loss there has
   these bits. */

/* Device memory of the trainer's device, and page-locked host memory (uploads from it do not stall the device). The
   memory is the caller's until it is freed; a trainer's device memory must be freed before the trainer is destroyed. */
int frt_device_alloc(frt_trainer* trainer, uint64_t nbytes, void** out);
int frt_device_free(frt_trainer* trainer, void* memory);
int frt_host_alloc(uint64_t nbytes, void** out);
int frt_host_free(void* memory);
/* Free and total bytes of the trainer's device, as the driver reports them now. */
int frt_device_memory(frt_trainer* trainer, uint64_t* free_bytes, uint64_t* total_bytes);
/* The activation arena's capacity and the most of it in use since the trainer was made, in bytes. */
int frt_trainer_arena(const frt_trainer* trainer, uint64_t* capacity, uint64_t* peak);
/* nbytes from src to dst, either of them device or host memory (the address says which), behind the work queued so
   far; complete on return. */
int frt_copy(frt_trainer* trainer, void* dst, const void* src, uint64_t nbytes);
int frt_zero(frt_trainer* trainer, void* dst, uint64_t nbytes);
/* Rows of row_bytes bytes by index (rows: device int64 [n]): dst[r] = src[rows[r]], and dst[rows[r]] = src[r]. */
int frt_gather_rows(frt_trainer* trainer, void* dst, const void* src, const int64_t* rows, int64_t n, uint64_t row_bytes);
int frt_scatter_rows(frt_trainer* trainer, void* dst, const void* src, const int64_t* rows, int64_t n, uint64_t row_bytes);
/* Rows of a store in two parts (rows [0, split) at first, the rest at second: device memory, or page-locked host memory the
   device reads through its mapping): dst[r] = rows[r] < split ? first[rows[r]] : second[rows[r] - split]. */
int frt_gather_rows_split(frt_trainer* trainer, void* dst, const void* first, const void* second, int64_t split, const int64_t* rows, int64_t n,
                          uint64_t row_bytes);
/* Camera views as the model's images: pixels uint8 [batch, height, width, 3] to bf16 [batch, 3, height, width],
   ((u * (1 / 255)) * 2) - 1 in fp32 (the reciprocal rounded to fp32 first), rounded to bf16. */
int frt_images_to_model(frt_trainer* trainer, const uint8_t* pixels, void* images, int64_t batch, int64_t height, int64_t width);

/* The log-probability of a stochastic step x' ~ N(a x + b v, s^2) of the sampler's schedule (frt_policy_sample_schedule),
   over the first `horizon` actions and `dims` dimensions of the chunk (the part an environment executes):
   element = base - ((z / 2) z) with z = (x' - (a x + b v)) / s and base = (-log s) - log(2 pi) / 2, and a row's
   log-probability its elements added pair by pair in a fixed order (neighbours, then the sums' neighbours, an odd one
   carried), so that it does not depend on the rows beside it.
   v, x: f32 [n, suffix_len, A], the call's rows. x_next (f32 [*, suffix_len, A]) and coef (f32 [*, 4] = a, b, s, base)
   belong to a store and are read at rows[r] (device int64 [n]; NULL: at r). elements (f32 [n, horizon, dims]) and
   log_prob (f32 [n]) are outputs; either may be NULL. */
int frt_flow_log_prob(frt_trainer* trainer, const float* v, const float* x, const float* x_next, const float* coef, const int64_t* rows, int64_t n,
                      int64_t horizon, int64_t dims, float* elements, float* log_prob);
/* PPO's clipped surrogate over those log-probabilities and its gradient at v: per decision
   loss = max(-adv ratio, -adv clamp(ratio, 1 - clip, 1 + clip)) weight, ratio = exp(log_prob - old_log_prob), and
   cotangent (f32 [n, suffix_len, A]) = d (scale * sum of the losses) / d v, what frt_policy_backward takes. A tie
   between the two branches gives each half the gradient (the ratio of an untouched policy is exactly 1).
   old_log_prob, advantage, weight (f32 [*]) belong to the store, like x_next and coef. stats (f32 [n, 3], or NULL):
   every decision's loss, 1 where the clipped branch is the larger, old_log_prob - log_prob. */
int frt_flow_ppo_backward(frt_trainer* trainer, const float* v, const float* x, const float* x_next, const float* coef, const float* old_log_prob,
                          const float* advantage, const float* weight, const int64_t* rows, int64_t n, int64_t horizon, int64_t dims, float clip,
                          float scale, float* cotangent, float* stats);

/* A critic head on the trainer's device: an fp32 MLP from a feature (frt_policy_prefix_features) to a scalar, linear
   layers of the `hidden` widths with ReLU between and a last linear to one output; its clipped Huber loss; AdamW with
   clipping in the host framework's default implementation. A row's value does not depend on the rows it is computed
   with. init: HOST f32, per layer the weight [out, in] then the bias [out], back to back. */
typedef struct frt_value_head frt_value_head;
int frt_value_head_create(frt_trainer* trainer, int64_t in_features, const int64_t* hidden, int hidden_layers, const float* init, double beta1,
                          double beta2, double eps, double weight_decay, double max_grad_norm, frt_value_head** out);
void frt_value_head_destroy(frt_value_head* head);
/* values (f32 [n]) of the features (f32 [*, in_features]) at rows[r] (device int64 [n]; NULL: at r). */
int frt_value_head_values(frt_value_head* head, const float* features, const int64_t* rows, int64_t n, float* values);
/* One micro-batch of the value loss, forward and backward: per decision
   max(huber(returns - value), huber(returns - held)) weight, held the value kept within `clip` of old_values,
   huber(e) = e^2 / 2 inside |e| < delta and delta (|e| - delta / 2) outside; the gradient of scale * sum is added to
   the head's running sum (the first backward after frt_value_head_zero_gradients starts it). old_values, returns,
   weight (f32 [*]) are read at rows[r] like the features. stats (f32 [n], or NULL): every decision's loss. */
int frt_value_head_backward(frt_value_head* head, const float* features, const float* old_values, const float* returns, const float* weight,
                            const int64_t* rows, int64_t n, float clip, float delta, float scale, float* stats);
int frt_value_head_zero_gradients(frt_value_head* head);
/* Clip and AdamW at `lr` on the accumulated gradients; grad_norm: the norm before clipping. */
int frt_value_head_step(frt_value_head* head, double lr, float* grad_norm);
/* The head's state, tensor by tensor (weight and bias of each layer in order, frt_value_head_tensors() of them, each
   frt_value_head_tensor_floats() fp32 values): `which` 0 the values, 1 and 2 AdamW's moments, 3 (read only) the
   accumulated gradient; dst and src are host or device memory. With the values, the moments and the step count, a head
   resumes on the same bits. */
int64_t frt_value_head_tensors(const frt_value_head* head);
int64_t frt_value_head_tensor_floats(const frt_value_head* head, int64_t tensor);
int frt_value_head_read(const frt_value_head* head, int which, int64_t tensor, void* dst);
int frt_value_head_write(frt_value_head* head, int which, int64_t tensor, const void* src);
int64_t frt_value_head_steps(const frt_value_head* head);
int frt_value_head_set_steps(frt_value_head* head, int64_t steps);

#ifdef __cplusplus
}  /* extern "C" */
#endif
