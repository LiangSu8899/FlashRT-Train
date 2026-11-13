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

#define FRT_TRAIN_ABI_VERSION 9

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
  const char* gemm_algo;       /* "heuristic" | "autotune" */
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

/* Clip and AdamW on the gradients of the last forward_backward (requires the optimizer). */
int frt_trainer_optimizer_step(frt_trainer* trainer, double lr, frt_step_result* result);

/* Complete a data-parallel step that was taken through the two calls above rather than through frt_trainer_step.
   With the optimizer sharded each rank holds and updates only its own byte ranges of the flat gradient layout, and
   frt_trainer_step performs the gather that hands every rank the parameters its peers updated; frt_trainer_optimizer_step
   alone does not. A host that splits the step - to read the gradients as the backward left them, before the clip
   scales them, or to overlap work of its own - is otherwise left with stale parameters outside its own range, with
   no error to say so. No-op without a communicator, or with the optimizer states replicated (shard_optimizer = 0),
   where every rank already updates everything. */
int frt_trainer_gather_updates(frt_trainer* trainer);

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

int64_t frt_trainer_prefix_len(const frt_trainer* trainer);  /* 3 * 256 + text length of the last prepared step */
int frt_trainer_synchronize(frt_trainer* trainer);

#ifdef __cplusplus
}  /* extern "C" */
#endif
