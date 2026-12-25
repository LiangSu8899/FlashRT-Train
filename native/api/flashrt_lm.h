// FlashRT-Train C ABI, the language-model rollout: a model's decoder behind the calls a host's serving loop makes.
//
// The host owns the requests: which session a prompt continues, when a turn ends, what is batched with what. The
// decoder owns the arithmetic and the sessions' device state. A session is a context that only grows: a call gives
// some sessions more rows (a prompt's tokens, with their rotary positions and, for image tokens, their embeddings)
// and advances some streams by a step (models/qwen3_5/rollout.h, decode.h). What a row gets does not depend on how
// the rows are cut into calls or on the other sessions of a call, so the host batches freely.
//
// Every function returns 0 on success or a nonzero code; frt_lm_last_error() describes the last failure on this
// thread. A decoder is used from one thread at a time. A call leaves the thread's current device as it found it.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FRT_LM_ABI_VERSION 4
#define FRT_LM_MAX_DRAFTS 4 /* drafts a stream may bring to a step (the rows a call can keep) */

typedef struct frt_lm frt_lm;

typedef struct frt_lm_config {
  const char* model_dir;  /* config.json, model*.safetensors and, for a draft head, mtp*.safetensors */
  const char* profile;    /* "bf16" | "fp32_stream": where the forward rounds (rollout.h) */
  const int32_t* devices; /* one share of the model per entry; null: the whole model on the current device */
  int32_t device_count;
  int32_t max_sessions;
  int64_t max_len;        /* rows a session can hold; a multiple of 256 */
  int32_t layers;         /* 0: all */
  int64_t pool_rows;      /* rows all sessions hold together (the attention caches' size); 0: max_sessions * max_len */
} frt_lm_config;

typedef struct frt_lm_info {
  int64_t vocab, hidden;
  int32_t shares, has_draft_head, embed_is_f32; /* embed_is_f32: given rows are fp32 (fp32_stream), else bf16 */
} frt_lm_info;

/* Rows a session is given: `count` tokens after what it holds. pos [3][count] = (t, h, w). embeds / embed_at: rows
 * whose embedding is given instead of looked up, embed_at [count] an index into embeds [.., hidden] or -1 (both null:
 * every row is looked up). All committed. */
typedef struct frt_lm_rows {
  int32_t session;
  int64_t count;
  const int64_t* ids;
  const int64_t* pos;
  const void* embeds;
  const int32_t* embed_at;
} frt_lm_rows;

/* A stream's step. In: its session, the seed of its draws, its last sampled token (known, not yet given to the
 * session) with that token's rotary position, its drafts of the tokens after it, the most tokens it may emit (0: no
 * limit). Out: what it emitted (1 + the drafts kept, cut at the first stop token and at the limit) with the
 * log-probabilities; next and position are advanced to the last emitted token, which is again not yet given. */
typedef struct frt_lm_stream {
  int32_t session;
  uint64_t seed;
  int64_t next;
  int64_t position;
  int32_t drafts;
  int64_t draft[FRT_LM_MAX_DRAFTS];
  int64_t limit;
  int32_t emitted;
  int64_t tokens[1 + FRT_LM_MAX_DRAFTS];
  float log_probs[1 + FRT_LM_MAX_DRAFTS];
} frt_lm_stream;

const char* frt_lm_last_error(void);
int frt_lm_abi_version(void);

int frt_lm_create(const frt_lm_config* config, frt_lm** out);
void frt_lm_destroy(frt_lm* lm);
int frt_lm_get_info(frt_lm* lm, frt_lm_info* info);

int frt_lm_reset(frt_lm* lm, int32_t session);
int frt_lm_length(frt_lm* lm, int32_t session, int64_t* length);
/* Rows the attention caches can still take, over all sessions (a session takes them in blocks of 256 and returns
 * them on reset). A call that needs more fails: the host frees sessions it no longer needs first. */
int frt_lm_free_rows(frt_lm* lm, int64_t* rows);
/* The attention caches made again for `rows` rows over all sessions; every session must be empty (reset). */
int frt_lm_resize_pool(frt_lm* lm, int64_t rows);
/* `to` becomes a copy of `from`. */
int frt_lm_fork(frt_lm* lm, int32_t from, int32_t to);

/* The draft head proposes from these tokens only (ascending; count 0: the whole vocabulary). */
int frt_lm_set_draft_list(frt_lm* lm, const int64_t* ids, int64_t count);
/* The draft head's attention looks at the last `rows` keys of a session (0: all of them). */
int frt_lm_set_draft_window(frt_lm* lm, int64_t rows);
/* Every weight of `to` from `from`, a decoder of the same checkpoint, profile and cut on devices of its own (a share's
 * from the same share's), and the draft list's rows of lm_head again: what another decoder's optimizer step wrote.
 * Complete on return; neither decoder in a call. */
int frt_lm_copy_weights(frt_lm* to, frt_lm* from);

/* One call of the decoder: the context rows and a step of the streams (either may be empty). stops: tokens that end
 * a stream's turn. The streams' output fields are written and their next / position advanced. */
int frt_lm_step(frt_lm* lm, const frt_lm_rows* context, int32_t contexts, frt_lm_stream* streams, int32_t count, float temperature,
                const int64_t* stops, int32_t stop_count);

/* Rows given and scored: the context rows are appended (committed) and log_probs [sum of counts], in the rows'
 * order, takes log p(targets[row] | the row's context). What a trainer's forward gives for the same tokens, so a
 * recorded trajectory can be replayed against it. */
int frt_lm_score(frt_lm* lm, const frt_lm_rows* context, int32_t contexts, const int64_t* targets, float* log_probs);
/* After frt_lm_score: the log-probabilities of per_row more tokens of every scored row (ids [rows][per_row], -1:
 * none, its entry -inf), e.g. the sampler's recorded heads; log_probs [rows][per_row]. */
int frt_lm_score_at(frt_lm* lm, const int64_t* ids, int64_t rows, int32_t per_row, float* log_probs);

/* Drafts for the next step of the streams of the last frt_lm_step (the same array, in its order): `drafts` guesses
 * each of the tokens after a stream's next, written to its draft / drafts fields. sampled: with the noise of the draws
 * they guess. A decoder without a draft head writes none. */
int frt_lm_propose(frt_lm* lm, frt_lm_stream* streams, int32_t count, int32_t drafts, int32_t sampled, float temperature);

/* The sampler's head. With k > 0 (up to 64) every step keeps, for each token it emits, the k most probable tokens of
 * the distribution the token was drawn from and their log-probabilities, in the logits' order: a larger logit
 * first, of equal ones the lower token.
 * frt_lm_heads gives those of the last frt_lm_step: ids and log_probs take [tokens, k] for the tokens the streams
 * emitted, stream after stream in each stream's order; *tokens is their number (capacity: the tokens the arrays
 * hold). 0 (the default): none kept. */
int frt_lm_set_heads(frt_lm* lm, int32_t k);
int frt_lm_heads(frt_lm* lm, int32_t* ids, float* log_probs, int64_t capacity, int64_t* tokens);

/* Seconds the decoder has spent queueing its calls and in all, since it was made (the host's accounting). */
int frt_lm_times(frt_lm* lm, double* queue_seconds, double* step_seconds, double* propose_seconds);

/* Calls whose device work was captured as graphs, calls replayed from them, captures given up, since the decoder
 * was made (all zero under FRT_TRAIN_LM_GRAPH=0, which queues every launch by itself). */
int frt_lm_graphs(frt_lm* lm, int64_t* captured, int64_t* replayed, int64_t* given_up);

/* An update's forward and backward over a trajectory (models/qwen3_5/update.h), on a decoder with the fp32_stream
 * profile. The decoder's sessions are the update's to use: forward resets the rows' session and gives it the
 * trajectory `chunk` rows a call. stride 0: the stream at every boundary of the model kept on the device; k > 0: the
 * input of every k-th layer kept in host memory, a span of k layers computed again at a time (the same bits). */
typedef struct frt_lm_update frt_lm_update;

int frt_lm_update_create(frt_lm* lm, int64_t chunk, int64_t stride, frt_lm_update** out);
void frt_lm_update_destroy(frt_lm_update* update);
/* The trajectory's rows scored: log_probs [count] at targets [count]; with at_ids [count][per_row] (-1: none),
 * at_log_probs likewise (both null: not asked). The stream is kept for the backward. */
int frt_lm_update_forward(frt_lm_update* update, const frt_lm_rows* rows, const int64_t* targets, float* log_probs, const int64_t* at_ids, int32_t per_row,
                          float* at_log_probs);
/* The backward of that trajectory: the loss's gradient at a row's logits is dense[row] times the row's distribution,
 * but for `places` listed (row, token) pairs where it is values[i]. keep 0: every group of gradients is freed once
 * the trajectory's part of it is whole, only its squares counted (a model whose gradients do not fit its devices). */
int frt_lm_update_backward(frt_lm_update* update, const float* dense, const int32_t* place_rows, const int64_t* place_tokens, const float* place_values,
                           int64_t places, int32_t keep);
/* The sum of squares of the gradients settled since the last call with reset set. */
int frt_lm_update_squares(frt_lm_update* update, double* squares, int32_t reset);
/* The adjoint of the trajectory's input rows after the backward, [count][hidden] fp32: what the giver of a row's
 * embedding (the image tower) takes on. */
int frt_lm_update_adjoint(frt_lm_update* update, float* out, int64_t capacity);
/* The stride for the trajectories that follow; the kept boundaries in a file of the directory (null or empty: in host
 * memory). Between one backward and the next forward. */
int frt_lm_update_set_stride(frt_lm_update* update, int64_t stride);
int frt_lm_update_set_boundary_dir(frt_lm_update* update, const char* dir);
/* The adjoint of the given input rows only (ascending), out [count, hidden]: the image rows, what the tower takes on. */
int frt_lm_update_adjoint_rows(frt_lm_update* update, const int64_t* rows, int64_t count, float* out);
/* A share's gradient of a parameter (keep 1): its element count, and its values when out holds that many. */
int frt_lm_update_gradient(frt_lm_update* update, int32_t share, const char* name, float* out, int64_t capacity, int64_t* count);
void frt_lm_update_zero(frt_lm_update* update);

/* The update's optimizer (models/qwen3_5/optimizer.h): torch.optim.AdamW's foreach step on fp32 masters of the
 * decoder's parameters (the masters start as the checkpoint's values), after the gradients' global norm is clipped
 * as clip_grad_norm_ clips it; a step rewrites the decoder's weights as the masters rounded. */
typedef struct frt_lm_optimizer frt_lm_optimizer;

typedef struct frt_lm_optimizer_config {
  double beta1, beta2, eps, weight_decay;
  double max_grad_norm;  /* <= 0: no clipping */
  const char* state_dir; /* null or empty: the masters and moments in host memory; a directory: in files there */
  int64_t grad_host_bytes; /* 0: the accumulated gradients in host memory; > 0 (with state_dir): their budget there,
                              the others in the state files (models/qwen3_5/optimizer.h) */
} frt_lm_optimizer_config;

typedef struct frt_lm_optimizer_result {
  double norm;       /* the accumulated gradients' global norm */
  float coefficient; /* the clip coefficient they were multiplied by */
  int32_t skipped;   /* a norm that is not finite: no update */
  int64_t parameters;
  double predicted; /* the first-order change of the loss: the gradients times the change of the weights computed with */
  int64_t changed;  /* the weights computed with that changed */
  double predicted_tower; /* the image tower's parts of the two */
  int64_t changed_tower;
} frt_lm_optimizer_result;

int frt_lm_optimizer_create(frt_lm* lm, const frt_lm_optimizer_config* config, frt_lm_optimizer** out);
void frt_lm_optimizer_destroy(frt_lm_optimizer* optimizer);
/* The update's gradients go to the optimizer as each group of them is settled in a backward with keep 0 (they are
 * added to the step's there and freed on the devices). Null: none. */
int frt_lm_update_set_optimizer(frt_lm_update* update, frt_lm_optimizer* optimizer);
/* One step with the learning rate over every parameter that has a gradient; the accumulated gradients are cleared. */
int frt_lm_optimizer_step(frt_lm_optimizer* optimizer, double lr, frt_lm_optimizer_result* result);
/* The masters as a checkpoint directory a decoder can be made from (model.safetensors and the checkpoint's other
 * files). */
int frt_lm_optimizer_save(frt_lm_optimizer* optimizer, const char* dir);
/* The gradients' budget of host memory (frt_lm_optimizer_config.grad_host_bytes) from the next step on; and where the
 * step's gradients so far (or the last step's) are, bytes in host memory and in the file. */
int frt_lm_optimizer_set_grad_host_bytes(frt_lm_optimizer* optimizer, int64_t bytes);
int frt_lm_optimizer_grad_placement(frt_lm_optimizer* optimizer, int64_t* host_bytes, int64_t* file_bytes);
/* A share's device memory for the gradients from the next step on (0: none; Optimizer::set_grad_device_bytes), and
 * the bytes the step's (or the last step's) gradients take there, all shares. */
int frt_lm_optimizer_set_grad_device_bytes(frt_lm_optimizer* optimizer, int64_t share, int64_t bytes);
int frt_lm_optimizer_grad_device_used(frt_lm_optimizer* optimizer, int64_t* bytes);

/* The family's image tower (models/qwen3_5/vision.h): images to the rows a session is given in place of its image
 * tokens' embeddings (frt_lm_rows.embeds of an fp32 decoder; a bf16 decoder takes them rounded). It is its own
 * object on one device, used from one thread at a time. */
typedef struct frt_lm_vision frt_lm_vision;

typedef struct frt_lm_vision_info {
  int64_t patch, temporal, merge, channels; /* an image row: channels * temporal * patch * patch values */
  int64_t out_hidden;                       /* the decoder's width */
} frt_lm_vision_info;

int frt_lm_vision_create(const char* model_dir, int32_t device, frt_lm_vision** out);
void frt_lm_vision_destroy(frt_lm_vision* tower);
int frt_lm_vision_get_info(frt_lm_vision* tower, frt_lm_vision_info* info);
/* Every parameter of `to` from `from`, a tower of the same checkpoint (on another device or the same). */
int frt_lm_vision_copy_parameters(frt_lm_vision* to, frt_lm_vision* from);
/* Devices whose own copies of the tower share its encodes' images and its backwards' groups of images, the same bits
 * as the tower alone (models/qwen3_5/vision.h, set_helpers); the tower's gradients stay on its device. count 0: none. */
int frt_lm_vision_set_helpers(frt_lm_vision* tower, const int32_t* devices, int32_t count);
/* `images` single-frame images in the family's processor layout: grid_thw [images][3] = (1, h, w) in patches, pixels
 * fp32 [sum of h * w, channels * temporal * patch * patch] with the patches of a merge block together; out fp32
 * [sum of h * w / merge^2, out_hidden]. An image's rows do not depend on the other images of the call. */
int frt_lm_vision_encode(frt_lm_vision* tower, const float* pixels, const int64_t* grid_thw, int32_t images, float* out);
/* The backward of encode for the same images: d_out [rows, out_hidden] the adjoint of what encode gave; the tower's
 * gradients (on its device) are added to. zero clears them; gradient copies one out (count: its elements; out may be
 * null to ask for the count, which is 0 for a parameter without a gradient). */
int frt_lm_vision_backward(frt_lm_vision* tower, const float* pixels, const int64_t* grid_thw, int32_t images, const float* d_out);
void frt_lm_vision_zero(frt_lm_vision* tower);
int frt_lm_vision_gradient(frt_lm_vision* tower, const char* name, float* out, int64_t capacity, int64_t* count);
/* The tower's parameters trained by the optimizer too (the tower must outlive it). */
int frt_lm_optimizer_add_vision(frt_lm_optimizer* optimizer, frt_lm_vision* tower);
/* Data parallelism over one host's devices (models/qwen3_5/optimizer.h, replicas). Another decoder of the same
 * checkpoint, profile and cut, on devices of its own, and its tower (null when the optimizer trains none): every step
 * writes its weights too, and its updates' gradients come to the step as the first decoder's do. Before
 * frt_lm_optimizer_set_ordered and before any gradient; both outlive the optimizer. */
int frt_lm_optimizer_add_replica(frt_lm_optimizer* optimizer, frt_lm* lm, frt_lm_vision* tower);
/* The batch's order (1): every gradient comes with its trajectory's place in the step's batch
 * (frt_lm_update_set_place) and a parameter's gradients are added in that order, whatever replica gives them: the
 * step's gradients are the same bits on any number of replicas. The tower's are taken a trajectory at a time
 * (frt_lm_optimizer_take_tower), which sums them in another association than without the order. The gradients
 * stay in host memory. Between steps. */
int frt_lm_optimizer_set_ordered(frt_lm_optimizer* optimizer, int32_t ordered);
/* The place in the batch (0, 1, ... in a step) of the trajectory whose backward the update runs next. */
int frt_lm_update_set_place(frt_lm_update* update, int64_t place);
/* A trajectory's tower gradients (after its frt_lm_vision_backward on that tower) into the step's at its place,
 * then the tower's gradients cleared. */
int frt_lm_optimizer_take_tower(frt_lm_optimizer* optimizer, frt_lm_vision* tower, int64_t place);
/* The trajectory at `place` is over (its backward, and its tower's): a parameter it gave no gradient of is passed. */
int frt_lm_optimizer_end_place(frt_lm_optimizer* optimizer, int64_t place);
/* A replica failed in the middle of a step: every replica waiting for its turn gives up, and the step is refused. */
int frt_lm_optimizer_abort(frt_lm_optimizer* optimizer);

#ifdef __cplusplus
}
#endif
