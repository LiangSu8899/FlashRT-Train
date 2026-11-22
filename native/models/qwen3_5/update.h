#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arena.h"
#include "core/cuda_buffer.h"
#include "models/qwen3_5/rollout.h"

// The backward of the decoder's forward (rollout.h) for an update of its weights, sublayer by sublayer.
//
// The forward is the rollout's own: a trajectory's rows given to a session and scored, with the residual stream kept
// at the boundaries the backward starts from (Rollout::tap). A sublayer's backward computes the sublayer's values
// again from its input with the forward's kernels (the same bits), then its gradients.
//
// Arithmetic (the fp32_stream profile): the stream's adjoint is fp32. A sublayer's output is bf16, so the adjoint it
// starts from is the stream's rounded to bf16; the products of the backward take bf16 operands and accumulate in
// fp32 like the forward's, and where their result is added to something fp32 (a weight's gradient, the adjoint of a
// norm's bf16 output on its way to the fp32 stream) the fp32 sums are kept unrounded. Weight gradients are fp32, per
// share: a share's slice of a weight has its slice of the gradient, on the share's device.
//
// What is here: the head (the gradient at the logits to the final states and lm_head), the final norm, a layer's MLP
// half, and a layer's token mixer half of either kind in the form for short calls (a dense attention backward, a
// delta rule that keeps its state after every row). The forms for a long trajectory are not here yet.
namespace flashrt_train::qwen3_5 {

class Update {
 public:
  explicit Update(Rollout& rollout);
  ~Update();
  Update(const Update&) = delete;
  Update& operator=(const Update&) = delete;

  void zero();  // every gradient
  // A share's gradient of a parameter (the share's slice, fp32, on its device), or null when nothing touched it.
  const float* grad(int64_t share, const std::string& name) const;
  // The same on the host (one share: the whole parameter's).
  std::vector<float> grad_host(int64_t share, const std::string& name) const;

  // The head, for the rows of the rollout's last call (their logits still held). The gradient at a row's logits is
  // dense[row] * p[row, :] with p the row's distribution, but for the listed (row, token) places, where it is
  // values[i] (each place once; the caller has p there from scoring the rows): what a policy-gradient loss with a
  // centering term over a short list gives (tools/hosts/transformers/dump_gradients_qwen3_5.py writes the formula
  // out). It is rounded to bf16, as the adjoint of a bf16 product is. Returns the adjoint of the final states [rows, hidden] in fp32 (the first share's
  // device, valid until the next call here) and accumulates lm_head's gradient.
  const float* head(const std::vector<float>& dense, const std::vector<int32_t>& rows, const std::vector<int64_t>& tokens, const std::vector<float>& values);
  // The final norm: x the stream after the last layer [rows, hidden] fp32 and g_final the adjoint of its output; g_x
  // (the first share's device; may be x's adjoint buffer of the caller) the stream's adjoint. Accumulates norm.weight.
  void final_norm(const float* x, const float* g_final, float* g_x);
  // A layer's MLP half: x_mid the stream between the layer's halves, g_out the adjoint of the layer's output stream;
  // g_mid = g_out + what returns through the half. Accumulates the layer's mlp.* and post_attention_layernorm.weight.
  void mlp_half(int64_t layer, const float* x_mid, const float* g_out, float* g_mid);
  // A full-attention layer's first half, for a call that gave an empty session all of its rows (the rows attend
  // among themselves): x_in the layer's input stream, g_mid the adjoint of the stream between the halves; g_in =
  // g_mid + what returns through the half. Accumulates the layer's self_attn.in_proj (the stacked query, gate, key
  // and value projections: a share's rows of them), o_proj, q_norm / k_norm weights and input_layernorm.weight.
  // The attention's own backward is a dense fp32 one over the call's rows (probabilities [heads, rows, rows]): the
  // formula, for short calls; a long context needs the paged form.
  void attention_half(int64_t layer, const float* x_in, const float* g_mid, float* g_in);
  // A Gated DeltaNet layer's first half, for the same kind of call: the convolution and the rule from an empty
  // state, the rule's backward in the plain form that keeps its state after every row (kernels/
  // gated_delta_backward.cu). Accumulates the layer's linear_attn.in_proj (the stacked qkv, z, b and a projections),
  // conv1d.weight, norm.weight, A_log, dt_bias, out_proj and input_layernorm.weight.
  void delta_half(int64_t layer, const float* x_in, const float* g_mid, float* g_in);
  // The token embeddings: g the adjoint of the call's input rows [rows, hidden] fp32 (the first share's device),
  // ids the rows' tokens (-1: a row whose embedding was given, e.g. an image row: its adjoint is the giver's).
  // Accumulates embed_tokens.weight: a token's row is the sum of its rows' adjoints, in row order.
  void embeddings(const std::vector<int64_t>& ids, const float* g);

 private:
  using Part = Rollout::Part;
  float* grad_buffer(Part& part, const std::string& name);
  float* floats(Part& part, int64_t n);
  uint16_t* halves(Part& part, int64_t n);
  Arena& arena(Part& part) { return *arenas_[static_cast<size_t>(part.index)]; }
  // dst on `to`'s device = src on `from`'s
  void carry(Part& from, const void* src, Part& to, void* dst, size_t nbytes);
  void norm_backward(const std::string& weight, const float* x, const float* g_out, const float* g_through, float* g_x);

  Rollout& rollout_;
  std::vector<std::unique_ptr<Arena>> arenas_;
  std::vector<std::unordered_map<std::string, DeviceBuffer>> grads_;
};

}  // namespace flashrt_train::qwen3_5
