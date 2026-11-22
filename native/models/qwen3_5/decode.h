#pragma once

#include <cstdint>
#include <vector>

#include "models/qwen3_5/rollout.h"

// Sampled generation over a Rollout, with or without drafts.
//
// A stream's token at a position is a draw from the model's distribution there with noise addressed by (the
// stream's seed, the position) (Rollout::sample). A draft is a guess of that draw. A step gives a stream's rows
// [the last sampled token, the drafts], samples after the last sampled token and after every draft, and keeps the
// drafts for as long as each equals the draw it guessed: the first draw that differs from its draft is the stream's
// next token, and so is the draw after the last draft when all were right. The drafts that were right are rows the
// session already computed: they are kept (Rollout::accept), not given again.
//
// So drafts never change what is generated. The tokens, their log-probabilities and the logits behind them are
// those of generation without drafts, bit for bit, whatever the drafts are and wherever they come from; a drafter
// decides only how many tokens a step yields (1 + the drafts that were right).
namespace flashrt_train::qwen3_5 {

struct Stream {
  int32_t session = 0;
  uint64_t seed = 0;
  int64_t next = 0;      // the last sampled token: known, not yet given to the session
  int64_t position = 0;  // its position (a generated token has the same index on the three rotary axes)
  std::vector<int64_t> accepted;  // Decoder::replay only: the drafts that were right at the last step, given again before `next`
  int64_t limit = 0;     // the most tokens a step may emit for the stream (its remaining budget); 0: no limit
};

struct Emitted {
  std::vector<int64_t> tokens;     // 1 + the drafts that were right
  std::vector<float> log_probs;    // of each, under the distribution it was drawn from
  // with Rollout::set_heads(k): the k most probable tokens of each one's distribution and their log-probabilities,
  // k per emitted token
  std::vector<int32_t> head_ids;
  std::vector<float> head_log_probs;
};

class Decoder {
 public:
  explicit Decoder(Rollout& rollout) : rollout_(rollout) {}

  // The drafts that were right are given again as committed rows of the next step instead of being kept: more rows a
  // step, the same tokens and log-probabilities (the reference of keeping them).
  bool replay = false;

  // One step of every stream; drafts[i] are stream i's guesses of the tokens after its `next` (any number, also
  // none). The streams are advanced. A stream emits up to its limit and no further than the first of `stops`
  // (a token that ends its turn): what it emits is then a prefix of what it would have, and the drafts kept are those
  // before the last emitted token, which stays the stream's `next`. `context`: rows of other sessions given in the
  // same call (a prompt's rows; their logits are not read).
  std::vector<Emitted> step(std::vector<Stream>& streams, const std::vector<std::vector<int64_t>>& drafts, float temperature = 1.0f,
                            const std::vector<int64_t>& stops = {}, const std::vector<SessionRows>& context = {});

  // Drafts for the streams' next step from the rollout's draft head (Rollout::draft): `count` guesses of the
  // tokens after each stream's `next`. To be called right after step() with the streams it advanced. sampled: the
  // drafts are taken with the noise of the draws they guess.
  std::vector<std::vector<int64_t>> propose(const std::vector<Stream>& streams, int64_t count, bool sampled, float temperature = 1.0f);

 private:
  struct Last {
    size_t row = 0;                // the row of the step's `next`
    std::vector<int64_t> tokens;   // what the step emitted
  };
  Rollout& rollout_;
  std::vector<Last> last_;
};

}  // namespace flashrt_train::qwen3_5
