"""vLLM speculative decoding: the drafter proposes from a short list of the vocabulary.

Speculative sampling with vLLM's rejection sampler is exact for any draft distribution q as long as the sampler is
given the q the draft token was drawn from (accept x with probability min(1, p(x)/q(x)), otherwise resample from the
normalised max(p - q, 0)); for a deterministic draft (one-hot q) it is exact too. So the drafter does not need the
whole vocabulary: here q lives on a fixed list S of token ids. Per draft token the head is |S| rows of the LM head
instead of all of them, and the softmax / noise / argmax run over |S| columns.

  - draft_sample_method=probabilistic: q = softmax(logits over S / temperature), the token is drawn from q, and the
    sampler gets q scattered into a zero row of the vocabulary (its kernels are unchanged).
  - otherwise (greedy drafts): the token is the argmax over S, no probabilities (the sampler's one-hot path).
  - a request sampled greedily (temperature 0) gets the argmax over S in both modes, as vLLM does over the vocabulary.

Tensor parallel: every rank holds a slice of the LM head's rows, takes the list's ids inside its slice (the same
number on every rank: the first M by priority, filled up with unlisted ids of the slice), and the per-rank logits are
all-gathered, so every rank samples from the same tensor with the same random stream, as with vLLM's own path.

With FRT_DRAFT_SPARSE=1 the sampler is not given a row of the vocabulary per draft token but q over the list only
(rows x |S|), and vLLM's rejection_sample is replaced for such a q by the same rule on the list's columns
(rejection_sample below): no vocabulary-sized tensor is made for the drafts.

Environment:
  FRT_DRAFT_SHORTLIST   a torch file {"ids": int64 tensor, by priority} (tools/hosts/vllm/build_shortlist.py)
  FRT_DRAFT_ROWS        M, ids per rank (default 4096)
  FRT_DRAFT_SPARSE=1    q over the list to the sampler (default: q scattered into the vocabulary, vLLM's sampler)
"""
import os

import torch
import torch.nn.functional as F

_FILE = os.environ.get("FRT_DRAFT_SHORTLIST", "")
_ROWS = int(os.environ.get("FRT_DRAFT_ROWS", "4096"))
_SPARSE = os.environ.get("FRT_DRAFT_SPARSE") == "1"
_EPS = 1e-5  # vLLM's _SAMPLING_EPS: a temperature below it is greedy


def rank_ids(priority, start, end, rows):
    """The ids of one rank's slice [start, end): the first `rows` of `priority` inside it, filled up with the lowest
    unlisted ids of the slice. int64, in priority order then ascending."""
    inside = priority[(priority >= start) & (priority < end)][:rows]
    if inside.numel() < rows:
        free = torch.ones(end - start, dtype=torch.bool)
        free[inside - start] = False
        fill = torch.nonzero(free).flatten()[: rows - inside.numel()] + start
        inside = torch.cat([inside, fill])
    assert inside.numel() == rows and inside.unique().numel() == rows, "the slice has fewer ids than FRT_DRAFT_ROWS"
    return inside


def sample(logits, ids, vocab, temperature, probabilistic, fp64_noise=False, sparse=False):
    """logits: (rows, |S|) float32 over the list; ids: (|S|,) their token ids; temperature: (rows,) or None (all
    greedy). Returns (token ids (rows,), q or None): q is what the tokens were drawn from, float32, (rows, vocab) with
    zeros off the list, or with sparse (rows, |S|) in the list's order."""
    best = logits.argmax(dim=-1)
    if not probabilistic or temperature is None:
        return ids[best], None
    greedy = temperature < _EPS
    t = torch.where(greedy, torch.ones_like(temperature), temperature).to(logits.dtype)
    q = torch.softmax(logits / t.view(-1, 1), dim=-1)
    noise = torch.empty(q.shape, dtype=torch.float64 if fp64_noise else q.dtype, device=q.device).exponential_()
    drawn = (q.to(noise.dtype) / noise).argmax(dim=-1)  # the exponential-race form of a draw from q, as vLLM's
    drawn = torch.where(greedy, best, drawn)
    return ids[drawn], (q if sparse else scatter(q, ids, vocab))


def scatter(q, ids, vocab):
    """q over the list -> q over the vocabulary."""
    dense = torch.zeros((q.shape[0], vocab), dtype=torch.float32, device=q.device)
    dense.scatter_(1, ids.view(1, -1).expand(q.shape[0], -1), q)
    return dense


_columns = {}


def columns(ids, vocab):
    """(vocab,) int64: a token id's column in the list, -1 off the list."""
    key = (ids.data_ptr(), vocab)
    if key not in _columns:
        column = torch.full((vocab,), -1, dtype=torch.int64, device=ids.device)
        column[ids] = torch.arange(ids.numel(), device=ids.device)
        _columns.clear()
        _columns[key] = column
    return _columns[key]


def rejection_sample(original, module, ids, draft_token_ids, num_draft_tokens, max_spec_len, cu_num_draft_tokens,
                     draft_probs, target_logits, bonus_token_ids, sampling_metadata, synthetic_mode=False,
                     synthetic_conditional_rates=None, use_fp64_gumbel=False):
    """vLLM's rejection_sample for a q over the list (draft_probs (tokens, |S|)); anything else goes to the original.

    The rule is vLLM's: a draft x is accepted when u <= p(x) / q(x); at the first rejection the token is drawn from
    the normalised max(p - q, 0). Here: p(x) and q(x) are gathered; the residual is p with the list's columns replaced
    by max(p - q, 0), drawn by vLLM's kernel for a draft without probabilities with no token masked; then p's entry at
    the draft is overwritten by the ratio p(x) / q(x) and vLLM's accept kernel runs in its form without draft
    probabilities (it accepts when u <= that entry)."""
    vocab = target_logits.shape[-1]
    if draft_probs is None or draft_probs.shape[-1] == vocab:
        return original(draft_token_ids, num_draft_tokens, max_spec_len, cu_num_draft_tokens, draft_probs,
                        target_logits, bonus_token_ids, sampling_metadata, synthetic_mode=synthetic_mode,
                        synthetic_conditional_rates=synthetic_conditional_rates, use_fp64_gumbel=use_fp64_gumbel)
    assert draft_probs.shape == (draft_token_ids.shape[0], ids.numel())
    if synthetic_mode or not sampling_metadata.all_random:  # greedy requests in the batch: the original, on a dense q
        return original(draft_token_ids, num_draft_tokens, max_spec_len, cu_num_draft_tokens,
                        scatter(draft_probs, ids, vocab), target_logits, bonus_token_ids, sampling_metadata,
                        synthetic_mode=synthetic_mode, synthetic_conditional_rates=synthetic_conditional_rates,
                        use_fp64_gumbel=use_fp64_gumbel)
    batch_size = len(num_draft_tokens)
    device = target_logits.device
    output_token_ids = torch.full((batch_size, max_spec_len + 1), module.PLACEHOLDER_TOKEN_ID, dtype=torch.int32,
                                  device=device)
    is_greedy = sampling_metadata.temperature == module.GREEDY_TEMPERATURE
    uniform_probs = module.generate_uniform_probs(draft_token_ids.shape[0], num_draft_tokens,
                                                  sampling_metadata.generators, device)
    target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
    x = draft_token_ids.to(torch.int64)
    real = x >= 0  # -1 pads a draft that is to be rejected
    xc = x.clamp_min(0).view(-1, 1)
    cx = columns(ids, vocab)[xc.view(-1)]
    real = real & (cx >= 0)
    px = target_probs.gather(1, xc).view(-1)
    qx = draft_probs.gather(1, cx.clamp_min(0).view(-1, 1)).view(-1)
    ratio = torch.where(real & (qx > 0), px / qx, torch.full_like(px, -1.0))
    # a padded draft proposed nothing: its residual is p itself
    target_probs.index_copy_(1, ids, (target_probs.index_select(1, ids) - draft_probs * real.view(-1, 1)).clamp_min_(0))
    recovered_token_ids = module.sample_recovered_tokens(
        max_spec_len, num_draft_tokens, cu_num_draft_tokens, torch.full_like(draft_token_ids, -1), None,
        target_probs, sampling_metadata, device, use_fp64_gumbel)
    target_probs.scatter_(1, xc, ratio.view(-1, 1))
    module.rejection_random_sample_kernel[(batch_size,)](
        output_token_ids, cu_num_draft_tokens, draft_token_ids, None, target_probs, bonus_token_ids,
        recovered_token_ids, uniform_probs, is_greedy, max_spec_len, vocab, synthetic_conditional_rates,
        NO_DRAFT_PROBS=True, SYNTHETIC_MODE=False)
    return output_token_ids


class _State:
    def __init__(self):
        self.priority = None
        self.local = None  # this rank's ids, as rows of its slice
        self.ids = None  # all ranks' ids in gather order
        self.weight = None
        self.weight_key = None


_state = _State()


def _prepare(proposer, device):
    from vllm.model_executor.layers.vocab_parallel_embedding import vocab_range_from_global_vocab_size

    head = proposer.model.lm_head
    s = _state
    if s.ids is None:
        s.priority = torch.load(_FILE, map_location="cpu")["ids"].to(torch.int64)
        own_start = head.shard_indices.org_vocab_start_index
        parts = []
        for rank in range(head.tp_size):
            start, end = vocab_range_from_global_vocab_size(head.num_embeddings_padded, rank, head.tp_size)
            end = min(end, head.org_vocab_size)
            ids = rank_ids(s.priority, start, end, _ROWS)
            parts.append(ids)
            if start == own_start:
                s.local = (ids - start).to(device)
        assert s.local is not None
        s.ids = torch.cat(parts).to(device)
        print(f"[frt_draft] pid {os.getpid()}: drafts from {s.ids.numel()} token ids ({_ROWS} per rank, "
              f"{int((s.priority < head.org_vocab_size).sum())} listed), "
              f"{'sampled' if proposer._enable_probabilistic_draft_probs else 'argmax'}", flush=True)
    key = (head.weight.data_ptr(), head.weight._version)
    if s.weight_key != key:  # the replica's weights are replaced in place between policy versions
        s.weight = head.weight.index_select(0, s.local)
        s.weight_key = key
    return s


def _logits(proposer, hidden):
    """(rows, |S|) float32, the same on every rank."""
    from vllm.distributed import tensor_model_parallel_all_gather

    s = _prepare(proposer, hidden.device)
    processor = proposer.model.logits_processor
    head_dtype = processor.head_dtype
    flat = hidden.reshape(-1, hidden.shape[-1])
    if head_dtype is None or head_dtype == flat.dtype:
        out = F.linear(flat, s.weight)
    elif head_dtype == torch.float32 and flat.is_cuda:
        out = torch.mm(flat, s.weight.t(), out_dtype=head_dtype)  # as vLLM's head: accumulate into fp32
    else:
        out = F.linear(flat.to(head_dtype), s.weight.to(head_dtype))
    out = out.float()
    if processor.soft_cap is not None:
        out = torch.tanh(out / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        out = out * processor.scale
    if proposer.model.lm_head.tp_size > 1:
        out = tensor_model_parallel_all_gather(out, dim=-1)
    return out, s.ids


def install(module):
    if not _FILE:
        return
    cls = module.SpecDecodeBaseProposer
    original = cls._sample_draft_tokens

    def _sample_draft_tokens(self, hidden_states, sampling_metadata):
        if self.use_local_argmax_reduction or self.use_heterogeneous_vocab:
            return original(self, hidden_states, sampling_metadata)
        logits, ids = _logits(self, hidden_states)
        probabilistic = self._enable_probabilistic_draft_probs and not sampling_metadata.all_greedy
        temperature = sampling_metadata.temperature if probabilistic else None
        if temperature is not None and temperature.shape[0] != logits.shape[0]:
            temperature = temperature.repeat_interleave(logits.shape[0] // temperature.shape[0], dim=0)
        return sample(logits, ids, self.model.logits_processor.org_vocab_size, temperature, probabilistic,
                      self.use_fp64_gumbel, _SPARSE)

    cls._sample_draft_tokens = _sample_draft_tokens
    print(f"[frt_draft] pid {os.getpid()}: short-list draft head installed ({_FILE}{', sparse q' if _SPARSE else ''})",
          flush=True)
    if _SPARSE:
        import functools

        import vllm.v1.sample.rejection_sampler as sampler

        original_sample = sampler.rejection_sample

        @functools.wraps(original_sample)
        def patched(*args, **kwargs):
            if _state.ids is None:  # no draft was made by this drafter yet
                return original_sample(*args, **kwargs)
            return rejection_sample(original_sample, sampler, _state.ids, *args, **kwargs)

        sampler.rejection_sample = patched
