"""Exactness of speculative sampling with the short-list drafter (flashrt_train/hosts/vllm/frt_draft.py), statistically.

  check_draft_exact.py [--requests 300000] [--vocab 512] [--rows 48] [--no-vllm]

Synthetic: a vocabulary of V ids, two "ranks" each with a slice of it, a priority list; the drafter's logits over the
list and the target's logits over the vocabulary are fixed rows, the same for every request (so the output tokens of
the requests are draws from one distribution); two draft positions per request. Checks:
  1. rank_ids: the right number of distinct ids per slice, the listed ones first.
  2. sample(): the drawn tokens follow q; the dense q has q's values at the list's ids and zero elsewhere, rows sum to 1.
  3. the tokens out of the rejection sampler follow the target: position 1 over all requests; position 2 over the
     requests whose first draft was accepted. With the sampler's rule written in torch here, and (unless --no-vllm) with
     vLLM's rejection_sample and its kernels.
  3b. the same through frt_draft.rejection_sample with q over the list only (FRT_DRAFT_SPARSE=1).
  4. controls, which must fail check 3: the sampler is given a q the tokens were not drawn from; a token outside the
     list can never come out when the drafts are always taken (acceptance forced).
Chi-square of counts against expected counts over the ids with an expected count >= 20 (the rest pooled); printed as
z = (chi2 - df) / sqrt(2 df): |z| of a few is agreement, the controls are in the hundreds.
"""
import argparse
import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "flashrt_train", "hosts", "vllm"))
import frt_draft  # noqa: E402


def z_score(tokens, p, n_vocab):
    n = tokens.numel()
    obs = torch.bincount(tokens.to(torch.int64).cpu(), minlength=n_vocab).double()
    exp = p.double().cpu() * n
    big = exp >= 20
    o = torch.cat([obs[big], obs[~big].sum().view(1)])
    e = torch.cat([exp[big], exp[~big].sum().view(1)])
    keep = e > 0
    chi2 = float(((o[keep] - e[keep]) ** 2 / e[keep]).sum())
    df = int(keep.sum()) - 1
    return round((chi2 - df) / (2 * df) ** 0.5, 2), df


def reference_sampler(draft, q, p, gen):
    """The rule in torch. draft (N, K), q (N, K, V) or None (one-hot), p (N, K, V). -> (N, K) tokens, -1 after a rejection."""
    n, k, v = p.shape
    out = torch.full((n, k), -1, dtype=torch.int64, device=p.device)
    alive = torch.ones(n, dtype=torch.bool, device=p.device)
    for j in range(k):
        x = draft[:, j]
        px = p[:, j].gather(1, x.view(-1, 1)).flatten()
        qx = torch.ones_like(px) if q is None else q[:, j].gather(1, x.view(-1, 1)).flatten()
        u = torch.rand(n, device=p.device, generator=gen)
        ok = (qx > 0) & (px / qx >= u)
        if q is None:
            resid = p[:, j].clone()
            resid.scatter_(1, x.view(-1, 1), 0.0)
        else:
            resid = (p[:, j] - q[:, j]).clamp_min(0)
        noise = torch.empty_like(resid).exponential_(generator=gen)
        rec = (resid / noise).argmax(dim=-1)
        out[:, j] = torch.where(alive, torch.where(ok, x, rec), out[:, j])
        alive = alive & ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=300000)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--rows", type=int, default=48)
    ap.add_argument("--no-vllm", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(7)
    V, M, N, K = a.vocab, a.rows, a.requests, 2
    half = V // 2

    # 1. the list: 60 ids by priority, most of them in the lower slice; the upper slice needs filling
    priority = torch.cat([torch.randperm(half, generator=g)[:52], half + torch.randperm(half, generator=g)[:8]])
    priority = priority[torch.randperm(priority.numel(), generator=g)]
    parts = [frt_draft.rank_ids(priority, 0, half, M), frt_draft.rank_ids(priority, half, V, M)]
    for r, (ids, (lo, hi)) in enumerate(zip(parts, ((0, half), (half, V)))):
        listed = priority[(priority >= lo) & (priority < hi)][:M]
        assert ids.numel() == M and ids.unique().numel() == M and bool(((ids >= lo) & (ids < hi)).all())
        assert torch.equal(ids[: listed.numel()], listed)
    ids = torch.cat(parts).to(dev)
    print(f"1 rank_ids ok: {M} ids per slice, listed first ({int((priority < half).sum())} + {int((priority >= half).sum())} listed)")

    # target and drafter rows per position: the target has mass outside the list, the drafter is a noisy copy on it
    t_logits = torch.randn(K, V, generator=g) * 2.5
    t_logits[:, ids.cpu()] += 4.5  # most of the target's mass on the list, some outside
    p = torch.softmax(t_logits, -1).to(dev)
    d_logits = (t_logits[:, ids.cpu()] + torch.randn(K, ids.numel(), generator=g) * 1.0).to(dev)
    inside = p[:, ids].sum(-1)
    temperature = torch.ones(N, device=dev)
    torch.manual_seed(11)
    draws, dense = [], []
    for j in range(K):
        tok, q = frt_draft.sample(d_logits[j].expand(N, -1), ids, V, temperature, True)
        draws.append(tok); dense.append(q)
    q_ref = torch.softmax(d_logits, -1)
    # 2. the draws follow q; the dense rows are q on the list
    for j in range(K):
        qv = torch.zeros(V, device=dev).scatter_(0, ids, q_ref[j])
        z, df = z_score(draws[j], qv, V)
        row = dense[j][0]
        assert torch.allclose(row[ids], q_ref[j], atol=1e-6) and abs(float(row.sum()) - 1) < 1e-4
        assert float(dense[j].sum(-1).sub(1).abs().max()) < 1e-4 and int((row > 0).sum()) <= ids.numel()
        print(f"2 position {j + 1}: draws against q z = {z} (df {df}); dense q ok; target mass on the list {float(inside[j]):.3f}")
    draft = torch.stack(draws, 1)
    q = torch.stack(dense, 1)
    pN = p.unsqueeze(0).expand(N, -1, -1)

    def report(name, out):
        z1, df1 = z_score(out[:, 0], p[0], V)
        took = out[:, 1] >= 0
        z2, df2 = z_score(out[took, 1], p[1], V)
        acc1 = float(took.float().mean())
        print(f"{name}: position 1 z = {z1} (df {df1}); position 2 | first accepted z = {z2} (df {df2}, {int(took.sum())} requests); "
              f"first draft accepted {acc1:.3f}")
        return z1, z2, acc1

    gen = torch.Generator(device=dev).manual_seed(3)
    z1, z2, acc = report("3 torch rule, sampled drafts", reference_sampler(draft, q, pN, gen))
    expect = float(torch.minimum(p[0], torch.zeros(V, device=dev).scatter_(0, ids, q_ref[0])).sum())
    print(f"   expected first-draft acceptance sum min(p, q) = {expect:.3f}")
    assert abs(z1) < 5 and abs(z2) < 5 and abs(acc - expect) < 0.005
    arg = torch.stack([frt_draft.sample(d_logits[j].expand(N, -1), ids, V, None, False)[0] for j in range(K)], 1)
    z1, z2, _ = report("3 torch rule, argmax drafts", reference_sampler(arg, None, pN, gen))
    assert abs(z1) < 5 and abs(z2) < 5
    wrong = torch.stack([frt_draft.sample(d_logits[j].expand(N, -1) * 0.3, ids, V, temperature, True)[0] for j in range(K)], 1)
    z1, _, _ = report("4 control, q not the one drawn from", reference_sampler(wrong, q, pN, gen))
    assert abs(z1) > 20
    z, _ = z_score(draft[:, 0], p[0], V)
    print(f"4 control, drafts always taken: position 1 z = {z}")
    assert abs(z) > 20

    if a.no_vllm:
        print("== ok (torch rule only)"); return
    from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID, rejection_sample

    def run(draft_tokens, probs):
        meta = types.SimpleNamespace(all_greedy=False, all_random=True, temperature=temperature, generators={})
        cu = torch.arange(1, N + 1, device=dev, dtype=torch.int32) * K
        target_logits = torch.log(pN.reshape(N * K, V)).contiguous()
        out = rejection_sample(draft_tokens.reshape(-1).to(torch.int32).contiguous(), [K] * N, K, cu,
                               None if probs is None else probs.reshape(N * K, V).contiguous(), target_logits,
                               torch.zeros(N, 1, dtype=torch.int32, device=dev), meta)
        out = out[:, :K].to(torch.int64)
        return torch.where(out == PLACEHOLDER_TOKEN_ID, torch.full_like(out, -1), out)

    z1, z2, acc = report("3 vLLM rejection_sample, sampled drafts", run(draft, q))
    assert abs(z1) < 5 and abs(z2) < 5 and abs(acc - expect) < 0.005
    z1, z2, _ = report("3 vLLM rejection_sample, argmax drafts", run(arg, None))
    assert abs(z1) < 5 and abs(z2) < 5
    z1, _, _ = report("4 vLLM control, q not the one drawn from", run(wrong, q))
    assert abs(z1) > 20

    # the list-only q (FRT_DRAFT_SPARSE): frt_draft.rejection_sample in place of vLLM's function, vLLM's kernels
    import vllm.v1.sample.rejection_sampler as module

    def run_sparse(draft_tokens, probs):
        meta = types.SimpleNamespace(all_greedy=False, all_random=True, temperature=temperature, generators={})
        cu = torch.arange(1, N + 1, device=dev, dtype=torch.int32) * K
        target_logits = torch.log(pN.reshape(N * K, V)).contiguous()
        out = frt_draft.rejection_sample(rejection_sample, module, ids, draft_tokens.reshape(-1).to(torch.int32).contiguous(),
                                         [K] * N, K, cu, probs.reshape(N * K, -1).contiguous(), target_logits,
                                         torch.zeros(N, 1, dtype=torch.int32, device=dev), meta)
        out = out[:, :K].to(torch.int64)
        return torch.where(out == PLACEHOLDER_TOKEN_ID, torch.full_like(out, -1), out)

    pairs = [frt_draft.sample(d_logits[j].expand(N, -1), ids, V, temperature, True, sparse=True) for j in range(K)]
    s_draft, s_q = torch.stack([t for t, _ in pairs], 1), torch.stack([x for _, x in pairs], 1)
    assert s_q.shape == (N, K, ids.numel())
    z1, z2, acc = report("3 list-only q, sampled drafts", run_sparse(s_draft, s_q))
    assert abs(z1) < 5 and abs(z2) < 5 and abs(acc - expect) < 0.005
    z1, _, _ = report("4 list-only q control, q not the one drawn from", run_sparse(wrong, s_q))
    assert abs(z1) > 20
    padded = s_draft.clone(); padded[: N // 2, 1] = -1  # a padded second draft is rejected, the token is still exact
    out = run_sparse(padded, s_q)
    z2, _ = z_score(out[: N // 2][out[: N // 2, 1] >= 0, 1], p[1], V)
    print(f"3 list-only q, padded second draft: position 2 z = {z2}")
    assert abs(z2) < 5
    print("== ok")


if __name__ == "__main__":
    main()
