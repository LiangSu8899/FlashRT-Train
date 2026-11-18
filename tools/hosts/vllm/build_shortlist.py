"""The short list of the vocabulary for the drafter (flashrt_train/hosts/vllm/frt_draft.py): token ids by how often
recorded rollouts generated them. CPU.

  build_shortlist.py --out list.pt <trace dir ...> [--then <trace dir ...>]

A trace directory holds one torch file per trajectory with "responses" (token ids after the first prompt) and
"response_mask" (1 where the model generated the token).

The ids of the first group of trace directories by generated count, then the ids only the second group generated, by
their count there (a wider policy's vocabulary as a fallback). The file: {"ids", "counts" (in the first group),
"generated" (tokens counted per group), "sources"}.
"""
import argparse
import glob
import os

import torch


def count(dirs, vocab):
    c = torch.zeros(vocab, dtype=torch.int64)
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.pt"))):
            t = torch.load(f, map_location="cpu")
            r = t["responses"]
            gen = r[t["response_mask"][: r.numel()].bool()].to(torch.int64)
            c += torch.bincount(gen, minlength=vocab)[:vocab]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", nargs="+")
    ap.add_argument("--then", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=248320)
    a = ap.parse_args()
    c1, c2 = count(a.first, a.vocab), count(a.then, a.vocab)
    o1 = torch.argsort(c1, descending=True, stable=True)
    o1 = o1[c1[o1] > 0]
    only2 = (c2 > 0) & (c1 == 0)
    o2 = torch.argsort(c2 * only2, descending=True, stable=True)[: int(only2.sum())]
    ids = torch.cat([o1, o2])
    torch.save({"ids": ids, "counts": c1[ids], "generated": [int(c1.sum()), int(c2.sum())], "sources": [a.first, a.then]}, a.out)
    cum = torch.cumsum(c1[o1], 0).double() / max(int(c1.sum()), 1)
    half = a.vocab // 2
    print({"ids": int(ids.numel()), "from_first": int(o1.numel()), "generated": [int(c1.sum()), int(c2.sum())],
           "first_group_mass_in_top": {n: round(float(cum[min(n, cum.numel()) - 1]), 5) for n in (1024, 2048, 4096, 8192)},
           "first_group_ids_below_half_vocab": int((o1 < half).sum()), "above": int((o1 >= half).sum())})


if __name__ == "__main__":
    main()
