"""Bit-for-bit comparison of two reference dumps (tools/dump_reference_openpi.py layout).

The determinism gate: the host's step run twice on one batch (two processes, the same arguments) must produce
identical dumps, or no comparison made in that environment is a verdict. Also the check that two forms of the host
which differ only in their schedule (gradient checkpointing on and off) compute the same step.

Compares every tensor of inputs, intermediates, activation gradients, parameter gradients, the parameters after the
first optimizer step, the optimizer states and the second step's losses, by their bytes; reports the first differing
tensors with their largest absolute difference.

Usage: python tools/compare_dumps.py A B [--batch-id <id>] [--runs 2]
Prints: verifier determinism: batch=<id> runs=<N> bitwise=<true|false>
"""

import argparse
import json
import pathlib
import sys

import torch
from safetensors import safe_open

SINGLE = ("inputs.safetensors", "intermediates.safetensors", "activation_grads.safetensors",
          "adam_state_step1.safetensors", "inputs_step2.safetensors", "losses_step2.safetensors")
SHARDED = ("grads", "params_step1")


def tensors(directory: pathlib.Path):
    """(group, name, file) for every tensor of the dump."""
    for fname in SINGLE:
        path = directory / fname
        if path.exists():
            with safe_open(str(path), "pt") as f:
                for key in f.keys():
                    yield fname, key, path
    for prefix in SHARDED:
        index = json.loads((directory / f"{prefix}.index.json").read_text())
        for key, shard in index.items():
            yield prefix, key, directory / shard


def load(path, key):
    with safe_open(str(path), "pt") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--batch-id", default=None, help="the batch's id in the receipt line (default: the dump's seed)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--show", type=int, default=12, help="differing tensors to list")
    args = ap.parse_args()
    a, b = pathlib.Path(args.a), pathlib.Path(args.b)
    meta_a = json.loads((a / "meta.json").read_text())
    meta_b = json.loads((b / "meta.json").read_text())
    batch_id = args.batch_id or f"seed{meta_a.get('seed')}_b{meta_a.get('batch_size')}"

    entries_a = {(g, k): p for g, k, p in tensors(a)}
    entries_b = {(g, k): p for g, k, p in tensors(b)}
    only_a = sorted(set(entries_a) - set(entries_b))
    only_b = sorted(set(entries_b) - set(entries_a))
    differing, compared = [], 0
    by_group = {}
    for key in sorted(set(entries_a) & set(entries_b)):
        ta, tb = load(entries_a[key], key[1]), load(entries_b[key], key[1])
        compared += 1
        group = by_group.setdefault(key[0], [0, 0])
        group[0] += 1
        same = (ta.dtype == tb.dtype and ta.shape == tb.shape
                and torch.equal(ta.contiguous().view(torch.uint8), tb.contiguous().view(torch.uint8)))
        if not same:
            group[1] += 1
            diff = float("nan")
            if ta.shape == tb.shape and ta.is_floating_point():
                diff = float((ta.double() - tb.double()).abs().max())
            differing.append((key, str(ta.dtype), tuple(ta.shape), diff))
    scalars = ("losses_after_forward_mean", "grad_total_norm_torch", "losses_after_forward_step2_mean", "lr_step0")
    scalar_diff = {k: (meta_a.get(k), meta_b.get(k)) for k in scalars if meta_a.get(k) != meta_b.get(k)}
    bitwise = not differing and not only_a and not only_b and not scalar_diff

    print(f"A {a}  B {b}")
    print(f"tensors compared {compared}, differing {len(differing)}, only in A {len(only_a)}, only in B {len(only_b)}")
    for group, (n, d) in sorted(by_group.items()):
        print(f"  {group:32s} {n:5d} tensors, {d:5d} differ")
    for (group, name), dtype, shape, diff in differing[: args.show]:
        print(f"  differs: {group}:{name} {dtype} {list(shape)} max|a-b| {diff:.3e}")
    for k, (va, vb) in scalar_diff.items():
        print(f"  scalar differs: {k} {va!r} vs {vb!r}")
    shown = ("gradient_checkpointing", "float32_matmul_precision", "cudnn_allow_tf32", "device", "duplicate_batch",
             "perturb_seed")
    for k in shown:
        if meta_a.get(k) is not None or meta_b.get(k) is not None:
            print(f"  meta {k}: {meta_a.get(k)!r} | {meta_b.get(k)!r}")
    print(f"verifier determinism: batch={batch_id} runs={args.runs} bitwise={'true' if bitwise else 'false'}")
    return 0 if bitwise else 1


if __name__ == "__main__":
    sys.exit(main())
