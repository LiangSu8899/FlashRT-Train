"""Gradient accumulation of the on-policy update: the host's `.grad +=`, checked bit for bit.

`Trainer.set_gradient_accumulation(True)` makes every backward add its gradients to a running sum, which the optimizer
step and `read_grad` then use, and `zero_gradients()` starts a new sum. A host that averages a global batch over several
micro-batches (PPO over a rollout too large for one backward) scales its loss by their number and steps once.

This tool runs two updates A and B on their own and reads their gradients, then checks that
  * a sum of one backward is that backward's gradient (every bit, signed zeros included),
  * the sum of A then B is `gA + gB` formed by torch in each gradient's dtype,
  * `zero_gradients()` starts over, and turning accumulation off returns to the last backward's gradient,
  * the norm the optimizer step reports is the norm of the sum,
and reports what one optimizer step moves: the share of the trained elements whose stored value changed, by dtype (at a
small learning rate a bf16 parameter stepped in place moves only where the step exceeds half its spacing; an fp32
master moves always and the stored bf16 value follows when the master crosses a rounding boundary).

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_accumulation.py \
        --checkpoint model.safetensors [--adamw fused_fp32_master] [--lr 5e-6] [--width 8]
"""

import argparse
import json
import sys

import numpy as np
import torch

ACTION_DIM = 32
TORCH_DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--text-tokens", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--adamw", default="foreach", choices=["foreach", "fused_bf16", "fused_fp32_master"])
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--steps", type=int, default=1, help="optimizer steps for the moved-elements reading")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--arena-gib", type=float, default=16.0)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def observation(width, text_tokens, seed, device):
    g = torch.Generator().manual_seed(seed)
    images = [(torch.randint(0, 256, (width, 3, 224, 224), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0)
              .to(device, torch.bfloat16).contiguous() for _ in range(3)]
    tokens = torch.randint(1, 257152, (width, text_tokens), generator=g)
    mask = torch.zeros(width, text_tokens, dtype=torch.bool)
    for b in range(width):
        mask[b, : text_tokens - 5 * (b % 8)] = True
    return images, (tokens * mask).to(device).contiguous(), mask.numpy().astype(np.uint8)


def main():
    args = parse()
    from flashrt_train.native import Trainer

    device = torch.device("cuda")
    trainer = Trainer(args.checkpoint, objective="policy", gemm_algo="invariant", max_grad_norm=1.0, device=0, adamw=args.adamw,
                      text_tokens=args.text_tokens, suffix_len=args.horizon, frozen=["paligemma."],
                      arena_bytes=int(args.arena_gib * (1 << 30)))
    trained = [p for p in trainer.params() if p.grad is not None]
    W = args.width
    g = torch.Generator().manual_seed(args.seed)

    def update(seed):
        """One update's forward and backward on its own observation; the inputs stay alive in the returned tuple."""
        images, tokens, mask = observation(W, args.text_tokens, seed, device)
        trainer.policy_prefix(images, tokens, mask)
        gg = torch.Generator().manual_seed(seed + 7)
        x = torch.randn(W, args.horizon, ACTION_DIM, generator=gg).to(device)
        t = torch.rand(W, generator=gg).numpy().astype(np.float32) * 0.8 + 0.1
        v = torch.empty_like(x)
        trainer.policy_forward_kept(x, t, v)
        cot = (torch.randn(W, args.horizon, ACTION_DIM, generator=gg) / (W * args.horizon * ACTION_DIM)).to(device).contiguous()
        trainer.policy_backward(cot)
        trainer.policy_release()
        return images, tokens, x, cot

    def grads():
        out = []
        for p in trained:
            t = torch.empty(p.shape, dtype=TORCH_DTYPE[p.dtype], device=device)
            trainer.read_grad(p.index, t)
            out.append(t)
        return out

    def values():
        out = []
        for p in trained:
            t = torch.empty(p.shape, dtype=TORCH_DTYPE[p.dtype], device=device)
            trainer.read_param(p.index, t)
            out.append(t)
        return out

    def bits(t):
        return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)

    def differing(a, b):
        return sum(int((bits(x) != bits(y)).sum()) for x, y in zip(a, b))

    elements = sum(t.numel() for t in values())
    failures, rows = 0, []

    def gate(name, got, want):
        nonlocal failures
        d = differing(got, want)
        failures += d != 0
        rows.append({"gate": name, "differing": d, "elements": elements})
        print(f"{name}: {d} of {elements} gradient elements differ{'' if d == 0 else '   <-- FAIL'}", flush=True)

    update(11)
    gA = grads()
    update(23)
    gB = grads()
    want = [a + b for a, b in zip(gA, gB)]  # torch's add in the gradient's dtype: what `.grad += new` stores

    trainer.set_gradient_accumulation(True)
    trainer.zero_gradients()
    update(11)
    gate("a sum of one backward is that backward", grads(), gA)
    update(23)
    acc = grads()
    gate("the sum of two backwards is torch's gA + gB", acc, want)
    trainer.zero_gradients()
    update(23)
    gate("zero_gradients starts a new sum", grads(), gB)
    update(11)
    gate("the sum does not depend on the order's operands (gB + gA)", grads(), want)

    # the optimizer step on the sum: its reported norm, and what it moves
    before = values()
    result = trainer.optimizer_step(args.lr)
    norm = float(torch.sqrt(sum((t.double() ** 2).sum() for t in want)))
    rel = abs(result.grad_total_norm - norm) / norm
    print(f"optimizer step on the sum: reported gradient norm {result.grad_total_norm:.6e}, the sum's norm {norm:.6e} (relative difference {rel:.1e})")
    for _ in range(args.steps - 1):
        trainer.zero_gradients()
        update(11)
        update(23)
        trainer.optimizer_step(args.lr)
    after = values()
    moved = {}
    for p, a, b in zip(trained, before, after):
        m = moved.setdefault(p.dtype, [0, 0])
        m[0] += int((bits(a) != bits(b)).sum())
        m[1] += a.numel()
    for dt, (m, n) in sorted(moved.items()):
        print(f"after {args.steps} step(s) at lr {args.lr:g} with adamw={args.adamw}: {m} of {n} {dt} elements changed = {100.0 * m / n:.2f}%")
    rows.append({"adamw": args.adamw, "lr": args.lr, "steps": args.steps, "moved": {k: v for k, v in moved.items()},
                 "reported_norm": result.grad_total_norm, "sum_norm": norm})

    trainer.set_gradient_accumulation(False)
    update(23)
    after_off = grads()
    update(23)
    gate("off: read_grad is the last backward's (repeatable after the step)", grads(), after_off)

    if args.json:
        with open(args.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("FAIL" if failures else "PASS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
