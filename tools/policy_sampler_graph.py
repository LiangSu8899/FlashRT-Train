"""The rollout's sampler as a device graph: the same bits, and what it saves by width.

`Trainer.set_policy_graph(True)` captures the velocity steps of `policy_sample` once per layout and replays them. This
tool checks that a replayed rollout is the eager rollout bit for bit (actions and trace; the ODE and the stochastic
sampler; the first replay and a later one; after an optimizer step, which the graph must see through the parameter
buffers it reads; on a new observation of the same batch), then times the two at each width.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/policy_sampler_graph.py \
        --checkpoint model.safetensors --widths 1 2 8 32 [--json out.jsonl]
"""

import argparse
import json
import statistics
import sys
import time

import numpy as np
import torch

HORIZON, ACTION_DIM, TEXT_TOKENS = 50, 32, 200


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 8, 32])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--arena-gib", type=float, default=24.0)
    ap.add_argument("--adapter", default=None, help="a PEFT LoRA adapter directory: the adapter trains instead of the action expert")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def observation(width, seed, device):
    g = torch.Generator().manual_seed(seed)
    images = [(torch.randint(0, 256, (width, 3, 224, 224), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0)
              .to(device, torch.bfloat16).contiguous() for _ in range(3)]
    tokens = torch.randint(1, 257152, (width, TEXT_TOKENS), generator=g)
    mask = torch.zeros(width, TEXT_TOKENS, dtype=torch.bool)
    for b in range(width):
        mask[b, : 160 - 17 * (b % 8)] = True
    return images, (tokens * mask).to(device).contiguous(), mask.numpy().astype(np.uint8)


def main():
    args = parse()
    from flashrt_train.native import Trainer

    device = torch.device("cuda")
    form = {"adapter": args.adapter} if args.adapter else {"frozen": ["paligemma."]}
    trainer = Trainer(args.checkpoint, objective="policy", gemm_algo="invariant", max_grad_norm=1.0, device=0,
                      arena_bytes=int(args.arena_gib * (1 << 30)), **form)
    sigma = np.asarray([args.sigma] * (args.steps - 1) + [0.0], dtype=np.float32)
    rows, failures = [], 0

    def rollout(noise, eps, trace):
        W = noise.shape[0]
        actions = torch.empty_like(noise)
        tx = torch.empty(args.steps, W, HORIZON, ACTION_DIM, device=device) if trace else None
        tv = torch.empty_like(tx) if trace else None
        trainer.policy_sample(noise, actions, steps=args.steps, sigma=sigma if eps is not None else None, step_noise=eps, trace_x=tx, trace_v=tv)
        return actions, tx, tv

    def differing(a, b):
        return sum(int((x != y).sum()) for x, y in zip(a, b) if x is not None)

    def gate(name, got, want):
        nonlocal failures
        d = differing(got, want)
        total = sum(x.numel() for x in want if x is not None)
        failures += d != 0
        print(f"[{'PASS' if d == 0 else 'FAIL'}] {name}: {d} of {total} elements differ", flush=True)
        return d

    for W in args.widths:
        g = torch.Generator().manual_seed(args.seed + W)
        noise = torch.randn(W, HORIZON, ACTION_DIM, generator=g).to(device)
        eps = torch.randn(args.steps, W, HORIZON, ACTION_DIM, generator=g).to(device)
        obs_a, obs_b = observation(W, args.seed, device), observation(W, args.seed + 1, device)
        cases = {"sde+trace": (eps, True), "ode": (None, False)}
        want = {}
        trainer.set_policy_graph(False)
        trainer.policy_prefix(*obs_a)
        for name, (e, trace) in cases.items():
            want[name] = rollout(noise, e, trace)
        trainer.set_policy_graph(True)
        for name, (e, trace) in cases.items():
            rollout(noise, e, trace)                      # eager at this layout
            first = rollout(noise, e, trace)              # the capture and its first replay
            later = rollout(noise, e, trace)
            gate(f"width {W}, {name}: first replay vs eager", first, want[name])
            gate(f"width {W}, {name}: a later replay vs eager", later, want[name])
        # another observation of the same batch: the graph reads the new prefix where the old one was
        trainer.policy_prefix(*obs_b)
        got = rollout(noise, eps, True)
        trainer.set_policy_graph(False)
        gate(f"width {W}: replay on a new observation vs eager", got, rollout(noise, eps, True))
        # an optimizer step between rollouts: the graph must run on the updated parameters
        trainer.set_policy_graph(True)
        rollout(noise, eps, True)
        before = rollout(noise, eps, True)
        v = torch.empty_like(noise)
        t = np.full(W, 0.5, dtype=np.float32)
        trainer.policy_forward_kept(noise, t, v)
        trainer.policy_backward(torch.ones_like(v).contiguous())
        trainer.optimizer_step(1e-4)
        trainer.policy_prefix(*obs_b)
        after_graph = rollout(noise, eps, True)
        trainer.set_policy_graph(False)
        after_eager = rollout(noise, eps, True)
        gate(f"width {W}: replay after an optimizer step vs eager", after_graph, after_eager)
        moved = float((after_eager[0] - before[0]).abs().max())
        if moved == 0.0:
            failures += 1
            print(f"[FAIL] width {W}: the optimizer step did not move the actions", flush=True)

        def timed(graph):
            trainer.set_policy_graph(graph)
            for _ in range(3):
                rollout(noise, eps, True)
            times = []
            for _ in range(args.repeats):
                trainer.synchronize()
                t0 = time.perf_counter()
                rollout(noise, eps, True)
                trainer.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            return statistics.median(times)

        eager_ms, graph_ms = timed(False), timed(True)
        trainer.policy_release()
        print(f"width {W}: ten steps eager {eager_ms:.1f} ms, as a graph {graph_ms:.1f} ms ({eager_ms / graph_ms:.2f}x); "
              f"per step {eager_ms / args.steps:.2f} -> {graph_ms / args.steps:.2f} ms", flush=True)
        rows.append({"width": W, "steps": args.steps, "form": "lora" if args.adapter else "expert", "sampler_eager_ms": eager_ms,
                     "sampler_graph_ms": graph_ms})
    if args.json:
        with open(args.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("SAMPLER_GRAPH", "PASS" if failures == 0 else "FAIL", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
