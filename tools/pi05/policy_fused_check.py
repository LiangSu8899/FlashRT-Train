"""The rollout's fused evaluation against the call-by-call one: the same bits, and what it saves by width.

A rollout's velocity evaluations run the action expert with the elementwise work between its products fused into one
launch each, and with the conditioning of the whole schedule computed once (`Step::policy_conditions`). This tool holds
one trainer of each form (`FRT_TRAIN_POLICY_FUSED` = 0 and 1, read when a trainer is built) and checks that, on the
same observation and noise, the two return the same actions and the same trace bit for bit: the ODE and the stochastic
sampler, eager and as a device graph, the scheduled sampler, a single evaluation at per-sample times, and the rollout
after an optimizer step. Then it times the two forms at each width (the median of `--repeats` rollouts).

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_fused_check.py \
        --checkpoint model.safetensors --widths 1 2 8 32 [--horizon 10 --cameras 2 --text-tokens 48] [--json out.jsonl]
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

ACTION_DIM = 32


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 8, 32])
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--cameras", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--text-tokens", type=int, default=200)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--arena-gib", type=float, default=12.0)
    ap.add_argument("--no-gates", action="store_true", help="timing only")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def observation(args, width, seed, device):
    g = torch.Generator().manual_seed(seed)
    images = [(torch.randint(0, 256, (width, 3, 224, 224), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0)
              .to(device, torch.bfloat16).contiguous() for _ in range(args.cameras)]
    tokens = torch.randint(1, 257152, (width, args.text_tokens), generator=g)
    mask = torch.zeros(width, args.text_tokens, dtype=torch.bool)
    for b in range(width):
        mask[b, : max(4, args.text_tokens * 4 // 5 - (args.text_tokens // 12) * (b % 8))] = True
    return images, (tokens * mask).to(device).contiguous(), mask.numpy().astype(np.uint8)


def main():
    args = parse()
    from flashrt_train.native import Trainer

    device = torch.device("cuda")

    def build(fused):
        os.environ["FRT_TRAIN_POLICY_FUSED"] = "1" if fused else "0"
        return Trainer(args.checkpoint, objective="policy", gemm_algo=args.gemm_algo, max_grad_norm=1.0, device=0, frozen=["paligemma."],
                       text_tokens=args.text_tokens, suffix_len=args.horizon, cameras=args.cameras, arena_bytes=int(args.arena_gib * (1 << 30)))

    plain, fused = build(False), build(True)
    sigma = np.asarray([args.sigma] * (args.steps - 1) + [0.0], dtype=np.float32)
    rows, failures = [], 0

    def rollout(trainer, noise, eps, trace):
        W = noise.shape[0]
        actions = torch.empty_like(noise)
        tx = torch.empty(args.steps, W, args.horizon, ACTION_DIM, device=device) if trace else None
        tv = torch.empty_like(tx) if trace else None
        trainer.policy_sample(noise, actions, steps=args.steps, sigma=sigma if eps is not None else None, step_noise=eps, trace_x=tx, trace_v=tv)
        return actions, tx, tv

    def gate(name, got, want):
        nonlocal failures
        d = sum(int((x != y).sum()) for x, y in zip(got, want) if x is not None)
        total = sum(x.numel() for x in want if x is not None)
        bad = d != 0 or not all(bool(torch.isfinite(x).all()) for x in want if x is not None)
        failures += bad
        print(f"[{'FAIL' if bad else 'PASS'}] {name}: {d} of {total} elements differ", flush=True)

    for W in args.widths:
        g = torch.Generator().manual_seed(args.seed + W)
        noise = torch.randn(W, args.horizon, ACTION_DIM, generator=g).to(device)
        eps = torch.randn(args.steps, W, args.horizon, ACTION_DIM, generator=g).to(device)
        obs = observation(args, W, args.seed, device)
        for t in (plain, fused):
            t.set_policy_graph(False)
            t.policy_prefix(*obs)
        if not args.no_gates:
            for name, (e, trace) in {"the stochastic sampler with its trace": (eps, True), "the ODE sampler": (None, False)}.items():
                want = rollout(plain, noise, e, trace)
                gate(f"width {W}, {name}, eager: fused vs call by call", rollout(fused, noise, e, trace), want)
                fused.set_policy_graph(True)
                rollout(fused, noise, e, trace)           # eager at this layout
                first = rollout(fused, noise, e, trace)   # the capture and its first replay
                gate(f"width {W}, {name}, as a graph: the first replay vs call by call", first, want)
                gate(f"width {W}, {name}, as a graph: a later replay vs call by call", rollout(fused, noise, e, trace), want)
                fused.set_policy_graph(False)
            # the scheduled sampler on its own times and coefficients
            lin = np.linspace(1.0, 1.0 / args.steps, args.steps, dtype=np.float32)
            ca = (1.0 - 0.3 / args.steps * np.arange(1, args.steps + 1)).astype(np.float32)
            cb = (-0.9 / args.steps * np.ones(args.steps)).astype(np.float32)
            out = []
            for t in (plain, fused):
                acts = torch.empty_like(noise)
                tx = torch.empty(args.steps, W, args.horizon, ACTION_DIM, device=device)
                tv = torch.empty_like(tx)
                t.policy_sample_schedule(noise, acts, times=lin, a=ca, b=cb, sigma=sigma, step_noise=eps, trace_x=tx, trace_v=tv)
                out.append((acts, tx, tv))
            gate(f"width {W}, the scheduled sampler: fused vs call by call", out[1], out[0])
            # one evaluation at a time of its own per sample
            times = np.linspace(0.05, 0.95, W, dtype=np.float32)
            vs = []
            for t in (plain, fused):
                v = torch.empty_like(noise)
                t.policy_velocity(noise, times, v)
                vs.append((v,))
            gate(f"width {W}, one evaluation at per-sample times: fused vs call by call", vs[1], vs[0])
            # an optimizer step on both, the same one: the graph and the shared conditioning must read the new weights
            fused.set_policy_graph(True)
            rollout(fused, noise, eps, True)
            before = rollout(fused, noise, eps, True)
            for t in (plain, fused):
                v = torch.empty_like(noise)
                t.policy_forward_kept(noise, np.full(W, 0.5, dtype=np.float32), v)
                t.policy_backward(torch.ones_like(v).contiguous())
                t.optimizer_step(1e-4)
                t.policy_prefix(*obs)
            after = rollout(fused, noise, eps, True)
            fused.set_policy_graph(False)
            gate(f"width {W}, after an optimizer step: the fused graph vs call by call", after, rollout(plain, noise, eps, True))
            if float((after[0] - before[0]).abs().max()) == 0.0:
                failures += 1
                print(f"[FAIL] width {W}: the optimizer step did not move the actions", flush=True)

        def timed(trainer, graph):
            trainer.set_policy_graph(graph)
            for _ in range(3):
                rollout(trainer, noise, None, False)
            times = []
            for _ in range(args.repeats):
                trainer.synchronize()
                t0 = time.perf_counter()
                rollout(trainer, noise, None, False)
                trainer.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            trainer.set_policy_graph(False)
            return statistics.median(times)

        # interleaved, the graph form first: the form a rollout runs
        ms = {(name, graph): timed(t, graph) for graph in (True, False) for name, t in (("plain", plain), ("fused", fused))}
        for t in (plain, fused):
            t.policy_release()
        row = {"width": W, "horizon": args.horizon, "cameras": args.cameras, "steps": args.steps, "gemm_algo": args.gemm_algo,
               "graph_plain_ms": ms[("plain", True)], "graph_fused_ms": ms[("fused", True)], "eager_plain_ms": ms[("plain", False)],
               "eager_fused_ms": ms[("fused", False)]}
        rows.append(row)
        print(f"width {W}: {args.steps} steps as a graph {row['graph_plain_ms']:.2f} -> {row['graph_fused_ms']:.2f} ms "
              f"({row['graph_plain_ms'] / row['graph_fused_ms']:.2f}x); eager {row['eager_plain_ms']:.2f} -> {row['eager_fused_ms']:.2f} ms "
              f"({row['eager_plain_ms'] / row['eager_fused_ms']:.2f}x)", flush=True)
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps(row) + "\n")
    if not args.no_gates:
        print("POLICY FUSED CHECK " + ("PASS" if failures == 0 else f"FAIL ({failures})"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
