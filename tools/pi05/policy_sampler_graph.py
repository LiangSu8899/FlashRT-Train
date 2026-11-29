"""The rollout's sampler as a device graph: the same bits, and what it saves by width.

`Trainer.set_policy_graph(True)` captures the velocity steps of `policy_sample` once per layout and replays them. This
tool checks that a replayed rollout is the eager rollout bit for bit (actions and trace; the ODE and the stochastic
sampler; the first replay and a later one; after an optimizer step, which the graph must see through the parameter
buffers it reads; on a new observation of the same batch), then times the two at each width. It also gates the
scheduled sampler (`policy_sample_schedule`: equal to `policy_sample` on its schedule, and its mean equal to the host's
a * x + b * v) and the prefix feature's independence of the batch.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_sampler_graph.py \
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

        # the prefix as a graph (with the sampler's): two observations of one layout taking turns, each prefix's
        # records, feature and rollout against the eager ones. The first call at the layout is eager, the second
        # captures, the later ones replay; the masks are the layout, the images and the ids are the call's.
        def prefix_and_rollout(obs):
            trainer.policy_prefix(*obs)
            # zeros: a record's length is rounded up to 64 bytes and the export leaves the padding as it finds it
            records = torch.zeros(W, trainer.policy_record_bytes(), dtype=torch.uint8, device=device)
            trainer.policy_export(records)
            feature = torch.empty(W, trainer.policy_feature_dim(), device=device)
            trainer.policy_prefix_features(feature)
            return (records, feature, *rollout(noise, eps, True))

        trainer.set_policy_graph(False)
        want_prefix = {"a": prefix_and_rollout(obs_a), "b": prefix_and_rollout(obs_b)}
        trainer.set_policy_graph(True)
        for i, name in enumerate("ababa"):
            got = prefix_and_rollout(obs_a if name == "a" else obs_b)
            kind = "the eager call" if i == 0 else "the capture" if i == 1 else "a replay"
            gate(f"width {W}: prefix call {i + 1} at a layout ({kind}), observation {name}: records, feature and rollout vs eager", got, want_prefix[name])
        trainer.set_policy_graph(False)
        trainer.policy_prefix(*obs_b)  # the observation the checks below continue from

        # the scheduled sampler: with a = 1, b = dt on policy_sample's own times it is policy_sample; with other
        # coefficients its deterministic steps are a * x + b * v as the host forms it in fp32
        trainer.set_policy_graph(False)
        dt = np.float32(-1.0) / np.float32(args.steps)
        ts, t = [], np.float32(1.0)
        for _ in range(args.steps):
            ts.append(t)
            t = np.float32(t + dt)
        ts = np.asarray(ts, dtype=np.float32)
        ones, dts = np.ones(args.steps, dtype=np.float32), np.full(args.steps, dt, dtype=np.float32)
        plain = rollout(noise, eps, True)
        acts = torch.empty_like(noise)
        tx, tv = torch.empty_like(plain[1]), torch.empty_like(plain[2])
        trainer.policy_sample_schedule(noise, acts, times=ts, a=ones, b=dts, sigma=sigma, step_noise=eps, trace_x=tx, trace_v=tv)
        gate(f"width {W}: the scheduled sampler at a = 1, b = dt vs policy_sample", (acts, tx, tv), plain)
        lin = np.linspace(1.0, 1.0 / args.steps, args.steps, dtype=np.float32)   # a mixing schedule on linspace times
        ca = (1.0 - 0.3 / args.steps * np.arange(1, args.steps + 1)).astype(np.float32)
        cb = (-0.9 / args.steps * np.ones(args.steps)).astype(np.float32)
        trainer.policy_sample_schedule(noise, acts, times=lin, a=ca, b=cb, trace_x=tx, trace_v=tv)
        host_next = torch.stack([float(ca[k]) * tx[k] + float(cb[k]) * tv[k] for k in range(args.steps)])
        engine_next = torch.cat([tx[1:], acts[None]])
        gate(f"width {W}: the scheduled step's mean vs a * x + b * v formed on the host", (engine_next,), (host_next,))
        # the prefix feature: a sample's feature alone is its feature in the batch
        feat = torch.empty(W, trainer.policy_feature_dim(), device=device)
        trainer.policy_prefix_features(feat)
        if W > 1:
            alone = torch.empty(1, trainer.policy_feature_dim(), device=device)
            last = W - 1
            trainer.policy_prefix([img[last:last + 1].contiguous() for img in obs_b[0]], obs_b[1][last:last + 1].contiguous(), obs_b[2][last:last + 1])
            trainer.policy_prefix_features(alone)
            gate(f"width {W}: the prefix feature of a sample alone vs in the batch", (alone,), (feat[last:last + 1],))
            trainer.policy_prefix(*obs_b)
        if not bool(torch.isfinite(feat).all()) or float(feat.abs().max()) == 0.0:
            failures += 1
            print(f"[FAIL] width {W}: the prefix feature is not finite or is zero", flush=True)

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
