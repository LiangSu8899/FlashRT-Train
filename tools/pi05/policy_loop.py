"""The on-policy loop on one arithmetic: rollout, replay, update, rollout.

A flow-SDE rollout turns every denoising step into a Gaussian transition around x + dt * v(x, t); an on-policy update
(PPO style) recomputes v for the recorded transitions in minibatches and weighs its gradient by the ratio of the new
transition probability to the rollout's. Before the first update that ratio is 1 by definition; it is 1 in practice
only if the recomputation is the rollout's arithmetic.

The engine arm drives FlashRT-Train's policy API (flashrt_train.native.Trainer, objective "policy", gemm_algo
"invariant"): `policy_prefix` + `policy_sample` roll out at width W with a recorded trace; `policy_forward` recomputes
the transitions in shuffled minibatches of another size and the tool counts the velocity elements that differ from the
trace (the gate: none, so every log-ratio is exactly 0); `policy_forward` / `policy_backward` / `optimizer_step` then
take the updates from a host-side PPO surrogate, and the next rollout runs on the updated weights with nothing copied.

The update runs two ways. "kept": the rollout's prefix (every layer's keys and values) is exported once as records,
the replay buffer's share of an observation, and every update imports the records of its transitions and runs the
action expert alone, forward and backward (`policy_export` / `policy_import` / `policy_forward_kept`): the forms that
freeze the prefix never run the vision tower and the language model a second time. "recomputed": the update takes the
observation again and runs the whole forward (`policy_forward`), the way that also serves forms that train the prefix.
Both give the rollout's bits.

With `--host` the same loop runs over openpi's `PI0Pytorch` in the same process and window (its `denoise_step` on its
`sample_actions` schedule with the SDE step, its autograd, torch AdamW), both ways too (the kept prefix is the host's
own key/value cache, selected per minibatch): the replay differences and the log-ratio they cause, the times of the
rollout and of the update, and the engine's gradients next to the host's for the same cotangent. The loop around the
host's model is this tool's, not the host's: openpi ships no on-policy trainer.

    PYTHONPATH=<repo>[:<openpi>/src] FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_loop.py \
        --checkpoint model.safetensors --width 16 --minibatch 8 [--form expert|lora --adapter <peft dir>] [--host] [--json out.jsonl]
"""

import argparse
import json
import math
import pathlib
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "hosts" / "openpi"))  # the host's model for --host
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

HORIZON, ACTION_DIM, TEXT_TOKENS = 50, 32, 200


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--width", type=int, default=16, help="rollout batch (environments)")
    ap.add_argument("--minibatch", type=int, default=8, help="transitions per update")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.1, help="transition noise of every step but the last (deterministic)")
    ap.add_argument("--form", choices=("expert", "lora"), default="expert", help="what trains: the action expert, or a PEFT adapter")
    ap.add_argument("--adapter", default=None, help="PEFT adapter directory (form lora)")
    ap.add_argument("--updates", type=int, default=8, help="minibatch updates timed")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2, help="PPO clip range")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--cameras", type=int, default=3, choices=(1, 2, 3), help="camera slots the engine runs (the host arm needs 3)")
    ap.add_argument("--arena-gib", type=float, default=24.0)
    ap.add_argument("--repeats", type=int, default=3, help="timed rollouts per arm (the median is read)")
    ap.add_argument("--host", action="store_true", help="also run the loop in openpi's PI0Pytorch")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def synthetic(width, seed, valid_tokens, device):
    """Observations as tools/hosts/openpi/dump_reference_openpi.py makes them (the same draws), plus the rollout's noises."""
    g = torch.Generator().manual_seed(seed)
    images = [(torch.randint(0, 256, (width, 3, 224, 224), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0).to(device) for _ in range(3)]
    tokens = torch.randint(1, 257152, (width, TEXT_TOKENS), generator=g)
    mask = torch.zeros(width, TEXT_TOKENS, dtype=torch.bool)
    for b in range(width):
        mask[b, : max(16, valid_tokens - 17 * (b % 8))] = True
    tokens = (tokens * mask).to(device)
    state = torch.randn(width, ACTION_DIM, generator=g).to(device)
    noise = torch.randn(width, HORIZON, ACTION_DIM, generator=g).to(device)
    return {"images": images, "tokens": tokens, "mask": mask, "state": state, "noise": noise}


def schedule(steps):
    """The sampler's times: t from 1 in fp32 steps of dt = -1 / steps, as the host accumulates them."""
    dt = np.float32(-1.0) / np.float32(steps)
    ts, t = [], np.float32(1.0)
    for _ in range(steps):
        ts.append(t)
        t = np.float32(t + dt)
    return np.asarray(ts, dtype=np.float32), float(dt)


def log_prob(v, x, x_next, sigma, dt):
    """log N(x_next; x + dt v, sigma^2) summed over a transition's elements (up to the constant): [batch]."""
    z = (x_next - (x + dt * v)) / sigma
    return -0.5 * z.pow(2).sum(dim=(1, 2))


def surrogate(v, v_old, x, x_next, sigma, dt, advantage, clip):
    ratio = torch.exp(log_prob(v, x, x_next, sigma, dt) - log_prob(v_old, x, x_next, sigma, dt))
    return -torch.min(ratio * advantage, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage).mean(), ratio


def minibatches(width, steps, size, seed):
    """Stochastic transitions (env, step) of a rollout, shuffled into minibatches (the last step is deterministic)."""
    pairs = [(i, s) for i in range(width) for s in range(steps - 1)]
    order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed)).tolist()
    return [[pairs[j] for j in order[lo:lo + size]] for lo in range(0, len(order) - size + 1, size)]


def gather(trace_x, trace_v, actions, chunk, ts):
    x = torch.stack([trace_x[s, i] for i, s in chunk]).contiguous()
    v_old = torch.stack([trace_v[s, i] for i, s in chunk]).contiguous()
    x_next = torch.stack([trace_x[s + 1, i] if s + 1 < trace_x.shape[0] else actions[i] for i, s in chunk]).contiguous()
    t = np.asarray([ts[s] for _, s in chunk], dtype=np.float32)
    idx = torch.tensor([i for i, _ in chunk], device=trace_x.device)
    return idx, x, v_old, x_next, t


def replay_report(name, differing, total, max_dv, log_ratios):
    lr = torch.cat(log_ratios).double()
    print(f"{name} replay: {differing} of {total} velocity elements differ from the rollout (max |dv| {max_dv:.3e}); log-ratio of a transition "
          f"before any update: rms {float(lr.pow(2).mean().sqrt()):.3e}, max |.| {float(lr.abs().max()):.3e} (ratio within "
          f"[{math.exp(float(lr.min())):.4f}, {math.exp(float(lr.max())):.4f}])", flush=True)
    return {"differing": int(differing), "elements": int(total), "max_abs_dv": float(max_dv), "log_ratio_rms": float(lr.pow(2).mean().sqrt()),
            "log_ratio_max_abs": float(lr.abs().max())}


# ---- engine arm ---------------------------------------------------------------------------------------------------
class EngineArm:
    name = "engine"

    def __init__(self, args, data):
        from flashrt_train.native import Trainer

        form = {"adapter": args.adapter} if args.form == "lora" else {"frozen": ["paligemma."]}
        self.trainer = Trainer(args.checkpoint, objective="policy", gemm_algo=args.gemm_algo, max_grad_norm=1.0, device=0, cameras=args.cameras,
                               arena_bytes=int(args.arena_gib * (1 << 30)), **form)
        self.images = [img.to(torch.bfloat16).contiguous() for img in data["images"][: args.cameras]]
        self.tokens = data["tokens"].contiguous()
        self.mask = data["mask"].numpy().astype(np.uint8)
        self.args = args
        self.kept = False
        self.records = None

    def rollout(self, noise, sigma, step_noise):
        W, S = noise.shape[0], len(sigma)
        actions = torch.empty_like(noise)
        trace_x = torch.empty(S, W, HORIZON, ACTION_DIM, device=noise.device)
        trace_v = torch.empty_like(trace_x)
        self.trainer.policy_prefix(self.images, self.tokens, self.mask)
        self.trainer.policy_sample(noise, actions, steps=S, sigma=sigma, step_noise=step_noise, trace_x=trace_x, trace_v=trace_v)
        if self.kept:  # the observation's prefix, for the replay buffer
            if self.records is None or self.records.shape[0] != W:
                self.records = torch.empty(W, self.trainer.policy_record_bytes(), dtype=torch.uint8, device=noise.device)
            self.trainer.policy_export(self.records)
        return actions, trace_x, trace_v

    def velocity(self, idx, x, t):
        """The update's forward for the transitions' samples; leaves the forward open for `backward`."""
        v = torch.empty_like(x)
        if self.kept:
            self._keep = (self.records[idx].contiguous(), x)
            self.trainer.policy_import(self._keep[0])
            self.trainer.policy_forward_kept(x, t, v)
        else:
            self._keep = ([img[idx].contiguous() for img in self.images], self.tokens[idx].contiguous(), self.mask[idx.cpu().numpy()], x)
            self.trainer.policy_forward(self._keep[0], self._keep[1], self._keep[2], x, t, v)
        return v

    def update(self, idx, x, v_old, x_next, t, sigma, dt, advantage, lr):
        v = self.velocity(idx, x, t)
        leaf = v.clone().requires_grad_(True)
        loss, ratio = surrogate(leaf, v_old, x, x_next, sigma, dt, advantage, self.args.clip)
        loss.backward()
        self._cotangent = leaf.grad.contiguous()
        self.trainer.policy_backward(self._cotangent)
        self.trainer.optimizer_step(lr)
        return float(loss), ratio.detach()

    def sync(self):
        self.trainer.synchronize()


# ---- host arm -----------------------------------------------------------------------------------------------------
class HostArm:
    name = "host"

    def __init__(self, args, data):
        from dump_reference_openpi import build_model, load_checkpoint
        from openpi.models import model as _model

        self.model, self.config = build_model(torch.device("cuda"))
        self.model.gradient_checkpointing_disable()
        load_checkpoint(self.model, args.checkpoint)
        self.model.eval()
        if args.form == "lora":
            raise SystemExit("the host arm runs the expert-only form")
        for name, p in self.model.named_parameters():
            if "paligemma." in name:
                p.requires_grad_(False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
        self.obs = _model.Observation(images={k: v for k, v in zip(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), data["images"])},
                                      image_masks={k: torch.ones(data["noise"].shape[0], dtype=torch.bool, device="cuda")
                                                   for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")},
                                      state=data["state"], tokenized_prompt=data["tokens"], tokenized_prompt_mask=data["mask"].to("cuda"))
        self.args = args
        self.kept = False
        self.cache = None

    @staticmethod
    def select_cache(pkv, idx):
        """The samples `idx` of the host's key/value cache (a list of per-layer pairs, or a transformers cache object)."""
        import copy

        if isinstance(pkv, (tuple, list)) and len(pkv) and isinstance(pkv[0], (tuple, list)):
            return type(pkv)(type(layer)(t[idx] for t in layer) for layer in pkv)
        if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
            out = copy.copy(pkv)
            out.key_cache = [k[idx] for k in pkv.key_cache]
            out.value_cache = [v[idx] for v in pkv.value_cache]
            return out
        if hasattr(pkv, "layers"):
            out = copy.copy(pkv)
            out.layers = []
            for layer in pkv.layers:
                picked = copy.copy(layer)
                picked.keys, picked.values = layer.keys[idx], layer.values[idx]
                out.layers.append(picked)
            return out
        raise TypeError(f"unknown key/value cache type {type(pkv)}")

    def _take(self, idx):
        from rollout_mismatch_openpi import take

        return take(self.obs, idx)

    @torch.no_grad()
    def rollout(self, noise, sigma, step_noise):
        from rollout_mismatch_openpi import prefix_cache

        S = len(sigma)
        state, pad, pkv = prefix_cache(self.model, self.obs)
        self.cache = (state, pad, pkv)
        dt = torch.tensor(-1.0 / S, dtype=torch.float32, device=noise.device)
        x, t = noise, torch.tensor(1.0, dtype=torch.float32, device=noise.device)
        xs, vs = [], []
        for s in range(S):
            v = self.model.denoise_step(state, pad, pkv, x, t.expand(noise.shape[0]))
            xs.append(x)
            vs.append(v)
            x = x + dt * v + float(sigma[s]) * step_noise[s]
            t = t + dt
        return x, torch.stack(xs), torch.stack(vs)

    def velocity(self, idx, x, t):
        from rollout_mismatch_openpi import prefix_cache

        with torch.no_grad():  # the prefix is frozen
            if self.kept:
                state, pad, pkv = self.cache[0][idx], self.cache[1][idx], self.select_cache(self.cache[2], idx)
            else:
                state, pad, pkv = prefix_cache(self.model, self._take(idx))
        return self.model.denoise_step(state, pad, pkv, x, torch.as_tensor(t, device=x.device))

    def update(self, idx, x, v_old, x_next, t, sigma, dt, advantage, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        v = self.velocity(idx, x, t)
        loss, ratio = surrogate(v, v_old, x, x_next, sigma, dt, advantage, self.args.clip)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.optimizer.step()
        return float(loss), ratio.detach()

    def sync(self):
        torch.cuda.synchronize()


def run_arm(arm, kept, args, data, sigma, step_noise, ts, dt, advantage):
    W, S = args.width, args.steps
    arm.kept = kept
    label = f"{arm.name}, prefix {'kept' if kept else 'recomputed'}"
    out = {"arm": arm.name, "prefix": "kept" if kept else "recomputed"}
    # rollouts, timed
    times = []
    for _ in range(args.repeats):
        arm.sync()
        t0 = time.perf_counter()
        actions, trace_x, trace_v = arm.rollout(data["noise"], sigma, step_noise)
        arm.sync()
        times.append(1e3 * (time.perf_counter() - t0))
    out["rollout_ms"] = statistics.median(times)
    out["rollout_samples_per_s"] = 1e3 * W / out["rollout_ms"]
    print(f"{label} rollout: width {W}, {S} steps, {out['rollout_ms']:.1f} ms = {out['rollout_ms'] / W:.2f} ms per sample, "
          f"{out['rollout_samples_per_s']:.1f} samples/s (median of {args.repeats}); actions rms {float(actions.pow(2).mean().sqrt()):.4f}", flush=True)
    # replay: every transition recomputed in minibatches of another size, nothing updated
    chunks = minibatches(W, S, args.minibatch, args.seed + 11)
    differing = total = 0
    max_dv, log_ratios = 0.0, []
    with torch.no_grad():
        for chunk in chunks:
            idx, x, v_old, x_next, t = gather(trace_x, trace_v, actions, chunk, ts)
            v = arm.velocity(idx, x, t).detach()
            differing += int((v != v_old).sum())
            total += v.numel()
            max_dv = max(max_dv, float((v - v_old).abs().max()))
            log_ratios.append(log_prob(v, x, x_next, args.sigma, dt) - log_prob(v_old, x, x_next, args.sigma, dt))
    out["replay"] = replay_report(label, differing, total, max_dv, log_ratios)
    # updates, timed (the first is warm-up)
    times, first_ratio = [], None
    for n, chunk in enumerate(chunks[: args.updates + 1]):
        idx, x, v_old, x_next, t = gather(trace_x, trace_v, actions, chunk, ts)
        arm.sync()
        t0 = time.perf_counter()
        loss, ratio = arm.update(idx, x, v_old, x_next, t, args.sigma, dt, advantage[idx], args.lr)
        arm.sync()
        if n == 0:
            first_ratio = ratio
        else:
            times.append(1e3 * (time.perf_counter() - t0))
    out["update_ms"] = statistics.median(times)
    out["update_transitions_per_s"] = 1e3 * args.minibatch / out["update_ms"]
    out["first_update_ratio_min_max"] = [float(first_ratio.min()), float(first_ratio.max())]
    print(f"{label} update: minibatch {args.minibatch}, {out['update_ms']:.1f} ms per update, {out['update_transitions_per_s']:.1f} transitions/s "
          f"(median of {len(times)}); ratio of the first update's transitions in [{float(first_ratio.min()):.6f}, {float(first_ratio.max()):.6f}]", flush=True)
    # the next rollout runs on the updated weights
    arm.sync()
    t0 = time.perf_counter()
    actions2, _, _ = arm.rollout(data["noise"], sigma, step_noise)
    arm.sync()
    out["rollout_after_ms"] = 1e3 * (time.perf_counter() - t0)
    out["actions_moved_rms"] = float((actions2 - actions).pow(2).mean().sqrt())
    print(f"{label} rollout after {len(times) + 1} updates: {out['rollout_after_ms']:.1f} ms; actions moved by rms {out['actions_moved_rms']:.3e}", flush=True)
    return out, (actions, trace_x, trace_v)


def main():
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    W, S = args.width, args.steps
    data = synthetic(W, args.seed, args.valid_tokens, device)
    ts, dt = schedule(S)
    sigma = np.full(S, args.sigma, dtype=np.float32)
    sigma[-1] = 0.0
    step_noise = torch.randn(S, W, HORIZON, ACTION_DIM, generator=torch.Generator().manual_seed(args.seed + 7)).to(device).contiguous()
    advantage = torch.randn(W, generator=torch.Generator().manual_seed(args.seed + 9)).to(device)
    print(f"policy loop: width {W}, minibatch {args.minibatch}, {S} steps, sigma {args.sigma}, form {args.form}, engine GEMMs {args.gemm_algo}; "
          f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
    results = {"width": W, "minibatch": args.minibatch, "steps": S, "sigma": args.sigma, "form": args.form, "gemm_algo": args.gemm_algo, "arms": []}
    host = HostArm(args, data) if args.host else None  # the host model first: the engine's arena takes its share of what is left
    engine = EngineArm(args, data)

    # gradients for one cotangent, before anything is updated: the engine's backward next to the host's autograd
    if host is not None:
        actions, trace_x, trace_v = engine.rollout(data["noise"], sigma, step_noise)
        chunk = minibatches(W, S, args.minibatch, args.seed + 11)[0]
        idx, x, v_old, x_next, t = gather(trace_x, trace_v, actions, chunk, ts)
        cot = torch.randn(x.shape, generator=torch.Generator().manual_seed(args.seed + 13)).to(device).contiguous() * 1e-3
        engine.velocity(idx, x, t)
        engine.trainer.policy_backward(cot)
        v_host = host.velocity(idx, x, t)
        for p in host.params:
            p.grad = None
        v_host.backward(gradient=cot)
        host_grads = {n: p.grad for n, p in host.model.named_parameters() if p.grad is not None}
        infos = {p.name: p for p in engine.trainer.params()}
        cosines = {}
        for name in ("action_out_proj.weight", "time_mlp_out.weight", "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
                     "paligemma_with_expert.gemma_expert.model.layers.9.mlp.down_proj.weight",
                     "paligemma_with_expert.gemma_expert.model.layers.17.mlp.gate_proj.weight"):
            info = infos.get("model." + name) or infos.get(name)
            if info is None or info.grad is None or name not in host_grads:
                continue
            mine = torch.empty(info.shape, dtype=torch.bfloat16 if info.dtype == "bf16" else torch.float32, device=device)
            engine.trainer.read_grad(info.index, mine)
            a, b = mine.double().flatten(), host_grads[name].double().flatten()
            cosines[name] = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-300))
        print("gradients for one cotangent, engine backward vs host autograd (cosine): " +
              ", ".join(f"{n.split('.')[-3] + '.' + n.split('.')[-2] if n.count('.') > 2 else n}: {c:.6f}" for n, c in cosines.items()), flush=True)
        print(f"velocity of that minibatch, engine vs host: relative rms {float((v_host.detach() - trace_v[[s for _, s in chunk], [i for i, _ in chunk]]).pow(2).mean().sqrt() / v_host.detach().pow(2).mean().sqrt()):.3e}", flush=True)
        results["gradient_cosines"] = cosines
        for p in host.params:
            p.grad = None

    plan = [(engine, True), (engine, False)] + ([(host, True), (host, False)] if host is not None else [])
    for arm, kept in plan:
        try:
            out, _ = run_arm(arm, kept, args, data, sigma, step_noise, ts, dt, advantage)
        except TypeError as e:  # a host cache this tool cannot select from
            print(f"{arm.name}, prefix kept: skipped ({e})", flush=True)
            continue
        results["arms"].append(out)
    by = {(a["arm"], a["prefix"]): a for a in results["arms"]}
    for prefix in ("kept", "recomputed"):
        e, h = by.get(("engine", prefix)), by.get(("host", prefix))
        if e and h:
            print(f"engine vs host, prefix {prefix}: rollout {h['rollout_ms'] / e['rollout_ms']:.2f}x, update {h['update_ms'] / e['update_ms']:.2f}x; "
                  f"replay differing {e['replay']['differing']} vs {h['replay']['differing']} of {e['replay']['elements']}; log-ratio rms "
                  f"{e['replay']['log_ratio_rms']:.3e} vs {h['replay']['log_ratio_rms']:.3e}", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(results) + "\n")
    ok = all(a["replay"]["differing"] == 0 for a in results["arms"] if a["arm"] == "engine") or args.gemm_algo != "invariant"
    print("POLICY_LOOP PASS" if ok else "POLICY_LOOP FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
