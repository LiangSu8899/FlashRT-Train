"""How far the host's own rollout is from the host's own recomputation of it.

An on-policy update of a flow policy (flow-SDE style: every denoising step is a Gaussian transition around
x + dt * v(x, t)) divides the probability the trainer recomputes for a rolled-out transition by the probability the
rollout sampled it with. Both come from the same weights; they are the same number only if the two forwards are the
same arithmetic. This tool rolls openpi's `PI0Pytorch` out (its `sample_actions`, recorded step by step) and then
recomputes the velocity of every recorded (x, t) the ways a trainer would:

  repeat     the same call again (the control: 0 when the host is deterministic)
  single     every sample alone (rollout at width W, recomputation at batch 1)
  permuted   the same samples in another order
  minibatch  (sample, step) transitions shuffled into minibatches, the prefix recomputed per minibatch
  joint      the training forward's schedule: prefix and suffix through the joint layers in one pass
  grad       `single` with autograd recording (the control for grad mode)

and reports, per arm, the differing elements, the size of the difference, and what it does to the log-probability of
the ten-step chain at a transition noise sigma: d log p = sum(eps * dmu / sigma - dmu^2 / (2 sigma^2)), dmu = dt * dv.
With `--engine` (FRT_TRAIN_LIB set) two more arms read FlashRT-Train's policy schedule against the same rollout:

  engine     the engine's velocity at every recorded (x, t), at the rollout's width: how far the engine is from the
             host, to be read next to how far the host is from itself (single, joint)
  engine 1   the engine's own difference between width W and every sample alone (0 with gemm_algo "invariant")
With `--out` the rollout (inputs, per-step x, t, v, the actions) is saved as the reference a native rollout is read
against.

    PYTHONPATH=<openpi>/src python tools/hosts/openpi/rollout_mismatch_openpi.py --checkpoint model.safetensors --width 8 \
        [--steps 10] [--minibatch 8] [--tf32 host|off] [--out <dir>] [--json out.jsonl]
"""

import argparse
import json
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dump_reference_openpi import build_model, load_checkpoint, make_observation  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--width", type=int, default=8, help="rollout batch (environments)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--minibatch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--tf32", choices=("host", "off"), default="host", help="host: as the model constructor leaves it")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.2, 0.1, 0.05, 0.02, 0.01])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--engine", action="store_true", help="also read FlashRT-Train's policy schedule against the rollout")
    ap.add_argument("--engine-gemm", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def take(obs, idx):
    from openpi.models import model as _model

    return _model.Observation(
        images={k: v[idx] for k, v in obs.images.items()},
        image_masks={k: v[idx] for k, v in obs.image_masks.items()},
        state=obs.state[idx],
        tokenized_prompt=obs.tokenized_prompt[idx],
        tokenized_prompt_mask=obs.tokenized_prompt_mask[idx],
    )


def prefix_cache(model, obs):
    """The first half of `sample_actions`: the prefix through the language model, its keys and values kept."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(obs, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=masks_4d, position_ids=prefix_position_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
    return state, prefix_pad_masks, past_key_values


def rollout(model, obs, noise, steps):
    """`sample_actions` with every step recorded: x[s], t[s], v[s] and the final actions."""
    state, pad, pkv = prefix_cache(model, obs)
    dt = torch.tensor(-1.0 / steps, dtype=torch.float32, device=noise.device)
    x_t, time = noise, torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    xs, ts, vs = [], [], []
    while time >= -dt / 2:
        v_t = model.denoise_step(state, pad, pkv, x_t, time.expand(noise.shape[0]))
        xs.append(x_t)
        ts.append(time.clone())
        vs.append(v_t)
        x_t = x_t + dt * v_t
        time += dt
    return torch.stack(xs), torch.stack(ts), torch.stack(vs), x_t


def velocities(model, obs, xs, ts):
    """v at every recorded (x[s], t[s]) through the rollout's schedule, for the batch `obs` (xs: [S, B, H, A])."""
    state, pad, pkv = prefix_cache(model, obs)
    return torch.stack([model.denoise_step(state, pad, pkv, xs[s], ts[s].expand(xs.shape[1])) for s in range(xs.shape[0])])


def joint_velocity(model, obs, x_t, time):
    """v through the training forward's schedule (`PI0Pytorch.forward` up to v_t; the inference preprocessing)."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(obs, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(state, x_t, time)
    if model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    (_, suffix_out), _ = model.paligemma_with_expert.forward(
        attention_mask=model._prepare_attention_masks_4d(att_2d), position_ids=position_ids, past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_embs], use_cache=False, adarms_cond=[None, adarms_cond])
    suffix_out = suffix_out[:, -model.config.action_horizon:].to(dtype=torch.float32)
    return model.action_out_proj(suffix_out)


def read(name, v_ref, v_new, dt, eps, sigmas):
    """Elementwise difference of two [S, B, H, A] velocity traces and the chain log-probability shift per sample."""
    d = (v_new - v_ref).double()
    out = {"arm": name, "elements": d.numel(), "differing": int((d != 0).sum()), "max_abs": float(d.abs().max()),
           "rms_diff": float(d.pow(2).mean().sqrt()), "rms_v": float(v_ref.double().pow(2).mean().sqrt()), "dlogp": {}}
    dmu = dt * d  # [S, B, H, A]
    for sigma in sigmas:
        per_sample = (eps.double() * dmu / sigma - dmu.pow(2) / (2 * sigma * sigma)).sum(dim=(0, 2, 3))  # [B]
        out["dlogp"][str(sigma)] = {"rms": float(per_sample.pow(2).mean().sqrt()), "max_abs": float(per_sample.abs().max())}
    frac = out["differing"] / out["elements"]
    line = (f"{name:10s} differing {frac * 100:6.2f}%  max |dv| {out['max_abs']:.3e}  rms dv {out['rms_diff']:.3e} "
            f"(rms v {out['rms_v']:.3f}, relative {out['rms_diff'] / max(out['rms_v'], 1e-30):.2e})  chain d log p rms:")
    for sigma in sigmas:
        line += f"  s={sigma:g}: {out['dlogp'][str(sigma)]['rms']:.3g}"
    print(line, flush=True)
    return out


def main():
    args = parse()
    device = torch.device(args.device)
    model, config = build_model(device)
    model.gradient_checkpointing_disable()
    missing, unexpected = load_checkpoint(model, args.checkpoint)
    model.eval()
    if args.tf32 == "off":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    W, S = args.width, args.steps
    obs, _actions, noise, _time = make_observation(config, W, args.seed, args.valid_tokens, device)
    dt = -1.0 / S
    print(f"host openpi PI0Pytorch (pi05), torch {torch.__version__}, {torch.cuda.get_device_name(0)}, float32 matmul "
          f"{torch.get_float32_matmul_precision()} tf32 {torch.backends.cuda.matmul.allow_tf32}; width {W}, steps {S}, "
          f"minibatch {args.minibatch}; missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    eps = torch.randn(S, W, config.action_horizon, config.action_dim, generator=torch.Generator().manual_seed(args.seed + 7)).to(device)
    results = []
    with torch.no_grad():
        xs, ts, vs, actions = rollout(model, obs, noise, S)
        print(f"rollout: x {tuple(xs.shape)} {xs.dtype}, v rms {float(vs.pow(2).mean().sqrt()):.4f}, actions rms "
              f"{float(actions.pow(2).mean().sqrt()):.4f}", flush=True)
        xs2, _, vs2, actions2 = rollout(model, obs, noise, S)
        results.append(read("repeat", vs, vs2, dt, eps, args.sigmas))
        # every sample alone
        single = torch.cat([velocities(model, take(obs, slice(i, i + 1)), xs[:, i:i + 1], ts) for i in range(W)], dim=1)
        results.append(read("single", vs, single, dt, eps, args.sigmas))
        # the same samples in another order
        perm = torch.randperm(W, generator=torch.Generator().manual_seed(args.seed + 3)).to(device)
        permuted = torch.empty_like(vs)
        permuted[:, perm] = velocities(model, take(obs, perm), xs[:, perm], ts)
        results.append(read("permuted", vs, permuted, dt, eps, args.sigmas))
        # transitions shuffled into minibatches: the prefix recomputed for each minibatch's samples
        pairs = [(i, s) for i in range(W) for s in range(S)]
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(args.seed + 5)).tolist()
        mini = torch.empty_like(vs)
        for lo in range(0, len(order), args.minibatch):
            chunk = [pairs[j] for j in order[lo:lo + args.minibatch]]
            idx = torch.tensor([i for i, _ in chunk], device=device)
            steps = [s for _, s in chunk]
            state, pad, pkv = prefix_cache(model, take(obs, idx))
            x = torch.stack([xs[s, i] for i, s in chunk])
            t = torch.stack([ts[s] for s in steps])
            v = model.denoise_step(state, pad, pkv, x, t)
            for row, (i, s) in enumerate(chunk):
                mini[s, i] = v[row]
        results.append(read("minibatch", vs, mini, dt, eps, args.sigmas))
        # the training forward's schedule at the rollout's batch
        joint = torch.stack([joint_velocity(model, obs, xs[s], ts[s].expand(W)) for s in range(S)])
        results.append(read("joint", vs, joint, dt, eps, args.sigmas))
    # autograd recording on: the same numbers as `single`?
    for p in model.parameters():
        p.requires_grad_(True)
    with torch.enable_grad():
        grad = torch.cat([velocities(model, take(obs, slice(i, i + 1)), xs[:, i:i + 1], ts).detach() for i in range(min(W, 2))], dim=1)
    results.append(read("grad", single[:, : grad.shape[1]], grad, dt, eps[:, : grad.shape[1]], args.sigmas))

    if args.engine:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
        from flashrt_train.native import Trainer

        for p in model.parameters():
            p.requires_grad_(False)
        trainer = Trainer(args.checkpoint, objective="policy", gemm_algo=args.engine_gemm, optimizer=False, frozen=["paligemma."], device=0,
                          arena_bytes=16 << 30)
        images = [v.to(torch.bfloat16).contiguous() for v in obs.images.values()]
        tokens = obs.tokenized_prompt.contiguous()
        mask = obs.tokenized_prompt_mask.cpu().numpy().astype("uint8")
        times = ts.cpu().numpy()

        def engine_velocities(idx):
            n = len(idx)
            trainer.policy_prefix([im[idx].contiguous() for im in images], tokens[idx].contiguous(), mask[idx.cpu().numpy()])
            out = torch.empty(S, n, config.action_horizon, config.action_dim, device=device)
            for s in range(S):
                trainer.policy_velocity(xs[s, idx].contiguous(), [float(times[s])] * n, out[s])
            return out

        every = torch.arange(W, device=device)
        engine_v = engine_velocities(every)
        results.append(read("engine", vs, engine_v, dt, eps, args.sigmas))
        engine_single = torch.cat([engine_velocities(every[i:i + 1]) for i in range(W)], dim=1)
        results.append(read("engine 1", engine_v, engine_single, dt, eps, args.sigmas))
        # the engine's own chain from the same noise next to the host's actions
        chain = torch.empty_like(noise)
        trainer.policy_prefix(images, tokens, mask)
        trainer.policy_sample(noise, chain, steps=S)
        rel = float((chain - actions).pow(2).mean().sqrt() / actions.pow(2).mean().sqrt())
        with torch.no_grad():
            host_single = torch.cat([rollout(model, take(obs, slice(i, i + 1)), noise[i:i + 1], S)[3] for i in range(W)])
        rel_host = float((host_single - actions).pow(2).mean().sqrt() / actions.pow(2).mean().sqrt())
        print(f"ten-step actions, relative rms difference from the host's rollout at width {W}: engine {rel:.3e}; the host with every sample alone "
              f"{rel_host:.3e}", flush=True)
        results.append({"arm": "actions", "engine_vs_host_relative_rms": rel, "host_single_vs_host_relative_rms": rel_host})
        trainer.close()

    dims = S * config.action_horizon * config.action_dim
    print(f"a chain is {dims} Gaussian dimensions ({S} steps x {config.action_horizon} x {config.action_dim}); "
          f"sqrt = {math.sqrt(dims):.0f}: d log p rms ~ sqrt(dims) * rms(dt dv) / sigma", flush=True)
    if args.out:
        from safetensors.torch import save_file

        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tensors = {"noise": noise, "x": xs, "t": ts, "v": vs, "actions": actions, "tokens": obs.tokenized_prompt,
                   "token_mask": obs.tokenized_prompt_mask.to(torch.uint8), "state": obs.state}
        for k, v in obs.images.items():
            tensors[f"image.{k}"] = v
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(out / "rollout.safetensors"))
        (out / "meta.json").write_text(json.dumps({"width": W, "steps": S, "seed": args.seed, "valid_tokens": args.valid_tokens,
                                                   "tf32": bool(torch.backends.cuda.matmul.allow_tf32), "torch": torch.__version__,
                                                   "device": torch.cuda.get_device_name(0)}, indent=1) + "\n")
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"width": W, "steps": S, "minibatch": args.minibatch, "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                                "sigmas": args.sigmas, "arms": results}) + "\n")
    print("ROLLOUT_MISMATCH_DONE")


if __name__ == "__main__":
    main()
