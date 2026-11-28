"""Reference dump of one training step of openpi's JAX π0.5 model, in the layout tools/hosts/openpi/dump_reference_openpi.py writes
for the PyTorch host, so that the same tests (test_m1_forward, test_m2_backward, test_m3_step) read it.

The JAX host's step is scripts/train.py's: `compute_loss(train=True)` (image augmentation under the step's rng), the
gradient of the mean loss with respect to every parameter, `clip_by_global_norm(1.0)`, optax AdamW on the fp32
parameters (b1 0.9, b2 0.95, eps 1e-8, weight decay 1e-10), the learning rate of step 0 of openpi's schedule. The
forward is re-expressed here with the model's own modules (the SigLIP tower, the embedder, the Gemma blocks applied
one layer at a time with that layer's slice of the stacked parameters, the final norms, the action head), so that the
joint-layer boundaries exist as arrays: with the stacked `nn.scan` form they do not. The re-expressed forward gives the
same loss as `compute_loss` up to XLA's fusion choices (exposing the boundaries changes what XLA fuses, which moves
the last bits of a bf16 computation); the dump checks and records that gap before writing anything.

Parameters and gradients are written under the PyTorch host's names (openpi's JAX->PyTorch conversion,
tools/hosts/openpi/openpi_jax.py
holds both directions), as fp32: the JAX host keeps every parameter in fp32 and casts to bf16 at use.

Usage (PYTHONPATH=<openpi>/src, XLA_PYTHON_CLIENT_MEM_FRACTION=0.95):
    python tools/hosts/openpi/dump_reference_openpi_jax.py --checkpoint model.safetensors --out REF_DIR [--batch 1 --seed 1234]
           [--inputs ref_torch/inputs.safetensors]   # the PyTorch dump's exact inputs instead of the generator's
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from openpi_jax import (  # noqa: E402
    jax_params_to_torch_state,
    make_observation,
    read_safetensors,
    torch_state_to_jax_params,
)

ADAM_SUBSET = (
    "action_out_proj.weight",
    "time_mlp_out.weight",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.17.mlp.down_proj.weight",
    "paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense.weight",
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
)
PEAK_LR, WARMUP = 2.5e-5, 1000
# The openpi PyTorch host keeps these parameters in fp32 (the engine's openpi_bf16 profile follows it); the rest are
# bf16 there. The JAX host holds everything in fp32 and casts to bf16 at use, so its gradients and updated parameters
# are written in the PyTorch host's dtypes: the tests compare a reference in the engine's parameter dtype.
F32_MARKS = (
    "embeddings.patch_embedding",
    "embeddings.position_embedding",
    ".input_layernorm.",
    ".post_attention_layernorm.",
    "language_model.norm.weight",
    "gemma_expert.model.norm.dense",
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
    "time_mlp_out",
)


UNREACHED = tuple(
    f"paligemma_with_expert.paligemma.model.language_model.{n}"
    for n in (
        "layers.17.mlp.gate_proj.weight",
        "layers.17.mlp.up_proj.weight",
        "layers.17.mlp.down_proj.weight",
        "layers.17.self_attn.o_proj.weight",
        "layers.17.post_attention_layernorm.weight",
        "norm.weight",
    )
)


def host_dtype_is_f32(name):
    return any(m in name for m in F32_MARKS)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--inputs", default="", help="inputs.safetensors of a PyTorch reference dump: the same samples")
    ap.add_argument("--no-augmentation", action="store_true", help="compute_loss(train=False)")
    ap.add_argument(
        "--tf32",
        action="store_true",
        help="keep XLA's default f32 matmul precision (TF32 on Ampere) instead of highest",
    )
    ap.add_argument(
        "--duplicate-batch",
        action="store_true",
        help="the same samples twice: the host's own accumulation-order noise (the tests' host pair)",
    )
    return ap.parse_args()


def save_file(tensors, path):
    import torch
    from safetensors.torch import save_file as _save

    _save(
        {
            k: (v.contiguous() if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v)))
            for k, v in tensors.items()
        },
        str(path),
    )


def save_sharded(out, prefix, named, shard_bytes=4 << 30):
    index, shard, size, idx = {}, {}, 0, 0

    def flush():
        nonlocal shard, size, idx
        if shard:
            save_file(shard, out / f"{prefix}-{idx:03d}.safetensors")
            idx += 1
            shard, size = {}, 0

    for name, arr in named:
        nbytes = arr.numel() * arr.element_size() if hasattr(arr, "element_size") else arr.nbytes
        if size + nbytes > shard_bytes:
            flush()
        shard[name] = arr
        index[name] = f"{prefix}-{idx:03d}.safetensors"
        size += arr.numel() * arr.element_size() if hasattr(arr, "element_size") else arr.nbytes
    flush()
    (out / f"{prefix}.index.json").write_text(json.dumps(index, indent=1) + "\n")


def main():
    args = parse()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import jax

    if not args.tf32:
        # The reference arithmetic: the few f32 matmuls (action and time projections, the adaptive-norm dense layers,
        # the patch embedding) exact, as the PyTorch dump switches TF32 off after construction. The host's training
        # step leaves XLA's default (TF32 on Ampere); that form is what the timing receipts measure.
        jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jnp
    import optax
    import torch
    from flax import nnx
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from safetensors.numpy import save_file as save_np
    from safetensors.torch import save_file as save_pt

    try:
        from openpi.models.pi0 import make_attn_mask
    except ImportError:  # older openpi: defined beside the model base class
        from openpi.models.model import make_attn_mask

    t0 = time.perf_counter()
    config = pi0_config.Pi0Config(pi05=True)
    state, _ = read_safetensors(args.checkpoint)
    params_tree = torch_state_to_jax_params(state)
    del state
    model = config.load(params_tree, remove_extra_params=False)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)  # gradients and the optimizer over the parameters only

    def pure(tree):
        """An nnx.State (or any pytree) as a nested dict of numpy arrays."""
        tree = tree.to_pure_dict() if hasattr(tree, "to_pure_dict") else tree
        return jax.tree.map(np.asarray, tree)

    print(f"model ready in {time.perf_counter() - t0:.0f} s", flush=True)

    train = not args.no_augmentation
    rng = jax.random.key(args.seed)

    # ---- the forward with its boundaries exposed --------------------------------------------------------------------
    def forward(params, rng, obs, actions, noise, time_):
        """Returns the per-element loss [B, H, A] and the boundaries the PyTorch dump captures."""
        m = nnx.merge(graphdef, params, rest)
        inter = {}
        preprocess_rng, _, _ = jax.random.split(rng, 3)
        obs = _model.preprocess_observation(preprocess_rng, obs, train=train)
        for i, name in enumerate(obs.images):
            inter[f"image_{i}"] = obs.images[name]  # [B, H, W, 3] after the host's preprocessing
        time_expanded = time_[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar = m.embed_prefix(obs)
        suffix_tokens, suffix_mask, suffix_ar, adarms_cond = m.embed_suffix(obs, x_t, time_)
        inter["prefix_embs"] = prefix_tokens
        inter["prefix_pad_masks"] = prefix_mask
        inter["suffix_embs.0"] = suffix_tokens
        inter["adarms_cond.0"] = adarms_cond
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar, suffix_ar], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        inter["attention_allowed"] = attn_mask
        inter["position_ids"] = positions
        (prefix_out, suffix_out), _ = m.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        head_in = suffix_out[:, -config.action_horizon :]
        inter["action_out_in.0"] = head_in
        v_t = m.action_out_proj(head_in)
        inter["action_out.0"] = v_t
        losses = jnp.square(v_t - u_t)
        inter["losses_after_forward"] = losses
        return losses, inter

    def loss_fn(params, rng, obs, actions, noise, time_):
        losses, inter = forward(params, rng, obs, actions, noise, time_)
        return jnp.mean(jnp.mean(losses, axis=-1)), inter  # compute_loss's reduction order

    def reference_loss(params, rng, obs, actions):
        """openpi's own compute_loss, the check of the re-expressed forward (same rng, its own noise and time)."""
        m = nnx.merge(graphdef, params, rest)
        return jnp.mean(m.compute_loss(rng, obs, actions, train=train))

    obs, actions, noise, time_ = make_observation(
        config, args.batch, args.seed, args.valid_tokens, from_inputs=args.inputs or None
    )
    if args.duplicate_batch:
        dup = lambda t: jnp.concatenate([t, t], axis=0)  # noqa: E731
        obs = jax.tree.map(dup, obs)
        actions, noise, time_ = dup(actions), dup(noise), dup(time_)

    # The host draws noise and time inside compute_loss from the step's rng; the dump passes them explicitly (the
    # PyTorch dump's generator, or the PyTorch dump's own values with --inputs) so the engine sees the same batch. The
    # check below therefore compares against compute_loss with those same draws reproduced from the rng it uses.
    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    host_noise = jax.random.normal(noise_rng, actions.shape)
    host_time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
    check_ref = float(jax.jit(reference_loss)(params, rng, obs, actions))
    check_re = float(jax.jit(loss_fn)(params, rng, obs, actions, host_noise, host_time)[0])

    def plain_loss(params, rng, obs, actions, noise, time_):  # the re-expressed forward without its boundaries exposed
        return loss_fn(params, rng, obs, actions, noise, time_)[0]

    check_plain = float(jax.jit(plain_loss)(params, rng, obs, actions, host_noise, host_time))
    print(
        f"compute_loss {check_ref:.8f} | re-expressed forward {check_plain:.8f} | "
        f"with boundaries exposed {check_re:.8f}",
        flush=True,
    )
    # Exposing the boundaries as outputs changes what XLA fuses, and with bf16 compute that moves the last bits: the
    # dumped forward is the host's arithmetic up to XLA's fusion choices (the gap is itself one host-vs-host draw, and
    # is recorded in meta.json). A gap beyond 1e-3 would mean the re-expression is wrong, not a fusion difference.
    if abs(check_re - check_ref) > 1e-3 * abs(check_ref):
        raise SystemExit("the re-expressed forward differs from compute_loss beyond fusion noise: refusing to dump")

    # ---- step 1: forward with capture, backward, grads, clip, optimizer step -----------------------------------------
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=PEAK_LR / (WARMUP + 1), peak_value=PEAK_LR, warmup_steps=WARMUP, decay_steps=30000, end_value=2.5e-6
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    )

    @jax.jit
    def step(params, rng, obs, actions, noise, time_):
        (loss, inter), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, rng, obs, actions, noise, time_)
        opt_state = tx.init(params)
        norm = optax.global_norm(grads)
        updates, opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return loss, inter, grads, norm, new_params, opt_state

    loss, inter, grads, norm, new_params, opt_state = step(params, rng, obs, actions, noise, time_)
    jax.block_until_ready(new_params)
    print(f"step 1: loss {float(loss):.8f} grad norm {float(norm):.6f}", flush=True)

    inputs = {f"image_{i}": np.asarray(inter.pop(f"image_{i}")).transpose(0, 3, 1, 2) for i in range(3)}
    for i, name in enumerate(obs.images):
        inputs[f"image_mask_{i}"] = np.asarray(obs.image_masks[name]).astype(np.uint8)
    inputs.update(
        {
            "lang_tokens": np.asarray(obs.tokenized_prompt).astype(np.int64),
            "lang_masks": np.asarray(obs.tokenized_prompt_mask).astype(np.uint8),
            "actions": np.asarray(actions, dtype=np.float32),
            "noise": np.asarray(noise, dtype=np.float32),
            "time": np.asarray(time_, dtype=np.float32),
            "state": np.asarray(obs.state, dtype=np.float32),
        }
    )
    save_np(inputs, str(out / "inputs.safetensors"))
    inter_pt = {}
    for k, v in inter.items():
        a = np.asarray(v)
        if a.dtype == np.bool_:
            inter_pt[k] = torch.from_numpy(a.astype(np.uint8))
        elif a.dtype.name == "bfloat16":
            inter_pt[k] = torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)  # the codes the host computed with
        elif a.dtype == np.int32:
            inter_pt[k] = torch.from_numpy(a.astype(np.int64))
        else:
            inter_pt[k] = torch.from_numpy(np.ascontiguousarray(a).copy())
    save_pt(inter_pt, str(out / "intermediates.safetensors"))

    torch_grads = jax_params_to_torch_state(pure(grads))

    def in_host_dtype(name, arr):
        t = torch.from_numpy(np.ascontiguousarray(arr))
        return t if host_dtype_is_f32(name) else t.to(torch.bfloat16)

    # Parameters the loss does not reach (the prefix side of the last joint layer after its attention, and the language
    # model's final norm) get a zero gradient from JAX where PyTorch leaves `.grad` None: they are left out, as the
    # PyTorch dump leaves them. (The last layer's prefix q_proj also gets an exactly zero gradient, but PyTorch keeps it
    # in the graph and reports the zeros, so it stays.)
    without_grad = sorted(k for k in torch_grads if k in UNREACHED)
    for k in without_grad:
        if np.any(torch_grads[k]):
            raise SystemExit(f"{k} is expected to have a zero gradient")
        del torch_grads[k]
    not_exact = 0
    named = []
    for k, g in sorted(torch_grads.items()):
        t = in_host_dtype(k, g)
        if t.dtype == torch.bfloat16:
            not_exact += int((t.float().numpy() != g).sum())
        named.append((k, t))
    save_sharded(out, "grads", named)
    torch_new = jax_params_to_torch_state(pure(new_params))
    # the host's fp32 parameters after the step, one file: test_step_reference reads master_step1.safetensors whole
    save_file(dict(sorted(torch_new.items())), out / "master_step1.safetensors")
    # the updated parameters in the PyTorch host's dtypes: what the host's bf16 compute sees on the next step
    save_sharded(out, "params_step1", [(k, in_host_dtype(k, v)) for k, v in sorted(torch_new.items())])
    # Adam moments of a few parameters (optax: mu, nu inside the chained adamw state)
    adam_state = opt_state[1][0] if isinstance(opt_state, tuple) else opt_state
    mu = jax_params_to_torch_state(pure(adam_state.mu))
    nu = jax_params_to_torch_state(pure(adam_state.nu))
    states = {}
    for name in mu:
        if any(name.endswith(s) for s in ADAM_SUBSET):
            states[f"{name}.exp_avg"] = mu[name]
            states[f"{name}.exp_avg_sq"] = nu[name]
    save_np(states, str(out / "adam_state_step1.safetensors"))

    # ---- step 2: a new sample and new noise through the updated weights --------------------------------------------
    obs2, actions2, noise2, time2 = make_observation(config, args.batch, args.seed + 1, args.valid_tokens)
    if args.duplicate_batch:
        obs2 = jax.tree.map(dup, obs2)
        actions2, noise2, time2 = dup(actions2), dup(noise2), dup(time2)
    rng2 = jax.random.key(args.seed + 1)
    losses2, inter2 = jax.jit(forward)(new_params, rng2, obs2, actions2, noise2, time2)
    inputs2 = {f"image_{i}": np.asarray(inter2[f"image_{i}"]).transpose(0, 3, 1, 2) for i in range(3)}
    for i, name in enumerate(obs2.images):
        inputs2[f"image_mask_{i}"] = np.asarray(obs2.image_masks[name]).astype(np.uint8)
    inputs2.update(
        {
            "lang_tokens": np.asarray(obs2.tokenized_prompt).astype(np.int64),
            "lang_masks": np.asarray(obs2.tokenized_prompt_mask).astype(np.uint8),
            "actions": np.asarray(actions2, dtype=np.float32),
            "noise": np.asarray(noise2, dtype=np.float32),
            "time": np.asarray(time2, dtype=np.float32),
            "state": np.asarray(obs2.state, dtype=np.float32),
        }
    )
    save_np(inputs2, str(out / "inputs_step2.safetensors"))
    losses2 = np.asarray(losses2, dtype=np.float32)
    save_np({"losses_after_forward": losses2}, str(out / "losses_step2.safetensors"))

    g64 = float(np.sqrt(sum(float(np.sum(np.asarray(g, dtype=np.float64) ** 2)) for g in torch_grads.values())))
    meta = {
        "host": "openpi JAX Pi0 (pi05): fp32 parameters, bf16 compute, rematerialized blocks; "
        "optax clip_by_global_norm(1.0) + adamw",
        "jax": jax.__version__,
        "param_dtypes": {n: "float32" for n in torch_new},
        "config": {
            "action_dim": config.action_dim,
            "action_horizon": config.action_horizon,
            "max_token_len": config.max_token_len,
            "dtype": config.dtype,
            "pi05": config.pi05,
        },
        "augmentation": train,
        "lr_schedule": {"peak_lr": PEAK_LR, "warmup_steps": WARMUP, "decay_steps": 30000, "end_lr": 2.5e-6},
        "optimizer_defaults": {"lr": PEAK_LR / (WARMUP + 1), "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 1e-10},
        "lr_step0": PEAK_LR / (WARMUP + 1),
        "params_total": len(torch_new),
        "params_with_grad": len(torch_grads),
        "params_without_grad": without_grad,
        "grads_not_bf16_exact": not_exact,
        "f32_matmul_precision": "tf32 (XLA default)" if args.tf32 else "highest",
        "grad_total_norm_fp64": g64,
        "grad_total_norm_torch": float(norm),
        "grad_total_norm_torch_dtype": "float32",
        "adam_step": 1.0,
        "losses_after_forward_mean": float(loss),
        "losses_after_forward_step2_mean": float(losses2.mean()),
        "bench_losses": [float(loss), float(losses2.mean())],
        "compute_loss_check": {"compute_loss": check_ref, "re_expressed": check_plain, "with_boundaries": check_re},
        "seed": args.seed,
        "batch_size": args.batch,
        "duplicate_batch": bool(args.duplicate_batch),
        "inputs_from": args.inputs,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        "REFERENCE_DONE",
        out,
        "loss",
        float(loss),
        "loss2",
        float(losses2.mean()),
        "params",
        len(torch_new),
        "grads",
        len(torch_grads),
    )


if __name__ == "__main__":
    main()
