"""Step time of the openpi JAX host on one GPU, in its training form, for same-window A/B against the engine.

One training step = scripts/train.py's `train_step` under `jax.jit`: `compute_loss(train=True)` (image augmentation,
the forward with the model's rematerialized blocks), the gradient, `clip_by_global_norm(1.0)`, optax AdamW on the fp32
parameters, as `TrainConfig` builds them (no EMA, every parameter trainable). The model's compute dtype is bfloat16, the
parameters fp32. Synthetic inputs of the host's shapes (tools/hosts/openpi/openpi_jax.py, the PyTorch dump's generator); per-step
wall time with `block_until_ready`, median over the timed steps after the compiled warm-up steps.

Usage (PYTHONPATH=<openpi>/src; XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 so the fp32 train state and the activations of
batch 8 fit one 80 GB device): python tools/hosts/openpi/bench_host_openpi_jax.py --checkpoint model.safetensors --batch 1 4 8
       [--steps 6 --warmup 2] [--no-augmentation] [--json out.jsonl]
"""

import argparse
import functools
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--no-augmentation", action="store_true", help="compute_loss(train=False): no image augmentation")
    ap.add_argument("--json")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from openpi.models import pi0_config
    from openpi_jax import make_observation, read_safetensors, torch_state_to_jax_params

    config = pi0_config.Pi0Config(pi05=True)
    t0 = time.perf_counter()
    state, _ = read_safetensors(args.checkpoint)
    partial_params = torch_state_to_jax_params(state)
    del state
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=2.5e-5 / 1001, peak_value=2.5e-5, warmup_steps=1000, decay_steps=30000, end_value=2.5e-6
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    )
    train = not args.no_augmentation

    def init(
        rng, partial_params
    ):  # scripts/train.py init_train_state: create, merge the checkpoint's params, init the optimizer
        model = config.create(rng)
        graphdef, state = nnx.split(model)
        state.replace_by_pure_dict(partial_params)
        model = nnx.merge(graphdef, state)
        params = nnx.state(model)
        return nnx.graphdef(model), params, tx.init(params.filter(nnx.Param))

    model_def, params, opt_state = jax.jit(init, donate_argnums=(1,))(jax.random.key(args.seed), partial_params)
    jax.block_until_ready(params)
    print(
        f"jax {jax.__version__}, device {jax.devices()[0].device_kind}, "
        f"model ready in {time.perf_counter() - t0:.0f} s, "
        f"compute dtype {config.dtype}, params fp32, augmentation {train}"
    )

    @functools.partial(
        jax.jit, donate_argnums=(0, 1)
    )  # the train state is donated, as scripts/train.py's ptrain_step donates it
    def step(
        params, opt_state, rng, observation, actions
    ):  # scripts/train.py train_step without EMA; every parameter trainable
        model = nnx.merge(model_def, params)
        model.train()

        def loss_fn(model, rng, observation, actions):
            return jnp.mean(model.compute_loss(rng, observation, actions, train=train))

        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param))(model, rng, observation, actions)
        trainable = params.filter(nnx.Param)
        updates, opt_state = tx.update(grads, opt_state, trainable)
        nnx.update(model, optax.apply_updates(trainable, updates))
        return nnx.state(model), opt_state, loss, optax.global_norm(grads)

    for batch in args.batch:
        obs, actions, _, _ = make_observation(config, batch, args.seed, args.valid_tokens)
        rng = jax.random.key(args.seed)
        times, losses = [], []
        for i in range(args.warmup + args.steps):
            rng, step_rng = jax.random.split(rng)
            t1 = time.perf_counter()
            params, opt_state, loss, gnorm = step(params, opt_state, step_rng, obs, actions)
            jax.block_until_ready((params, loss))
            dt = (time.perf_counter() - t1) * 1e3
            if i >= args.warmup:
                times.append(dt)
                losses.append(float(loss))
            print(
                f"batch {batch} step {i}: {dt:.1f} ms loss {float(loss):.6f} grad_norm {float(gnorm):.4f}"
                + ("  (warmup/compile)" if i < args.warmup else "")
            )
        stats = jax.devices()[0].memory_stats() or {}
        peak = stats.get("peak_bytes_in_use", 0) / 2**30
        med = statistics.median(times)
        print(
            f"batch {batch}: median {med:.1f} ms over {len(times)} steps (min {min(times):.1f}, max {max(times):.1f}), "
            f"peak memory {peak:.2f} GiB"
        )
        if args.json:
            with open(args.json, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "batch": batch,
                            "median_ms": med,
                            "times_ms": times,
                            "peak_gib": peak,
                            "augmentation": train,
                            "jax": jax.__version__,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
