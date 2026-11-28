"""The on-policy loop's device work piece by piece at a fixed width: medians, and a digest of what each piece computed.

One synthetic observation of `--width` environments and its rollout, then micro-batches of `--micro-batch` of its
transitions through the update, each piece timed on its own over `--repeats` runs (the device synchronized around
it):

  prefix      the observation's prefix (vision tower and language model), and its feature
  sampler     the scheduled sampler with one stochastic step and the trace
  export      the prefix records into a store
  fetch       a micro-batch's records gathered out of the store
  import      gathered records back as the kept prefix
  rows        the same kept prefix straight from the store's rows (what the update does: instead of fetch + import)
  forward     the action expert's forward at the recorded points, kept for the backward
  loss        the surrogate and its gradient at the velocity
  backward    the action expert's backward
  step        clip and AdamW

The digests (the velocity, the actions, the gradient's norm, the parameters after the steps) are what two builds or two
settings of one arithmetic must agree on; the times are what they are compared by. With FRT_TRAIN_SYNC_PROFILE set the
engine's own ranges and operations are printed under each piece.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_bench.py --checkpoint model.safetensors [--width 32 --micro-batch 64]
"""

import argparse
import hashlib
import pathlib
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flashrt_train import device, native  # noqa: E402
from flashrt_train.rl import ppo  # noqa: E402
from flashrt_train.rl.envs import synthetic  # noqa: E402
from flashrt_train.rl.flow import coefficients, flow_schedule, one_stochastic_step  # noqa: E402


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--decisions", type=int, default=2, help="observations rolled out (the update's transitions: width x decisions)")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--execute", type=int, default=10)
    ap.add_argument("--noise-level", type=float, default=0.5)
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--adamw", default="fused_fp32_master")
    ap.add_argument("--gemm-algo", default="invariant")
    ap.add_argument("--graph", action="store_true", help="the sampler as a device graph")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=16.0)
    args = ap.parse_args()
    W, M, H, A = args.width, args.micro_batch, 10, synthetic.ACTION_DIM
    policy = synthetic.Policy(args.checkpoint, text_tokens=args.text_tokens, trainable=True, arena_gib=args.arena_gib, cameras=args.cameras,
                              device=args.device, graph=args.graph,
                              trainer_kwargs={"gemm_algo": args.gemm_algo, "adamw": args.adamw, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                                              "weight_decay": 0.01, "max_grad_norm": 1.0})
    trainer = policy.trainer
    trainer.set_gradient_accumulation(True)
    pool = synthetic.Pool(W, seed=args.seed)
    prompts = [synthetic.prompt(i, seed=args.seed, high=min(24, args.text_tokens)) for i in range(W)]
    rng = np.random.default_rng(args.seed)
    ode, sde = flow_schedule(args.steps), flow_schedule(args.steps, args.noise_level)
    k = args.steps - 2
    schedule = one_stochastic_step(ode, sde, k)
    n = W * args.decisions
    feature_dim, record_bytes = trainer.policy_feature_dim(), trainer.policy_record_bytes()
    store = {name: device.Array(trainer, (n, H, A)) for name in ("x", "v", "x_next")}
    records = device.Array(trainer, (n, record_bytes), np.uint8)
    feat = device.Array(trainer, (n, feature_dim))
    noise, actions = device.Array(trainer, (W, H, A)), device.Array(trainer, (W, H, A))
    eps, tx, tv = (device.Array(trainer, (args.steps, W, H, A)) for _ in range(3))
    times, profile = {}, native.profile_enabled()

    def timed(name, call, repeats=args.repeats, per=1.0):
        """`call` `repeats` times, the device synchronized before and after each; the median in ms."""
        samples = []
        if profile:
            native.profile_reset()
        for _ in range(repeats):
            trainer.synchronize()
            t0 = time.perf_counter()
            call()
            trainer.synchronize()
            samples.append(1e3 * (time.perf_counter() - t0))
        times[name] = samples
        if profile:
            print(f"---- {name}: the engine's profile, per call", flush=True)
            native.profile_report(repeats * per)
        return statistics.median(samples)

    digests = {}
    for d in range(args.decisions):
        for i in range(W):
            pool._start[i], pool._decision[i] = 1000 + i, d
        obs = [pool._observation(i) for i in range(W)]
        rows = slice(d * W, (d + 1) * W)

        def prefix():
            policy.prefix(policy.observation(obs, prompts))
            trainer.policy_prefix_features(feat[rows])

        timed("prefix", prefix) if d == args.decisions - 1 else prefix()
        noise.set(rng.standard_normal((W, H, A), dtype=np.float32))
        eps.zero_()
        eps[k].set(rng.standard_normal((W, H, A), dtype=np.float32))

        def sample():
            trainer.policy_sample_schedule(noise, actions, times=schedule.times, a=schedule.a, b=schedule.b, sigma=schedule.sigma, step_noise=eps,
                                           trace_x=tx, trace_v=tv)

        timed("sampler", sample) if d == args.decisions - 1 else sample()
        timed("export", lambda: trainer.policy_export(records[rows])) if d == args.decisions - 1 else trainer.policy_export(records[rows])
        store["x"][rows].copy_(tx[k])
        store["v"][rows].copy_(tv[k])
        store["x_next"][rows].copy_(tx[k + 1] if k + 1 < args.steps else actions)
        digests[f"velocity {d}"], digests[f"actions {d}"] = digest(tv.numpy()), digest(actions.numpy())
    digests["feature"] = digest(feat.numpy())

    # the update: micro-batches of the store's rows in a fixed order
    coef = device.from_numpy(trainer, coefficients(sde, np.full(n, k)))
    old = device.Array(trainer, (n,))
    trainer.flow_log_prob(store["v"], store["x"], store["x_next"], coef, n, horizon=args.execute, dims=synthetic.ENV_ACTION_DIM, log_prob=old)
    advantage = device.from_numpy(trainer, rng.standard_normal(n).astype(np.float32))
    weight = device.from_numpy(trainer, np.ones(n, dtype=np.float32))
    order = rng.permutation(n).astype(np.int64)
    order_dev = device.from_numpy(trainer, order)
    m = min(M, n)
    rows_dev, rows_host = order_dev[:m], order[:m]
    staged, x, v, cot = device.Array(trainer, (m, record_bytes), np.uint8), device.Array(trainer, (m, H, A)), device.Array(trainer, (m, H, A)), \
        device.Array(trainer, (m, H, A))
    step_times = np.full(m, ode.times[k], dtype=np.float32)
    scale = ppo.loss_scale(4 * m)
    trainer.zero_gradients()

    def fetch():
        records.take(rows_dev, out=staged)

    def forward():
        store["x"].take(rows_dev, out=x)
        trainer.policy_forward_kept(x, step_times, v)

    def loss():
        trainer.flow_ppo_backward(v, x, store["x_next"], coef, old, advantage, weight, m, cot, horizon=args.execute, dims=synthetic.ENV_ACTION_DIM,
                                  clip=0.2, scale=scale, rows=rows_dev)

    norms = []

    def backward_and_all():  # a backward needs its own forward: the pieces before it run untimed inside
        trainer.policy_import(records, rows=rows_dev)
        forward()
        loss()
        trainer.synchronize()
        t0 = time.perf_counter()
        trainer.policy_backward(cot)
        trainer.synchronize()
        backward_ms.append(1e3 * (time.perf_counter() - t0))

    timed("fetch", fetch)
    timed("import", lambda: trainer.policy_import(staged))
    forward()
    digests["update velocity, gathered records"] = digest(v.numpy())
    timed("rows", lambda: trainer.policy_import(records, rows=rows_dev))
    timed("forward", forward)
    timed("loss", loss)
    digests["update velocity"], digests["cotangent"] = digest(v.numpy()), digest(cot.numpy())
    backward_ms = []
    if profile:
        native.profile_reset()
    for _ in range(args.repeats):
        backward_and_all()
    if profile:
        print("---- import + forward + loss + backward: the engine's profile, per micro-batch", flush=True)
        native.profile_report(args.repeats)
    times["backward"] = backward_ms

    def step():
        norms.append(trainer.optimizer_step(1e-6).grad_total_norm)

    timed("step", step, repeats=3)
    digests["gradient norms"] = " ".join(f"{g:.6f}" for g in norms)
    parameters = hashlib.sha256()
    for p in trainer.params():
        if p.grad is not None:
            t = np.empty(p.shape, dtype=np.uint16 if p.dtype == "bf16" else np.float32)
            trainer.read_param_bytes(p.index, t)
            parameters.update(t.tobytes())
    digests["parameters"] = parameters.hexdigest()[:12]
    print(f"width {W}, micro-batch {m}, {args.cameras} camera slots, {args.steps} sampler steps, GEMM algorithms {args.gemm_algo}"
          f"{', sampler graph' if args.graph else ''}; median of {args.repeats} (min .. max), ms", flush=True)
    for name in ("prefix", "sampler", "export", "fetch", "import", "rows", "forward", "loss", "backward", "step"):
        s = times[name]
        print(f"  {name:9s} {statistics.median(s):9.3f}  ({min(s):.3f} .. {max(s):.3f})", flush=True)
    decision = sum(statistics.median(times[name]) for name in ("prefix", "sampler", "export"))
    micro = sum(statistics.median(times[name]) for name in ("rows", "forward", "loss", "backward"))
    print(f"  a decision {decision:.2f} ms = {decision / W:.3f} ms per environment; a micro-batch {micro:.2f} ms = {micro / m:.3f} ms per transition", flush=True)
    print("  digests: " + "; ".join(f"{name} {value}" for name, value in digests.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
