"""A decision from FlashRT's batched pipeline against the trainer's own prefix and policy schedule, on one device.

FlashRT's Pi0.5 binding in its train_isomorphic arithmetic, batched, and the trainer in the aligned settings
(flashrt_train.rl.flashrt_sampler): the same observations, prompts, noise and schedules must give the same chunks
and traces, and FlashRT's prefix handed to the trainer must leave what the trainer's own prefix leaves, bit for bit,
before and after the trainer's weights move and are handed to FlashRT.

    python tools/pi05/flashrt_sampler_check.py --checkpoint-dir <pi05_libero checkpoint dir> \\
        --observations <npz: img_<i>, wrist_<i>> [--tokenizer <paligemma_tokenizer.model>]

Checks (each prints PASS or FAIL; the last line is FLASHRT_SAMPLER PASS / FAIL):
  * the prompts' tokens are FlashRT's and the trainer's alike;
  * for the deterministic sampler and the stochastic schedule (its noisy step at the first, a middle and the last
    step), over observations with two prompts: every observation's actions and every step's state and velocity,
    FlashRT against the trainer; the critic's features from FlashRT's prefix; the trainer's schedule from FlashRT's
    prefix; the velocities at a trace state from each prefix's exported records (the update's replay);
  * every trained parameter moved on the trainer and handed to FlashRT (load_weights): the chunks still equal, and differ
    from the ones before the move (a control: the move reaches both sides).
"""

import argparse
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint-dir", required=True)
ap.add_argument("--observations", required=True, help="npz with img_<i> and wrist_<i> (uint8 224x224x3)")
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--prompts", nargs="+", default=["put both the alphabet soup and the tomato sauce in the basket",
                                                  "put both the alphabet soup and the cream cheese box in the basket"])
ap.add_argument("--horizon", type=int, default=10)
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--noise-level", type=float, default=0.5)
ap.add_argument("--text-tokens", type=int, default=40)
ap.add_argument("--n", type=int, default=16, help="observations a decision (the file's, in turn)")
args = ap.parse_args()

from flashrt_train.rl.flashrt_sampler import FlashRTSampler, use_aligned_settings  # noqa: E402

use_aligned_settings()  # before the trainer is made

from flashrt_train import device  # noqa: E402
from flashrt_train.rl.envs.libero import Policy  # noqa: E402
from flashrt_train.rl.flow import flow_schedule, one_stochastic_step  # noqa: E402

failures = 0


def expect(ok, what):
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def bits(a, b):
    return int((np.asarray(a).view(np.uint32) != np.asarray(b).view(np.uint32)).sum())


obs_file = np.load(args.observations, allow_pickle=True)
count = int(obs_file["n"]) if "n" in obs_file else len([k for k in obs_file.files if k.startswith("img_")])
n = args.n
obs = [{"image": obs_file[f"img_{i % count}"], "wrist_image": obs_file[f"wrist_{i % count}"]} for i in range(n)]
prompts = [args.prompts[i % len(args.prompts)] for i in range(n)]
policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, horizon=args.horizon, trainable=True)
trainer = policy.trainer
sampler = FlashRTSampler(args.checkpoint_dir, horizon=args.horizon, steps=args.steps, cameras=2, prefix_rows=trainer.prefix_len(),
                         text_tokens=args.text_tokens, batch=n)

from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids  # noqa: E402

rows, masks = policy.tokens(args.prompts)
alike = all(list(rows[i][: int(masks[i].sum())]) == list(_prompt_token_ids(p)) for i, p in enumerate(args.prompts))
expect(alike, f"the {len(args.prompts)} prompts' tokens are FlashRT's and the trainer's alike")
_, masks = policy.tokens(prompts)

S, H = args.steps, args.horizon
shape, steps_shape = (n, H, 32), (S, n, H, 32)
d_noise, d_actions, d_x, d_v, d_eps = (device.Array(trainer, s) for s in (shape, shape, steps_shape, steps_shape, steps_shape))
feat = device.Array(trainer, (n, trainer.policy_feature_dim()))
records = [device.Array(trainer, (n, trainer.policy_record_bytes()), np.uint8) for _ in range(2)]
rng = np.random.default_rng(5)
ode, sde = flow_schedule(S), flow_schedule(S, args.noise_level)


def trainer_schedule(schedule, noise, eps):
    t, a, b, s = schedule
    d_noise.set(noise)
    d_eps.set(eps)
    trainer.policy_sample_schedule(d_noise, d_actions, times=t, a=a, b=b, sigma=s, step_noise=d_eps if s is not None else None,
                                   trace_x=d_x, trace_v=d_v)
    trainer.synchronize()
    return d_actions.numpy().copy(), d_x.numpy().copy(), d_v.numpy().copy()


def decision(name, schedule, eps, noise):
    policy.prefix(policy.observation(obs, prompts))                     # the trainer's own prefix
    own = trainer_schedule(schedule, noise, eps)
    trainer.policy_prefix_features(feat)
    trainer.policy_export(records[0])
    trainer.synchronize()
    feat_own = feat.numpy().copy()
    theirs = [x.copy() for x in sampler.sample(obs, prompts, noise, schedule, eps)]
    sampler.hand_over(trainer, masks)                                    # FlashRT's prefix, the trainer's to keep
    trainer.policy_prefix_features(feat)
    trainer.policy_export(records[1])
    trainer.synchronize()
    given = trainer_schedule(schedule, noise, eps)
    differ = [bits(m, t) for m, t in zip(own, theirs)]
    expect(differ == [0, 0, 0], f"{name}: actions, states, velocities differing: {differ} of {[m.size for m in own]}")
    expect(bits(feat.numpy(), feat_own) == 0, f"{name}: the critic's features from FlashRT's prefix")
    expect([bits(g, m) for g, m in zip(given, own)] == [0, 0, 0], f"{name}: the trainer's schedule from FlashRT's prefix")
    k = S // 2
    velocities = []
    for rec in records:
        trainer.policy_import(rec)
        x, out = device.Array(trainer, shape), device.Array(trainer, shape)
        x.set(own[1][k])
        trainer.policy_velocity(x, np.full(n, schedule[0][k], np.float32), out)
        trainer.synchronize()
        velocities.append(out.numpy().copy())
    expect(bits(*velocities) == 0, f"{name}: the update's replay of the records (velocities at a trace state)")
    return theirs[0]


decision("the deterministic sampler", ode, np.zeros(steps_shape, np.float32), rng.standard_normal(shape).astype(np.float32))
for k in sorted({0, S // 2, S - 1}):
    eps = np.zeros(steps_shape, np.float32)
    eps[k] = rng.standard_normal(steps_shape[1:]).astype(np.float32)
    noise = rng.standard_normal(shape).astype(np.float32)
    before = decision(f"the stochastic schedule, its noisy step {k}", one_stochastic_step(ode, sde, k), eps, noise)

# a trained parameter moved, handed to FlashRT
import torch  # noqa: E402

trained = [p for p in trainer.params() if p.grad is not None]
for target in trained:
    dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[target.dtype]
    value = torch.empty(target.shape, dtype=dtype, device="cuda")
    trainer.read_param(target.index, value)
    value.mul_(1.01)
    trainer.write_param(target.index, value)
trainer.synchronize()
seconds = sampler.load_weights(trainer)
after = decision(f"after the {len(trained)} trained parameters moved and were handed to FlashRT ({seconds:.2f} s)",
                 one_stochastic_step(ode, sde, k), eps, noise)
expect(not np.array_equal(after, before), "control: the moved parameter changes the chunks on both sides")

print("FLASHRT_SAMPLER " + ("PASS" if failures == 0 else "FAIL"), flush=True)
sys.exit(1 if failures else 0)
