"""The rollout's chunks from FlashRT's pipeline against the trainer's policy schedule, on one device.

FlashRT's Pi0.5 binding in its train_isomorphic arithmetic and the trainer in the aligned settings
(flashrt_train.rl.flashrt_sampler): the same observations, prompt, noise and schedules must give the same chunks and
traces, bit for bit, before and after the trainer's weights move and are handed to FlashRT.

    python tools/pi05/flashrt_sampler_check.py --checkpoint-dir <pi05_libero checkpoint dir> \\
        --observations <npz: img_<i>, wrist_<i>> [--tokenizer <paligemma_tokenizer.model>]

Checks (each prints PASS or FAIL; the last line is FLASHRT_SAMPLER PASS / FAIL):
  * the prompt's tokens are FlashRT's and the trainer's alike;
  * the deterministic sampler and the stochastic schedule (its noisy step at the first, a middle and the last step):
    every observation's actions and every step's state and velocity, FlashRT against the trainer, bit for bit;
  * a trained parameter moved on the trainer and handed to FlashRT (load_weights): the chunks still equal, and differ
    from the ones before the move (a control: the move reaches both sides).
"""

import argparse
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint-dir", required=True)
ap.add_argument("--observations", required=True, help="npz with img_<i> and wrist_<i> (uint8 224x224x3), n observations")
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--prompt", default="put both the alphabet soup and the tomato sauce in the basket")
ap.add_argument("--horizon", type=int, default=10)
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--noise-level", type=float, default=0.5)
ap.add_argument("--text-tokens", type=int, default=40)
ap.add_argument("--n", type=int, default=8)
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


obs_file = np.load(args.observations, allow_pickle=True)
obs = [{"image": obs_file[f"img_{i}"], "wrist_image": obs_file[f"wrist_{i}"]} for i in range(args.n)]
prompts = [args.prompt] * args.n
policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, horizon=args.horizon, trainable=True)
trainer = policy.trainer
sampler = FlashRTSampler(args.checkpoint_dir, horizon=args.horizon, steps=args.steps, cameras=2, prefix_rows=trainer.prefix_len())

# the prompt's tokens
from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids  # noqa: E402

mine, mask = policy.tokens([args.prompt])
theirs = list(_prompt_token_ids(args.prompt))
expect(list(mine[0][: int(mask[0].sum())]) == theirs, f"the prompt's {len(theirs)} tokens are FlashRT's and the trainer's alike")

ode, sde = flow_schedule(args.steps), flow_schedule(args.steps, args.noise_level)
rng = np.random.default_rng(5)
noise = rng.standard_normal((args.n, args.horizon, 32)).astype(np.float32)
H = (args.n, args.horizon, 32)
S = (args.steps, args.n, args.horizon, 32)
d_noise, d_actions, d_x, d_v, d_eps = (device.Array(trainer, s) for s in (H, H, S, S, S))


def engine(schedule, eps):
    policy.prefix(policy.observation(obs, prompts))
    d_noise.set(noise)
    if eps is not None:
        d_eps.set(eps)
    t, a, b, s = schedule
    trainer.policy_sample_schedule(d_noise, d_actions, times=t, a=a, b=b, sigma=s, step_noise=d_eps if eps is not None else None,
                                   trace_x=d_x, trace_v=d_v)
    trainer.synchronize()
    return d_actions.numpy().copy(), d_x.numpy().copy(), d_v.numpy().copy()


def compare(name, schedule, eps):
    mine = engine(schedule, eps)
    theirs = sampler.sample(obs, prompts, noise, schedule, eps)
    differ = [int((m.view(np.uint32) != t.view(np.uint32)).sum()) for m, t in zip(mine, theirs)]
    expect(differ == [0, 0, 0], f"{name}: actions, states, velocities differing: {differ} of {[m.size for m in mine]}")
    return mine


compare("the deterministic sampler", ode, None)
for k in sorted({0, args.steps // 2, args.steps - 1}):
    eps = np.zeros(S, np.float32)
    eps[k] = rng.standard_normal(S[1:]).astype(np.float32)
    before = compare(f"the stochastic schedule, its noisy step {k}", one_stochastic_step(ode, sde, k), eps)

# a trained parameter moved, handed to FlashRT
import torch  # noqa: E402

target = next(p for p in trainer.params() if p.grad is not None and p.name.endswith("action_out_proj.weight"))
dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[target.dtype]
value = torch.empty(target.shape, dtype=dtype, device="cuda")
trainer.read_param(target.index, value)
value.mul_(1.01)
trainer.write_param(target.index, value)
trainer.synchronize()
seconds = sampler.load_weights(trainer)
after = compare(f"after {target.name} moved and was handed to FlashRT ({seconds:.2f} s)", one_stochastic_step(ode, sde, k), eps)
expect(not np.array_equal(after[0], before[0]), "control: the moved parameter changes the chunks on both sides")

print("FLASHRT_SAMPLER " + ("PASS" if failures == 0 else "FAIL"), flush=True)
sys.exit(1 if failures else 0)
