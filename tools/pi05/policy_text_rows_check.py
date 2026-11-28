"""A sample's rollout must not depend on the text lengths of the samples beside it.

The policy schedule's prefix pass computes the text columns up to the batch's last valid one, so the number of rows a
batch computes follows its longest prompt. The pinned GEMM algorithms are declared at the whole layout's rows per
sample whatever a batch computes, and a row does not depend on its call's rows: a sample's feature and velocity are
then the same bits beside a prompt of any length. This tool computes one observation (a short prompt) beside a second
whose prompt takes every length from 1 to the text columns, and compares the first's feature and its velocity at a
fixed (x, t) with what it gives beside the longest (the whole layout).

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_text_rows_check.py --checkpoint model.safetensors

The last line is `POLICY_TEXT_ROWS PASS` or `FAIL`; the lengths whose bits differ are listed.
"""

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flashrt_train import device  # noqa: E402
from flashrt_train.rl.envs import synthetic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--short", type=int, default=3, help="the first sample's prompt length")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=8.0)
    args = ap.parse_args()
    T, H, A = args.text_tokens, 10, synthetic.ACTION_DIM
    policy = synthetic.Policy(args.checkpoint, text_tokens=T, arena_gib=args.arena_gib, cameras=args.cameras, device=args.device,
                              trainer_kwargs={"gemm_algo": "invariant"})
    trainer = policy.trainer
    pool = synthetic.Pool(2, seed=0)
    for i in range(2):
        pool._start[i], pool._decision[i] = 1000 + i, 0
    obs = [pool._observation(i) for i in range(2)]
    rng = np.random.default_rng(0)
    ids = [int(t) for t in rng.integers(10, 2000, size=T)]
    x = device.from_numpy(trainer, rng.standard_normal((2, H, A), dtype=np.float32))
    v, feature = device.Array(trainer, (2, H, A)), device.Array(trainer, (2, trainer.policy_feature_dim()))
    times = np.full(2, 0.6, dtype=np.float32)

    def first(length):
        """The first sample's feature and velocity beside a prompt of `length` tokens."""
        policy.prefix(policy.observation(obs, [tuple(ids[:args.short]), tuple(ids[:length])]))
        trainer.policy_prefix_features(feature)
        trainer.policy_velocity(x, times, v)
        return feature.numpy()[0].copy(), v.numpy()[0].copy()

    whole_feature, whole_velocity = first(T)
    differ = []
    for length in range(1, T):
        f, vel = first(length)
        if f.tobytes() != whole_feature.tobytes() or vel.tobytes() != whole_velocity.tobytes():
            differ.append(length)
    print(f"a sample of {args.short} text tokens beside prompts of 1 to {T - 1} tokens, against beside one of {T} (the whole layout of "
          f"{args.cameras * 256 + T} rows): its feature and velocity differ at {len(differ)} of {T - 1} lengths"
          + (f": {differ}" if differ else ""), flush=True)
    print("POLICY_TEXT_ROWS PASS" if not differ else "POLICY_TEXT_ROWS FAIL", flush=True)
    return 0 if not differ else 1


if __name__ == "__main__":
    sys.exit(main())
