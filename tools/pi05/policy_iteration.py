"""Iterations of the on-policy loop without a simulator: what each one computed, its checks on itself, its time by phase.

The loop of `flashrt_train.rl` (collection, the critic's values and the advantages, the replay check, the update) on
`flashrt_train.rl.envs.synthetic`: episodes of addressed length and views of addressed pixels, so that an iteration is
a function of the checkpoint and the seed. It prints, per iteration,

  * a digest of every field the rollout left (the scored step's x, velocity and next point, the features, the rollout's
    log-probabilities), of the advantages, and of the trained parameters after the update: two builds or two record
    placements of one arithmetic print the same lines;
  * the replay check (zero, or a defect) and the update's readings;
  * with `--phases`, the time of the rollout per decision and of the update per optimizer step, phase by phase (every
    lap closed by a device synchronization).

`--dump` writes the fields themselves; `--force` takes such a file's critic values, advantages, weights and batches
instead of this run's own (the policy's update on another run's inputs: the parameters after it are then comparable
bit for bit whatever the two runs' critics and orders are).

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_iteration.py --checkpoint model.safetensors \
        [--envs 8 --rollouts 1 --global-batch 32 --micro-batch 16] [--records host] [--phases] [--dump out.npz]
"""

import argparse
import hashlib
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flashrt_train import native  # noqa: E402
from flashrt_train.rl import group, ppo, readings, returns, value  # noqa: E402
from flashrt_train.rl.buffer import RolloutBuffer  # noqa: E402
from flashrt_train.rl.collect import Collector  # noqa: E402
from flashrt_train.rl.draws import Draws  # noqa: E402
from flashrt_train.rl.envs import synthetic  # noqa: E402
from flashrt_train.rl.phases import Phases  # noqa: E402
from flashrt_train.rl.records import RecordLayout, Records  # noqa: E402

TRAINING, STARTS, REPLAY, UPDATE = 0, 3, 4, 5


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="model.safetensors")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--rollouts", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--chunks", type=int, default=6, help="decisions an episode has at most (the step limit, in chunks)")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--execute", type=int, default=10)
    ap.add_argument("--noise-level", type=float, default=0.5)
    ap.add_argument("--update-epochs", type=int, default=2)
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--adamw", default="fused_fp32_master", choices=("fused_fp32_master", "foreach", "fused_bf16"))
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--cameras", type=int, default=2, choices=(2, 3))
    ap.add_argument("--records", default="device", choices=("device", "host"))
    ap.add_argument("--full-records", action="store_true")
    ap.add_argument("--groups", type=int, default=1)
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--replay-check", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=16.0)
    ap.add_argument("--phases", action="store_true")
    ap.add_argument("--dump", default=None, help="file for every iteration's fields")
    ap.add_argument("--force", default=None, help="a dump whose critic values, advantages, weights and batches replace this run's")
    return ap.parse_args()


def main():
    args = parse()
    max_steps = args.chunks * args.execute
    slots = args.envs * args.rollouts * args.chunks
    policy = synthetic.Policy(args.checkpoint, text_tokens=args.text_tokens, trainable=True, arena_gib=args.arena_gib, cameras=args.cameras,
                              device=args.device, trainer_kwargs={"gemm_algo": args.gemm_algo, "adamw": args.adamw, "beta1": 0.9, "beta2": 0.95,
                                                                  "eps": 1e-8, "weight_decay": 0.01, "max_grad_norm": 1.0})
    trainer = policy.trainer
    trainer.set_gradient_accumulation(True)
    pool = synthetic.Pool(args.envs, seed=args.seed, max_chunks=args.chunks)
    prompts = [synthetic.prompt(i, seed=args.seed, high=min(24, args.text_tokens)) for i in range(args.envs)]
    phases = Phases(trainer.synchronize) if args.phases else Phases()
    draws = Draws(args.seed)
    collector = Collector(policy, pool, prompts, action_dim=synthetic.ACTION_DIM, steps=args.steps, noise_level=args.noise_level, execute=args.execute,
                          max_steps=max_steps, draws=draws, reward=5.0, phases=phases, bootstrap=args.bootstrap)
    feature_dim = collector.feature_dim
    forced = np.load(args.force) if args.force else None
    init = [forced[f"critic_init_{i}"] for i in range(8)] if forced is not None and "critic_init_0" in forced else None
    head = value.value_head(trainer, feature_dim, seed=args.seed, init=init)
    values_of = value.values_of(head, trainer)
    records = Records(trainer.policy_record_bytes(), slots, horizon=policy.horizon, text_tokens=args.text_tokens,
                      absent_cameras=[2] if args.cameras == 3 else [], trainer=trainer, placement=args.records, full=args.full_records,
                      layout=RecordLayout(cameras=args.cameras))
    trained = [p for p in trainer.params() if p.grad is not None]
    print(f"{args.envs} environments x {args.rollouts} episodes of up to {args.chunks} decisions ({slots} slots); records {records.stored / 2**20:.1f} MiB "
          f"each on the {'device' if records.on_device else 'host'}; global batch {args.global_batch}, micro-batch {args.micro_batch}, "
          f"{args.update_epochs} epochs; {len(trained)} trained parameters", flush=True)
    dump = {f"critic_init_{i}": t for i, t in enumerate(head.read())}

    def report(title, per, unit):
        seconds = phases.take()
        if seconds:
            total = sum(seconds.values())
            print(f"       {title}: {total:.2f} s synchronized, {1e3 * total / per:.2f} ms per {unit}: "
                  + ", ".join(f"{name} {1e3 * t / per:.2f}" for name, t in sorted(seconds.items(), key=lambda kv: -kv[1])), flush=True)
            if native.profile_enabled():
                native.profile_report(per)
                native.profile_reset()

    for iteration in range(args.iterations):
        tag = f"[{iteration}]"
        phases.take()
        collector.calls = 0
        t0 = time.time()
        buffer = RolloutBuffer(slots, policy.horizon, synthetic.ACTION_DIM, feature_dim, trainer)
        ledger = RolloutBuffer(slots, 0, 0, feature_dim, trainer)
        places, wins = [], 0
        for r in range(args.rollouts):
            round_id = iteration * args.rollouts + r
            starts = [[draws.index((STARTS, round_id), i, 1000)] for i in range(args.envs)]
            keys = [(TRAINING, round_id * args.envs + i) for i in range(args.envs)]
            first = buffer.n
            success, rows_of, steps = collector.episodes(range(args.envs), starts, keys, (TRAINING, round_id), buffer, records, groups=args.groups)
            wins += sum(success.values())
            report_ = group.round_report(buffer, first, rows_of, steps, success, list(range(args.envs)))
            places.append(group.merge_round(ledger, [report_], values_of, gamma=0.99, lam=0.95, max_steps=max_steps)[0])
        t_roll = time.time() - t0
        n = ledger.n
        places = np.concatenate(places)
        report(f"rollout phases, {collector.calls} batched decisions", collector.calls, "decision")
        if forced is not None:  # another run's critic and batches on this run's rollout
            ledger.value[:n] = forced[f"value_{iteration}"]
            adv_n, weight, ret = forced[f"advantage_{iteration}"], forced[f"weight_{iteration}"], forced[f"returns_{iteration}"]
            order_replay, parts = forced[f"replay_{iteration}"], [forced[f"part_{iteration}_{j}"] for j in range(int(forced[f"parts_{iteration}"]))]
        else:
            adv_n, weight, ret = returns.normalize(ledger.advantage[:n]), ledger.weight[:n].copy(), ledger.returns[:n].copy()
            order_replay = draws.permutation((REPLAY, 0), iteration, n)
            parts = [p for p in np.array_split(draws.permutation((UPDATE, 0), iteration, n), max(n // args.global_batch, 1)) if len(p)]
        local_of = group.local_rows(n, places)
        transitions = ppo.Transitions(trainer, buffer, records, collector.ode, collector.sde, horizon=args.execute, dims=synthetic.ENV_ACTION_DIM,
                                      phases=phases)
        fields = {"x": buffer.x[:n].numpy(), "v": buffer.v[:n].numpy(), "x_next": buffer.x_next[:n].numpy(), "feat": buffer.feat[:n].numpy(),
                  "k": buffer.k[:n].copy(), "reward": buffer.reward[:n].copy(), "log_prob": transitions.old[:n].numpy()}
        print(f"{tag} rollout: {n} transitions, {wins} of {args.envs * args.rollouts} episodes succeeded; "
              + ", ".join(f"{name} {digest(a)}" for name, a in fields.items()), flush=True)
        check = readings.replay_check(transitions, local_of[order_replay], micro_batch=args.micro_batch, limit=args.replay_check, clip=0.2)
        print(f"{tag} replay: {check['replay_differing']} of {check['replay_elements']} velocity elements differ, log-ratio at most "
              f"{check['joint_logprob_gap_max']:.2e}, ratio in [{check['ratio_min']:.6f}, {check['ratio_max']:.6f}]", flush=True)
        phases.take()
        t1 = time.time()
        stats = ppo.update(trainer, head, transitions, adv_n[places], ret, weight[places], parts,  # this process's rows of the ledger's
                           lr=args.lr, value_lr=args.value_lr, epochs=args.update_epochs,
                           global_batch=args.global_batch, micro_batch=args.micro_batch, clip=0.2, value_clip=0.2, huber_delta=10.0, ledger=ledger,
                           local_of=local_of, world=1)
        t_update = time.time() - t1
        report(f"update phases, {len(stats['loss'])} optimizer steps", len(stats["loss"]), "step")
        after = readings.stored_values(trainer, trained)
        parameters = hashlib.sha256()
        for t in after:
            parameters.update(np.ascontiguousarray(t).tobytes())
        print(f"{tag} update: {len(stats['loss'])} steps; advantages {digest(adv_n)}; gradient norms "
              + " ".join(f"{g:.6f}" for g in stats["grad_norm"][:4]) + f"; kl {np.mean(stats['kl']):+.3e}, clipped {np.mean(stats['clipped']):.3f}, "
              f"value loss {np.mean(stats['vloss']):.4f} (critic gradient {np.mean(stats['value_grad_norm']):.4f}); parameters "
              f"{parameters.hexdigest()[:16]}; rollout {t_roll:.1f} s, update {t_update:.1f} s", flush=True)
        dump.update({f"{name}_{iteration}": a for name, a in fields.items()})
        dump.update({f"value_{iteration}": ledger.value[:n].copy(), f"advantage_{iteration}": adv_n, f"weight_{iteration}": weight,
                     f"returns_{iteration}": ret, f"replay_{iteration}": order_replay, f"parts_{iteration}": np.int64(len(parts)),
                     f"grad_norm_{iteration}": np.asarray(stats["grad_norm"], dtype=np.float32),
                     f"clip_coefficient_{iteration}": np.asarray(stats["clip_coefficient"], dtype=np.float32),
                     f"loss_{iteration}": np.asarray(stats["loss"]), f"kl_{iteration}": np.asarray(stats["kl"]),
                     f"parameters_{iteration}": np.frombuffer(parameters.digest(), dtype=np.uint8)})
        dump.update({f"part_{iteration}_{j}": p for j, p in enumerate(parts)})
    if args.dump:
        np.savez(args.dump, **dump)
    return 0


if __name__ == "__main__":
    sys.exit(main())
