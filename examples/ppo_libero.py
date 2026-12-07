"""On-policy fine-tuning of pi0.5 on LIBERO with the rollout and the update on one arithmetic.

PPO over the flow policy's denoising chain (piRL, arXiv 2510.25889, Flow-SDE): at every environment step one
denoising step, drawn for the batch, is the flow-SDE transition and the others are deterministic; the policy's
log-probability is that transition's over the executed part of the action chunk; the action expert trains, the vision
tower and the language model do not; a value head reads the language model's features. Where the paper is silent the
defaults follow its reference implementation (RLinf): GAE over chunks without a bootstrap past the episode's end,
advantages normalized over the iteration, every episode weighing the same in the loss, a clipped Huber value loss, one
optimizer step per global batch accumulated over micro-batches, a few epochs over the same batches. The scale is that
implementation's small recipe (global batch 256, learning rate 1e-6).

The rollout is FlashRT-Train's policy schedule and so is the update: every transition's prefix is kept as a record,
and the update evaluates the action expert against it without running the vision tower and the language model again.
With `--gemm-algo invariant` the update's forward returns the rollout's velocity bit for bit, so every probability
ratio is exactly 1 before a parameter moves. With `--gemm-algo heuristic` the same engine picks its GEMM algorithms
per call shape, as a framework does: the control arm.

With `--devices 0,1` the loop is a data-parallel group (`flashrt_train.rl.group`): a process per device, each with
its share of the environments and the prefix records of what it collected. The episodes are the ones one device would
have collected; the critic, the advantages and the batches are one device's, kept on rank 0; the policy's gradient is
the ranks' sum.

Each iteration prints what the update's forward makes of the fresh rollout before any step, then the update's
statistics, the success rates and where the time went; `--mismatch-gradient` adds the first global batch's gradient
under the rollout's log-probabilities next to the one under a rescored reference.

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/ppo_libero.py \
        --checkpoint-dir <dir> --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> \
        --suite libero_10 --tasks 0,7 --iterations 100 --json run.jsonl
"""

import argparse
import json
import time

import numpy as np

from flashrt_train import native
from flashrt_train.rl import checkpoint, group, ppo, readings, returns, value, weights
from flashrt_train.rl.buffer import RolloutBuffer
from flashrt_train.rl.collect import Collector
from flashrt_train.rl.draws import Draws
from flashrt_train.rl.envs.libero import ACTION_DIM, ENV_ACTION_DIM, EnvPool, Policy, Tasks, reset_check
from flashrt_train.rl.flow import SDE_STEPS
from flashrt_train.rl.phases import Phases
from flashrt_train.rl.records import RecordLayout, Records

TRAINING, EVALUATION, CHECK, STARTS, REPLAY, UPDATE = 0, 1, 2, 3, 4, 5  # key spaces: episodes of each kind, the rounds' initial states, the orders rows are read in


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--libero", required=True)
    ap.add_argument("--sim-python", required=True)
    ap.add_argument("--libero-config", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0", help="comma-separated task indices; the environments are dealt round robin")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--rollouts", type=int, default=2, help="episodes per environment per iteration")
    ap.add_argument("--workers", type=int, default=0,
                    help="simulator processes (default: --envs). A multiple of --envs collects that many of an iteration's "
                         "rounds at the same time, each round in its own groups: the episodes, and where their tasks' resets "
                         "repeat the iteration, are those of --envs x --rollouts, collected sooner")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--steps", type=int, default=5, help="denoising steps")
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk")
    ap.add_argument("--max-steps", type=int, default=480, help="episode length in environment steps")
    ap.add_argument("--noise-level", type=float, default=0.5, help="the flow-SDE transition's noise level")
    ap.add_argument("--sde-step", default="euler-maruyama", choices=SDE_STEPS,
                    help="the stochastic step's discretization: Euler-Maruyama, or the step that keeps the path's marginal "
                         "(its last step has no noise and is never the scored one)")
    ap.add_argument("--scored-steps", default=None,
                    help="comma-separated denoising steps the stochastic one is drawn among (default: every step that has noise)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="an episode the step limit cut is valued past its last decision by the critic (default: the limit is an end)")
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--global-batch", type=int, default=256, help="rollout slots (environments x episodes x chunks) per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=64, help="transitions per backward; a global batch accumulates over them")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--lr-iterations", type=int, default=1000, help="the cosine schedule's length in iterations")
    ap.add_argument("--min-lr-rate", type=float, default=0.1)
    ap.add_argument("--adamw", default="fused_fp32_master", choices=("fused_fp32_master", "foreach", "fused_bf16"),
                    help="fp32 master weights under the bf16 model, or the host's in-place bf16 AdamW")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--value-clip", type=float, default=0.2)
    ap.add_argument("--huber-delta", type=float, default=10.0)
    ap.add_argument("--reward", type=float, default=5.0, help="reward at success")
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--cameras", type=int, default=2, choices=(2, 3),
                    help="camera slots the model runs: 2 leaves the absent third out of the tower and the prefix, 3 feeds it a "
                         "blank image with its mask off (the host policy's form)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-every", type=int, default=5, help="iterations between deterministic evaluations (0: never)")
    ap.add_argument("--eval-rounds", type=int, default=1, help="evaluation episodes per environment (the first initial states)")
    ap.add_argument("--eval-episodes", type=int, default=0,
                    help="evaluation episodes per task instead: exactly its first initial states, whatever the number of environments")
    ap.add_argument("--records", default="device", choices=("device", "host"),
                    help="where the prefix records wait for the update: on the policy's device (a batch of them is picked without "
                         "leaving it), or in page-locked host memory when the device has no room for an iteration's records")
    ap.add_argument("--records-device-gib", type=float, default=0.0,
                    help="with --records host: this much of the records' store on the device (its first rows), the rest on the host")
    ap.add_argument("--full-records", action="store_true", help="keep the absent camera's columns in the stored records")
    ap.add_argument("--replay-check", type=int, default=1024, help="transitions the update's forward re-reads before the first step")
    ap.add_argument("--sampler", default="engine", choices=("engine", "flashrt"),
                    help="what samples the rollout's chunks: the trainer's policy schedule, or FlashRT's Pi0.5 pipeline in its "
                         "train_isomorphic arithmetic (the trainer then runs the aligned settings; the same bits, the trainer's weights "
                         "handed to FlashRT after every update; flashrt_train.rl.flashrt_sampler)")
    ap.add_argument("--mismatch-gradient", action="store_true",
                    help="per iteration, the first global batch's gradient from the rollout's log-probabilities against the one "
                         "from the update forward's own (the reference a rescoring pass would give): their cosine and norms")
    ap.add_argument("--phases", action="store_true",
                    help="time the rollout and the update phase by phase, each closed by a device synchronization (the run is "
                         "slower for it); with FRT_TRAIN_SYNC_PROFILE set, the engine's own ranges and operations as well")
    ap.add_argument("--groups", type=int, default=2,
                    help="groups of environments that take turns: a group simulates its chunk while the policy serves the next "
                         "(1: every environment in one batch, the device idle while they simulate; the transitions are the same)")
    ap.add_argument("--keep-scene", action="store_true",
                    help="an environment's resets after its first keep the scene and set only its state, at a fraction of a "
                         "reset's time. The same episodes only for some tasks: the check of tools/pi05/libero_reset_check.py "
                         "runs first for the tasks given, and a task that fails it stops the run; with --batch-check the "
                         "simulator part compares such a reset with the rebuilding one under the policy's actions")
    ap.add_argument("--batch-check", action="store_true",
                    help="before the first iteration, on one recorded stochastic round: the policy on every decision's batch "
                         "against its two halves, the simulator on the round's own actions again, and the round collected "
                         "in one group against the same round collected in two")
    ap.add_argument("--save", default=None, help="file for the trained parameters and the value head after the last iteration")
    ap.add_argument("--checkpoint", default=None, help="file for the run's state (parameters, optimizer, critic), rewritten as it goes")
    ap.add_argument("--checkpoint-every", type=int, default=10, help="iterations between checkpoints")
    ap.add_argument("--resume", default=None, help="a checkpoint to continue from: the run goes on as if it had not stopped")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--egl-device", default=None,
                    help="where the simulators render: one device for every rank, or comma-separated, one per rank (default: "
                         "device 0, in a group each rank's own). Rendering beside the policy takes device time from its decisions")
    ap.add_argument("--devices", default=None,
                    help="CUDA ordinals, one rank each: a data-parallel group, each rank with its share of the environments, "
                         "keeping its records on its device")
    ap.add_argument("--arena-gib", type=float, default=16.0)
    ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    args.workers = args.workers or args.envs
    if args.workers % args.envs or not 1 <= args.workers // args.envs <= args.rollouts:
        raise SystemExit(f"--workers {args.workers}: a multiple of --envs ({args.envs}), at most --envs x --rollouts "
                         "(fewer simulators than a round has episodes is not built)")
    args.render = render_devices(args.egl_device, [int(d) for d in args.devices.split(",")] if args.devices else None)
    return args


def render_devices(given, devices):
    """The device each rank's simulators render on: `given` is --egl-device, `devices` the ranks' own (None: one rank)."""
    world = len(devices) if devices else 1
    if given is None:
        return list(devices) if world > 1 else [0]
    try:
        chosen = [int(d) for d in str(given).split(",")]
    except ValueError:
        raise SystemExit(f"--egl-device {given}: device ordinals") from None
    if len(chosen) not in (1, world) or min(chosen) < 0:
        raise SystemExit(f"--egl-device {given}: one device, or one for each of the {world} ranks")
    return chosen * world if len(chosen) == 1 else chosen


def resident_gib(pids):
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        except OSError:
            pass
    return total / 2**20


def run(args, link):
    world, rank, root = link.world, link.rank, link.root
    devices = [int(d) for d in args.devices.split(",")] if args.devices else None
    mine = group.share(args.envs, rank, world)  # this rank's environments, by their place among the group's

    def own(items):
        return [items[i] for i in mine]

    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")]
    horizon_chunks = args.max_steps // args.execute
    scored = sorted({int(k) for k in args.scored_steps.split(",")}) if args.scored_steps else None
    slots = args.envs * args.rollouts * horizon_chunks
    if slots % args.global_batch:
        raise SystemExit(f"{slots} rollout slots are not a multiple of the global batch {args.global_batch}")
    global_batches = slots // args.global_batch
    my_slots = len(mine) * args.rollouts * horizon_chunks
    if args.sampler == "flashrt":  # the trainer computes FlashRT's train_isomorphic arithmetic
        from flashrt_train.rl.flashrt_sampler import use_aligned_settings
        use_aligned_settings()
        if devices:
            import torch
            torch.cuda.set_device(devices[rank])
    # in a group every rank keeps the whole optimizer state: the checkpoint is then rank 0's, as on one device
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, trainable=True, arena_gib=args.arena_gib,
                    cameras=args.cameras, **({"device": devices[rank]} if devices else {}),
                    trainer_kwargs={"gemm_algo": args.gemm_algo, "adamw": args.adamw, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                                    "weight_decay": 0.01, "max_grad_norm": 1.0, **({"shard_optimizer": False} if world > 1 else {})})
    trainer = policy.trainer
    if world > 1:
        trainer.set_comm(world, rank, link.broadcast(native.comm_unique_id() if root else None))
    trainer.set_gradient_accumulation(True)

    # this rank's simulators: one for each of its episodes of the rounds collected at the same time. Simulator w runs
    # the episodes of environment mine[w % len(mine)], so it is made for that environment's task
    at_once = args.workers // args.envs
    simulators = at_once * len(mine)
    pool = EnvPool(simulators, args.sim_python, args.libero_config, egl_device=args.render[rank], log=args.sim_log, first=mine[0],
                   keep_scene=args.keep_scene)
    env_task = [which[i % len(which)] for i in range(args.envs)]
    prompts, inits = [None] * simulators, {}
    for task in which:
        ids = [w for w in range(simulators) if env_task[mine[w % len(mine)]] == task]
        inits[task] = tasks.init_states(task)
        if ids:
            language = pool.make(args.suite, tasks.names[task], seed=args.seed, ids=ids)
            for j in ids:
                prompts[j] = language
    if world > 1 and root:
        print(f"{world} ranks on devices {devices}, {len(mine)} environments each" + (f" ({simulators} simulators)" if at_once > 1 else "")
              + (f", their simulators rendering on {args.render}" if args.render != devices else ""), flush=True)
    say = print if root else (lambda *a, **k: None)
    say(f"{args.suite} tasks {which}: {args.envs} environments x {args.rollouts} episodes per iteration{f' on {args.workers} simulators' if args.workers != args.envs else ''}, up to {horizon_chunks} chunks each "
          f"({slots} slots); {args.cameras} camera slots, {args.steps} denoising steps, noise level {args.noise_level}{'' if args.sde_step == 'euler-maruyama' else ' (' + args.sde_step + ' step)'}{', scored steps ' + str(scored) if scored else ''}; GEMM algorithms: {args.gemm_algo}; "
          f"{args.update_epochs} epochs x {global_batches} global batches of {args.global_batch} slots, micro-batch {args.micro_batch}, "
          f"lr {args.lr:g} / value {args.value_lr:g}, AdamW {args.adamw}", flush=True)

    phases = Phases(trainer.synchronize) if args.phases else Phases()
    draws = Draws(args.seed)
    sampler = None
    if args.sampler == "flashrt":
        from flashrt_train.rl.flashrt_sampler import FlashRTSampler
        # the widest decision the collection asks for: a group's, or every environment's in the batch check's one-group round
        widest = len(mine) if args.batch_check else -(-len(mine) // max(args.groups, 1))
        sampler = FlashRTSampler(args.checkpoint_dir, horizon=policy.horizon, steps=args.steps, cameras=args.cameras,
                                 prefix_rows=policy.trainer.prefix_len(), text_tokens=args.text_tokens, batch=widest)
        say(f"the rollout's chunks: FlashRT's {sampler._cls.__name__} in train_isomorphic, the trainer in the aligned settings", flush=True)
    collector = Collector(policy, pool, prompts, action_dim=ACTION_DIM, steps=args.steps, noise_level=args.noise_level,
                          execute=args.execute, max_steps=args.max_steps, draws=draws, reward=args.reward, phases=phases,
                          sde_step=args.sde_step, bootstrap=args.bootstrap,
                          scored_steps=scored, sampler=sampler)

    def report_phases(title, per, unit):
        seconds = phases.take()
        if not seconds:
            return {}
        total = sum(seconds.values())
        print(f"       {title}: {total:.2f} s synchronized, {1e3 * total / per:.2f} ms per {unit}: "
              + ", ".join(f"{name} {1e3 * t / per:.2f}" for name, t in sorted(seconds.items(), key=lambda kv: -kv[1])), flush=True)
        if native.profile_enabled():
            native.profile_report(per)
            native.profile_reset()
        return seconds
    clock, feature_dim = collector.clock, collector.feature_dim
    # the critic is rank 0's; its start is addressed by the run's seed
    value_head = value.value_head(trainer, feature_dim, seed=args.seed, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01) if root else None
    values_of = value.values_of(value_head, trainer) if root else None
    records = Records(trainer.policy_record_bytes(), my_slots, horizon=policy.horizon, text_tokens=args.text_tokens,
                      absent_cameras=[2] if args.cameras == 3 else [], trainer=trainer, placement=args.records, full=args.full_records,
                      layout=RecordLayout(cameras=args.cameras),
                      device_bytes=int(args.records_device_gib * 2**30) if args.records == "host" else 0)
    if not args.full_records and not records.known_layout:
        say(f"records of {records.bytes} bytes are not the layout this package knows: stored whole", flush=True)
    say(f"prefix records: {records.bytes / 2**20:.1f} MiB each, {records.stored / 2**20:.1f} MiB stored"
          f"{' (the absent camera left out)' if records.compact else ''}; room for {my_slots} on the "
          f"{'device' if records.on_device else f'host ({records.device_rows} of them on the device)' if records.device_rows else 'host'} "
          f"({my_slots * records.stored / 2**30:.1f} GiB); simulators hold {resident_gib([p.pid for p in pool.procs]):.1f} GiB", flush=True)
    trained = [p for p in trainer.params() if p.grad is not None]

    def initial_states(init_ids):
        return [inits[env_task[i]][init_ids[i] % len(inits[env_task[i]])] for i in range(args.envs)]

    def scene_seeds(init_ids):
        """A scene's own draws go with the run, the task and the initial state: the same start is the same scene."""
        return [(args.seed * 1_000_003 + env_task[i] * 10_007 + init_ids[i] % len(inits[env_task[i]])) % 2**32 for i in range(args.envs)]

    def evaluate(rounds, episodes=0):
        won = {task: 0 for task in which}
        envs_of = {task: sum(1 for e in env_task if e == task) for task in which}
        if episodes:  # the last round's environments past a task's count run along and are not counted
            rounds = max(-(-episodes // envs_of[task]) for task in which)
        for r in range(rounds):
            per_task = {task: 0 for task in which}
            init_ids = []
            for i in range(args.envs):  # every task's environments walk its initial states from the first
                init_ids.append(r * envs_of[env_task[i]] + per_task[env_task[i]])
                per_task[env_task[i]] += 1
            keys = [(EVALUATION, env_task[i] * 1_000_000 + init_ids[i]) for i in range(args.envs)]  # the same noise at every evaluation
            success, _, _ = collector.episodes(range(len(mine)), own(initial_states(init_ids)), own(keys),
                                               scene_seeds=own(scene_seeds(init_ids)), groups=args.groups)
            for j, ok in success.items():
                if not episodes or init_ids[mine[j]] < episodes:
                    won[env_task[mine[j]]] += int(ok)
        every = link.gather(won)
        if not root:
            return None
        count = {task: episodes or rounds * envs_of[task] for task in which}
        return {task: (sum(w[task] for w in every), count[task]) for task in which}

    def batch_check():
        """An episode must not depend on the batch it rides in. Two readings, kept apart: the policy on recorded
        observations, every decision's batch against the same decisions in two halves in the other order; and the
        simulator, the same initial state and the same first chunk twice."""
        everyone = list(range(args.envs))
        start = [i // len(which) for i in everyone]
        states, scenes = initial_states(start), scene_seeds(start)
        keys = [(CHECK, i) for i in everyone]
        log, plain = [], collector.act

        def recording(obs, active, keys_, decision, schedule, eps_step=None, trace=False, feat=None):
            out = plain(obs, active, keys_, decision, schedule, eps_step, trace, feat)
            log.append(({i: obs[i] for i in active}, list(active), decision, schedule, eps_step,
                        {"actions": out[0].numpy(), "x": out[1][0].numpy(), "v": out[1][1].numpy(), "feature": out[2].numpy()}))
            return out

        collector.act = recording
        buf = RolloutBuffer(args.envs * horizon_chunks, policy.horizon, ACTION_DIM, feature_dim, trainer)
        one_group = collector.episodes(everyone, states, keys, (CHECK, 0), buf, None, scene_seeds=scenes)
        collector.act = plain
        fields = {name: [0, 0] for name in ("feature", "x", "v", "actions")}
        first = {name: None for name in fields}
        for obs, active, decision, schedule, eps_step, want in log:
            half = len(active) // 2
            for part in ([active[half:][::-1], active[:half][::-1]] if half else [active]):
                actions, (tx, tv), feat = plain(obs, part, dict(zip(everyone, keys)), decision, schedule, eps_step, True)
                rows = np.asarray([active.index(i) for i in part])
                got = {"actions": actions.numpy(), "x": tx.numpy(), "v": tv.numpy(), "feature": feat.numpy()}
                for name, count in fields.items():
                    ref = want[name][:, rows] if name in ("x", "v") else want[name][rows]
                    d = int((got[name].view(np.uint32) != np.ascontiguousarray(ref).view(np.uint32)).sum())
                    count[0], count[1] = count[0] + d, count[1] + ref.size
                    if d and first[name] is None:
                        first[name] = (decision, len(active), len(part))
        print(f"batch check, policy: {len(log)} decisions of up to {args.envs} episodes, each batch against its two halves in the "
              f"other order on the same observations; elements that differ: "
              + ", ".join(f"{name} {d} of {n}" + (f" (first at decision {first[name][0]}, {first[name][1]} -> {first[name][2]})" if d else "")
                          for name, (d, n) in fields.items()), flush=True)
        # the simulator: the logged episodes' own actions again, from the same initial states
        replies = pool.reset(everyone, states, scenes)
        obs, steps = {i: r[1] for i, r in zip(everyone, replies)}, {i: 0 for i in everyone}
        sim, sim_first = [0, 0], None
        for obs_then, active, decision, _, _, out in log:
            for i in active:  # what the policy saw at this decision, against what the simulator returns now
                for key, ref in obs_then[i].items():
                    d = int((obs[i][key] != ref).sum())
                    sim[0], sim[1] = sim[0] + d, sim[1] + ref.size
                    if d and sim_first is None:
                        sim_first = (decision, i, key)
            chunks = policy.env_actions(out["actions"])[:, : args.execute]
            replies = pool.step(active, [chunks[j][: args.max_steps - steps[i]] for j, i in enumerate(active)])
            for i, (head, arrays) in zip(active, replies):
                obs[i], steps[i] = arrays, steps[i] + head["steps"]
        print(f"batch check, simulator: the logged episodes' actions again from the same initial states; observation elements that "
              f"differ from the first time: {sim[0]} of {sim[1]}"
              + (f" (first at decision {sim_first[0]}, environment {sim_first[1]}, {sim_first[2]})" if sim[0] else ""), flush=True)
        # the collection: the same round in two groups that take turns, against the one-group round above, row by row
        buf2 = RolloutBuffer(args.envs * horizon_chunks, policy.horizon, ACTION_DIM, feature_dim, trainer)
        two_groups = collector.episodes(everyone, states, keys, (CHECK, 0), buf2, None, scene_seeds=scenes, groups=2)

        def rows_of(b, name):  # a field's rows on the host: the device arrays as their bits
            field = getattr(b, name)[: b.n]
            return field if isinstance(field, np.ndarray) else field.numpy().view(np.uint32)

        turns = {name: int((rows_of(buf, name) != rows_of(buf2, name)).sum()) if buf.n == buf2.n else -1
                 for name in ("x", "v", "x_next", "feat", "k", "reward")}
        same_rows = one_group == two_groups and buf.n == buf2.n
        print(f"batch check, collection: the round in two groups taking turns against the round in one, {buf.n} rows: "
              f"outcomes, lengths and rows {'equal' if same_rows else 'DIFFER'}; elements that differ: "
              + ", ".join(f"{name} {d}" for name, d in turns.items()), flush=True)
        return {**{f"batch_check_{name}": d for name, (d, _) in fields.items()}, "sim_repeat": sim[0], "sim_repeat_elements": sim[1],
                "turns_rows_equal": bool(same_rows), **{f"turns_{name}": d for name, d in turns.items()}}

    checked = batch_check() if args.batch_check else {}
    first_iteration = 0
    if args.resume:
        first_iteration = checkpoint.load(args.resume, trainer, trained, value_head)["iteration"]
        if sampler is not None:  # the resumed weights, to FlashRT
            sampler.load_weights(trainer)
        say(f"resumed from {args.resume}: iteration {first_iteration}, {trainer.optimizer_steps} optimizer steps taken", flush=True)
    for iteration in range(first_iteration, args.iterations + 1):
        row = {"iteration": iteration, "cameras": args.cameras, **(checked if iteration == 0 else {}), "gemm_algo": args.gemm_algo, "adamw": args.adamw, "noise_level": args.noise_level, "tasks": which,
               "seed": args.seed}
        if args.eval_every and iteration % args.eval_every == 0:
            te = time.time()
            ev = evaluate(args.eval_rounds, args.eval_episodes)
            if root:
                row["eval"] = {str(k): v for k, v in ev.items()}
                row["eval_s"] = time.time() - te
                print(f"[{iteration:3d}] eval (deterministic): " + "  ".join(f"task {k}: {w}/{c}" for k, (w, c) in ev.items())
                      + f"   ({row['eval_s']:.0f} s)", flush=True)
        if iteration == args.iterations:
            if args.json and root:
                with open(args.json, "a") as f:
                    f.write(json.dumps(row) + "\n")
            break

        # ---- rollouts ----
        t0 = time.time()
        clock["policy"] = clock["sim"] = clock["reset"] = 0.0
        phases.take()
        collector.calls = 0
        if args.phases and native.profile_enabled():
            native.profile_reset()
        # this rank's transitions; on rank 0 the ledger, the group's rows as the critic reads them, in one device's order
        buffer = RolloutBuffer(my_slots, policy.horizon, ACTION_DIM, feature_dim, trainer)
        ledger = RolloutBuffer(slots, 0, 0, feature_dim, trainer) if root else None
        wins = episodes = 0
        # the ledger's row of each of this rank's rows, by the rank's row; on rank 0 the same for every rank
        places, placed = np.full(my_slots, -1, dtype=np.int64), [np.full(my_slots, -1, dtype=np.int64) for _ in range(world)]
        for r0 in range(0, args.rollouts, at_once):
            together = range(r0, min(r0 + at_once, args.rollouts))  # the rounds collected at the same time
            states, keys, scenes, round_keys = [], [], [], []
            for r in together:
                # where each episode starts is addressed like its noise: by the round and the environment
                init_ids = [draws.index((STARTS, iteration * args.rollouts + r), i, len(inits[env_task[i]])) for i in range(args.envs)]
                first = (iteration * args.rollouts + r) * args.envs
                states += own(initial_states(init_ids))
                keys += own([(TRAINING, first + i) for i in range(args.envs)])
                scenes += own(scene_seeds(init_ids))
                round_keys += [(TRAINING, iteration * args.rollouts + r)] * len(mine)
            round_start = buffer.n
            success, rows_of, steps = collector.episodes(range(len(together) * len(mine)), states, keys,
                                                         round_keys if len(together) > 1 else round_keys[0], buffer, records,
                                                         scene_seeds=scenes, groups=args.groups)
            for q in range(len(together)):  # round by round, as when they are collected one after the other
                of = {j: q * len(mine) + j for j in range(len(mine))}  # this rank's environment -> the simulator that ran its episode

                def pick(per_simulator, of=of):
                    return {j: per_simulator[w] for j, w in of.items()}

                report = group.round_report(buffer, round_start if len(together) == 1 else None, pick(rows_of), pick(steps), pick(success), mine)
                reports = link.gather(report)
                if root:
                    wins, episodes = wins + sum(sum(rep["success"].values()) for rep in reports), episodes + args.envs
                    maps = group.merge_round(ledger, reports, values_of, gamma=args.gamma, lam=args.lam, max_steps=args.max_steps)
                    for k in range(world):
                        placed[k][reports[k]["rows"]] = maps[k]
                places[report["rows"]] = link.scatter(maps if root else None)
        t_roll = time.time() - t0
        places = places[:buffer.n]
        if (places < 0).any():
            raise RuntimeError("a collected row has no place in the ledger")
        shares = None
        if root:  # the advantages are normalized over the group's rows; every rank gets its own rows' back
            n = ledger.n
            adv, ret = ledger.advantage, ledger.returns
            adv_n = returns.normalize(adv[:n])
            shares = []
            for k in range(world):
                at = placed[k][placed[k] >= 0]  # a rank's rows are its buffer's first ones
                shares.append({"n": n, "advantage": adv_n[at], "weight": ledger.weight[at]})
        mine_of = link.scatter(shares)
        n = mine_of["n"]
        local_of = group.local_rows(n, places)
        adv_n, weight = mine_of["advantage"], mine_of["weight"]
        row_phases = {"phases_rollout": report_phases(f"rollout phases, {collector.calls} batched decisions", collector.calls, "decision")}
        transitions = ppo.Transitions(trainer, buffer, records, collector.ode, collector.sde, horizon=args.execute, dims=ENV_ACTION_DIM,
                                      phases=phases)

        # ---- what the update's forward makes of this rollout, before any step ----
        t1 = time.time()
        order = draws.permutation((REPLAY, 0), iteration, n)  # the same on every rank
        mine_order = local_of[order]
        mine_order = mine_order[mine_order >= 0]
        check = readings.replay_check(transitions, mine_order, micro_batch=args.micro_batch, limit=args.replay_check, clip=args.clip)
        checks = link.gather(check)
        if root:
            if world > 1 and all(checks):  # the ranks' readings as one: counts added, extremes kept
                check = dict(check, replay_differing=sum(c["replay_differing"] for c in checks),
                             replay_elements=sum(c["replay_elements"] for c in checks),
                             joint_logprob_gap_max=max(c["joint_logprob_gap_max"] for c in checks),
                             ratio_min=min(c["ratio_min"] for c in checks), ratio_max=max(c["ratio_max"] for c in checks))
            row.update({"transitions": n, "train_success": wins / episodes, "rollout_s": t_roll, "policy_s": clock["policy"],
                        "sim_s": clock["sim"], "reset_s": clock["reset"], "simulators": args.workers, "sde_step": args.sde_step, "scored_steps": collector.stochastic, "bootstrapped_episodes": len(ledger.after), "ranks": world})
            row.update(check)
        t_check = time.time() - t1
        phases.take()
        if args.phases and native.profile_enabled():
            native.profile_reset()

        # ---- updates: an optimizer step per global batch, the same batches every epoch ----
        t2 = time.time()
        lr_scale = ppo.cosine_scale(iteration, args.lr_iterations, args.min_lr_rate)
        order = draws.permutation((UPDATE, 0), iteration, n)
        parts = [p for p in np.array_split(order, global_batches) if len(p)]
        if args.mismatch_gradient:  # what the rollout's reference does to the first step's direction, before anything moves
            g = readings.first_step_gradients(transitions, parts[0], adv_n, weight, trained, clip=args.clip,
                                              global_batch=args.global_batch, micro_batch=args.micro_batch)
            row.update(g)
            print(f"[{iteration:3d}] first global batch, gradient from the rollout's log-probabilities against the rescored reference: "
                  f"cosine {g['gradient_cosine']:.6f}, norms {g['gradient_norm_rollout']:.4f} / {g['gradient_norm_rescored']:.4f}, "
                  f"{g['gradient_elements_differing']} elements differ", flush=True)
        before = readings.stored_values(trainer, trained) if iteration == 0 and root else None
        stats = ppo.update(trainer, value_head, transitions, adv_n, ret if root else None, weight, parts,
                           lr=args.lr * lr_scale, value_lr=args.value_lr * lr_scale, epochs=args.update_epochs, global_batch=args.global_batch,
                           micro_batch=args.micro_batch,
                           clip=args.clip, value_clip=args.value_clip, huber_delta=args.huber_delta, ledger=ledger,
                           local_of=local_of, world=world)  # always: rounds collected together do not stand in the ledger's order
        t_sync = sampler.load_weights(trainer) if sampler is not None else 0.0  # the updated weights, to FlashRT (reported apart)
        sums = link.gather({name: stats[name] for name in ("loss", "clipped", "kl")})
        if not root:
            continue
        for name in ("loss", "clipped", "kl"):  # sums over decisions: the ranks' parts added, step by step
            stats[name] = [sum(parts_of_step) for parts_of_step in zip(*(part[name] for part in sums))]
        t_update = time.time() - t2 - t_sync
        if args.phases:
            row_phases["phases_update"] = report_phases(f"update phases, {len(stats['loss'])} optimizer steps", len(stats["loss"]), "step")
            row.update(row_phases)
        residual = ret[:n].astype(np.float64) - values_of(ledger.feat[:n]).astype(np.float64)
        explained = 1.0 - float(residual.var(ddof=1) / max(float(ret[:n].astype(np.float64).var(ddof=1)), 1e-12))
        row.update({"update_s": t_update, "check_s": t_check, "sampler": args.sampler, "weight_sync_s": t_sync,
                    "arena_peak_gib": trainer.arena()[1] / 2**30, "optimizer_steps": len(stats["loss"]), "lr": args.lr * lr_scale,
                    "loss": float(np.mean(stats["loss"])), "clip_fraction": float(np.mean(stats["clipped"])),
                    "approx_kl": float(np.mean(stats["kl"])), "approx_kl_last": stats["kl"][-1], "value_loss": float(np.mean(stats["vloss"])),
                    "grad_norm": float(np.mean(stats["grad_norm"])), "clip_coefficient": float(np.mean(stats["clip_coefficient"])),
                    "value_grad_norm": float(np.mean(stats["value_grad_norm"])),
                    "first_steps": {"grad_norm": stats["grad_norm"][:4], "loss": stats["loss"][:4], "kl": stats["kl"][:4]},
                    "explained_variance": explained, "advantage_std": float(adv[:n].astype(np.float64).std(ddof=1))})
        if before is not None:  # what the first iteration's steps moved, among the stored values
            row["moved"] = readings.moved(trained, before, readings.stored_values(trainer, trained))
            print(f"[{iteration:3d}] stored parameter values changed by this iteration's {len(stats['loss'])} steps: "
                  + ", ".join(f"{m} of {c} {dt} = {100.0 * m / c:.2f}%" for dt, (m, c) in sorted(row["moved"].items())), flush=True)
            del before
        replay = (f"replay: {check['replay_differing']} of {check['replay_elements']} velocity elements differ, log-prob gap "
                  f"{check['logprob_gap']:.2e} per element, {check['joint_logprob_gap_max']:.2e} at most per sample, ratio in "
                  f"[{check['ratio_min']:.4f}, {check['ratio_max']:.4f}]; ") if check else ""
        print(f"[{iteration:3d}] train success {wins}/{episodes} = {wins / episodes:.2f}; {n} transitions; {replay}"
              f"update: {len(stats['loss'])} steps, kl {row['approx_kl']:+.2e} (last {row['approx_kl_last']:+.2e}), clip fraction "
              f"{row['clip_fraction']:.3f}, grad norm {row['grad_norm']:.3f} (critic {row['value_grad_norm']:.3f}), value loss {row['value_loss']:.4f}, explained variance "
              f"{explained:+.2f}; rollout {t_roll:.0f} s (policy {clock['policy']:.0f}, simulators {clock['sim']:.0f}, resets {clock['reset']:.0f} of them), "
              f"update {t_update:.0f} s",
              flush=True)
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps(row) + "\n")
        if args.checkpoint and ((iteration + 1) % args.checkpoint_every == 0 or iteration + 1 == args.iterations):
            checkpoint.save(args.checkpoint, trainer, trained, value_head, iteration + 1)
    if args.save and root:  # every parameter by name (what a rollout loads over the checkpoint), and the critic beside it
        weights.save(trainer, args.save, extra={"args": vars(args)})
        np.savez(args.save + ".critic.npz", *value_head.read())
    pool.close()


def main():
    args = parse()
    if args.keep_scene:  # before anything is loaded: no run on a task whose kept scene is another episode
        suite = Tasks(args.libero, args.suite)
        reset_check.require(args.suite, {int(t): (suite.names[int(t)], suite.init_states(int(t))) for t in args.tasks.split(",")},
                            args.sim_python, args.libero_config, egl_device=args.render[0], seed=args.seed, log=args.sim_log)
    world = len(args.devices.split(",")) if args.devices else 1
    if world == 1:
        run(args, group.Link())
        return
    alone = [name for name, on in (("--batch-check", args.batch_check), ("--mismatch-gradient", args.mismatch_gradient), ("--phases", args.phases)) if on]
    if alone:
        raise SystemExit(f"{', '.join(alone)}: on one device only")
    group.spawn(run, world, (args,))


if __name__ == "__main__":
    main()
