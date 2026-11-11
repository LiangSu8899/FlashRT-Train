"""On-policy fine-tuning of pi0.5 on LIBERO with the rollout and the update on one arithmetic.

PPO over the flow policy's denoising chain, the algorithm of RLinf's piRL recipe for LIBERO, statement by statement:
at every environment step one denoising step, picked at random for the batch, is the flow-SDE transition and the others
are deterministic; the policy's log-probability is that transition's over the executed part of the action chunk; the
action expert trains, the vision tower and the language model do not; a value head reads the language model's features.
Rewards are per chunk (the success bonus once), GAE runs over chunks without a bootstrap past the episode's end,
advantages are normalized over the iteration, every episode weighs the same in the loss whatever its length (a
transition's loss is divided by its episode's share of the step limit), the value loss is clipped and Huber, and an
optimizer step is taken per global batch, accumulated over micro-batches, for a few epochs over the same batches. The
defaults are RLinf's small recipe (32 environments, 2 episodes each, global batch 256, learning rate 1e-6).

What this loop adds is where the two forwards run. The rollout is FlashRT-Train's policy schedule and so is the update:
every transition's prefix is kept as a record, and the update evaluates the action expert against it, forward and
backward, without running the vision tower and the language model again. With `--gemm-algo invariant` the update's
forward returns the rollout's velocity bit for bit, so every probability ratio is exactly 1 before a parameter moves and
the rollout's log-probability is the reference as it stands. With `--gemm-algo heuristic` the same engine picks its GEMM
algorithms per call shape, as a framework does, and the two forwards differ whenever the rollout's width is not the
update's: the control arm.

Each iteration prints what the update's forward makes of the fresh rollout before any step (elements of the velocity
that differ, the per-element and per-sample log-probability gaps, the spread of the probability ratio), then the
update's statistics, the success rates and where the time went. With `--mismatch-gradient` it also prints, for the first
global batch, the gradient taken with the rollout's log-probabilities next to the one taken with the update forward's
own (what a rescoring pass would use): their cosine, norms and the elements that differ, none on the invariant arm.

The host's share of the reference has to be independent of the batch as well: a transition's log-probability is added
up in a fixed order here (`joint_log_prob`), because the framework's own sum over a short micro-batch is not always the
bits of the same rows summed inside the whole rollout.

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/policy_libero/ppo_libero.py \
        --checkpoint-dir <dir> --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> \
        --suite libero_10 --tasks 0,7 --iterations 100 --json run.jsonl
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero_policy import ACTION_DIM, ENV_ACTION_DIM, EnvPool, Policy, Tasks, flow_schedule  # noqa: E402

LAYERS, HEAD_DIM, CAMERA_TOKENS = 18, 256, 256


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
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--steps", type=int, default=5, help="denoising steps")
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk")
    ap.add_argument("--max-steps", type=int, default=480, help="episode length in environment steps")
    ap.add_argument("--noise-level", type=float, default=0.5, help="the flow-SDE transition's noise level")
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
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-every", type=int, default=5, help="iterations between deterministic evaluations (0: never)")
    ap.add_argument("--eval-rounds", type=int, default=1, help="evaluation episodes per environment (the first initial states)")
    ap.add_argument("--buffer-device", default="cpu", help="where the prefix records wait for the update: cpu or cuda:N")
    ap.add_argument("--full-records", action="store_true", help="keep the absent camera's columns in the stored records")
    ap.add_argument("--replay-check", type=int, default=1024, help="transitions the update's forward re-reads before the first step")
    ap.add_argument("--mismatch-gradient", action="store_true",
                    help="per iteration, the first global batch's gradient from the rollout's log-probabilities against the one "
                         "from the update forward's own (the reference a rescoring pass would give): their cosine and norms")
    ap.add_argument("--save", default=None, help="file for the trained parameters and the value head after the last iteration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=16.0)
    ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


class ValueHead(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 512), torch.nn.ReLU(),
                                       torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def log_prob_elements(v, x, x_next, a, b, s, execute):
    """The chosen transition's log-probability, element by element over the executed actions: [batch, execute, 7].
    mean = a x + b v, formed as the engine forms it."""
    mean = a[:, None, None] * x + b[:, None, None] * v
    z = (x_next - mean) / s[:, None, None]
    lp = -torch.log(s)[:, None, None] - 0.5 * math.log(2.0 * math.pi) - 0.5 * z * z
    return lp[:, :execute, :ENV_ACTION_DIM]


def joint_log_prob(elements):
    """A transition's log-probability: its elements added one after the other. torch's own `sum` over a [batch, ...]
    tensor adds a row's elements in an order that depends on the batch (on CUDA, below 16 rows a row's sum is not always
    the bits the same row has inside a larger tensor), so the rollout's sum over the whole store and the update's over a
    short last micro-batch would differ in the last place, and the ratio of an untouched policy would not be exactly 1."""
    flat = elements.reshape(elements.shape[0], -1)
    total = flat[:, 0]
    for j in range(1, flat.shape[1]):
        total = total + flat[:, j]
    return total


def huber(error, delta):
    return torch.where(error.abs() < delta, 0.5 * error * error, delta * (error.abs() - 0.5 * delta))


class Records:
    """The iteration's prefix records on the buffer device. An absent camera's keys and values are never read (its tokens
    are padding), so its columns are left out of the store and come back as zeros."""

    def __init__(self, trainer, capacity, horizon, text_tokens, absent_cameras, device, buffer_device, full):
        self.bytes = trainer.policy_record_bytes()
        self.dev, self.buf = device, buffer_device
        keys = 3 * CAMERA_TOKENS + text_tokens + horizon
        self.keys, self.kv = keys, 2 * LAYERS * keys * HEAD_DIM * 2  # every layer's keys and values, bf16
        keep = torch.ones(keys, dtype=torch.bool)
        for c in absent_cameras:
            keep[c * CAMERA_TOKENS:(c + 1) * CAMERA_TOKENS] = False
        pitch = (keys + 7) // 8 * 8
        pitch += 8 if pitch & (pitch - 1) == 0 else 0
        layout = (self.kv + horizon * pitch + 2 * keys * HEAD_DIM * 2 + 63) // 64 * 64  # keys and values, the suffix mask, the rotations
        self.compact = bool(absent_cameras) and not full and layout == self.bytes
        if absent_cameras and not full and not self.compact:
            print(f"records of {self.bytes} bytes are not the layout this script knows ({layout}): stored whole", flush=True)
        self.keep = torch.nonzero(keep).squeeze(1).to(buffer_device)
        kept = int(keep.sum()) if self.compact else keys
        self.stored = 2 * LAYERS * kept * HEAD_DIM * 2 + (self.bytes - self.kv)
        self.data = torch.empty(capacity, self.stored, dtype=torch.uint8, device=buffer_device)

    def put(self, rows, rec):
        rec = rec.to(self.buf)
        if self.compact:
            n = rec.shape[0]
            kv = rec[:, : self.kv].view(n, 2 * LAYERS, self.keys, HEAD_DIM * 2).index_select(2, self.keep).reshape(n, -1)
            rec = torch.cat([kv, rec[:, self.kv:]], dim=1)
        self.data[rows] = rec

    def get(self, idx):
        rec = self.data[idx.to(self.buf)]
        if self.compact:
            n = rec.shape[0]
            kept = self.keep.numel()
            full = torch.zeros(n, self.bytes, dtype=torch.uint8, device=self.buf)
            full[:, : self.kv].view(n, 2 * LAYERS, self.keys, HEAD_DIM * 2).index_copy_(
                2, self.keep, rec[:, : 2 * LAYERS * kept * HEAD_DIM * 2].view(n, 2 * LAYERS, kept, HEAD_DIM * 2))
            full[:, self.kv:] = rec[:, 2 * LAYERS * kept * HEAD_DIM * 2:]
            rec = full
        return rec.to(self.dev).contiguous()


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


def main():
    args = parse()
    rng = np.random.default_rng(args.seed)
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")]
    horizon_chunks = args.max_steps // args.execute
    slots = args.envs * args.rollouts * horizon_chunks
    if slots % args.global_batch:
        raise SystemExit(f"{slots} rollout slots are not a multiple of the global batch {args.global_batch}")
    global_batches = slots // args.global_batch
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, trainable=True, arena_gib=args.arena_gib,
                    trainer_kwargs={"gemm_algo": args.gemm_algo, "adamw": args.adamw, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                                    "weight_decay": 0.01, "max_grad_norm": 1.0})
    trainer, dev = policy.trainer, policy.device
    trainer.set_gradient_accumulation(True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    t_ode, a_ode, b_ode, _ = flow_schedule(args.steps)
    _, a_sde, b_sde, s_sde = flow_schedule(args.steps, args.noise_level)
    ode = (t_ode, a_ode, b_ode, None)

    pool = EnvPool(args.envs, args.sim_python, args.libero_config, egl_device=args.egl_device, log=args.sim_log)
    env_task = [which[i % len(which)] for i in range(args.envs)]
    prompts, inits = [None] * args.envs, {}
    for task in which:
        ids = [i for i in range(args.envs) if env_task[i] == task]
        language = pool.make(args.suite, tasks.names[task], seed=args.seed, ids=ids)
        inits[task] = tasks.init_states(task)
        for i in ids:
            prompts[i] = language
    print(f"{args.suite} tasks {which}: {args.envs} environments x {args.rollouts} episodes per iteration, up to {horizon_chunks} chunks each "
          f"({slots} slots); {args.steps} denoising steps, noise level {args.noise_level}; GEMM algorithms: {args.gemm_algo}; "
          f"{args.update_epochs} epochs x {global_batches} global batches of {args.global_batch} slots, micro-batch {args.micro_batch}, "
          f"lr {args.lr:g} / value {args.value_lr:g}, AdamW {args.adamw}", flush=True)

    feature_dim = trainer.policy_feature_dim()
    value_head = ValueHead(feature_dim).to(dev)
    value_opt = torch.optim.AdamW(value_head.parameters(), lr=args.value_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    buf_dev = torch.device(args.buffer_device)
    records = Records(trainer, slots, policy.horizon, args.text_tokens, [2], dev, buf_dev, args.full_records)
    print(f"prefix records: {records.bytes / 2**20:.1f} MiB each, {records.stored / 2**20:.1f} MiB stored"
          f"{' (the absent camera left out)' if records.compact else ''}; room for {slots} on {buf_dev} "
          f"({slots * records.stored / 2**30:.1f} GiB); simulators hold {resident_gib([p.pid for p in pool.procs]):.1f} GiB", flush=True)
    trained = [p for p in trainer.params() if p.grad is not None]
    torch_dtype = {"bf16": torch.bfloat16, "f32": torch.float32}
    clock = {"policy": 0.0, "sim": 0.0}

    def act(obs, active, schedule, eps_step=None, trace=False):
        """Prefix and one rollout for the active environments; returns (raw actions, trace tensors or None, the prefix feature)."""
        t0 = time.time()
        policy.prefix([obs[i] for i in active], [prompts[i] for i in active])
        feat = torch.empty(len(active), feature_dim, device=dev)
        trainer.policy_prefix_features(feat)
        t, a, b, s = schedule
        n = len(active)
        noise = torch.randn(n, policy.horizon, ACTION_DIM, device=dev, generator=gen)
        eps = None
        if s is not None:  # noise only where the schedule has a nonzero sigma
            eps = torch.zeros(len(t), n, policy.horizon, ACTION_DIM, device=dev)
            eps[eps_step] = torch.randn(n, policy.horizon, ACTION_DIM, device=dev, generator=gen)
        actions = torch.empty_like(noise)
        tx = torch.empty(len(t), n, policy.horizon, ACTION_DIM, device=dev) if trace else None
        tv = torch.empty_like(tx) if trace else None
        trainer.policy_sample_schedule(noise, actions, times=t, a=a, b=b, sigma=s, step_noise=eps, trace_x=tx, trace_v=tv)
        trainer.synchronize()
        clock["policy"] += time.time() - t0
        return actions, (tx, tv), feat

    def run_episodes(init_ids, store=None):
        """One episode per environment from the given initial states. With a store, the stochastic policy and its transitions."""
        ids = list(range(args.envs))
        t0 = time.time()
        replies = pool.reset(ids, [inits[env_task[i]][init_ids[i] % len(inits[env_task[i]])] for i in ids])
        clock["sim"] += time.time() - t0
        obs = {i: r[1] for i, r in zip(ids, replies)}
        steps, success, active = {i: 0 for i in ids}, {i: False for i in ids}, list(ids)
        traj = {i: [] for i in ids}  # per environment: its transitions' buffer rows, in order
        while active:
            if store is not None:
                k = int(rng.integers(0, args.steps))
                sigma = np.zeros(args.steps, dtype=np.float32)
                sigma[k] = s_sde[k]
                a, b = a_ode.copy(), b_ode.copy()
                a[k], b[k] = a_sde[k], b_sde[k]
                raw, (tx, tv), feat = act(obs, active, (t_ode, a, b, sigma), eps_step=k, trace=True)
                t0 = time.time()
                with torch.no_grad():
                    value = value_head(feat)
                n, row0 = len(active), store["n"]
                rows = slice(row0, row0 + n)
                rec = torch.empty(n, records.bytes, dtype=torch.uint8, device=dev)
                trainer.policy_export(rec)
                records.put(rows, rec)
                x_next = tx[k + 1] if k + 1 < args.steps else raw
                store["x"][rows], store["v"][rows], store["x_next"][rows] = tx[k], tv[k], x_next
                store["k"][rows] = k
                store["feat"][rows], store["value"][rows] = feat, value
                store["n"] = row0 + n
                clock["policy"] += time.time() - t0
            else:
                raw, _, _ = act(obs, active, ode)
            chunks = policy.env_actions(raw)[:, : args.execute]
            t0 = time.time()
            replies = pool.step(active, [chunks[j][: args.max_steps - steps[i]] for j, i in enumerate(active)])
            clock["sim"] += time.time() - t0
            still = []
            for j, (i, (head, arrays)) in enumerate(zip(active, replies)):
                obs[i], steps[i], success[i] = arrays, steps[i] + head["steps"], head["success"]
                if store is not None:
                    traj[i].append(row0 + j)
                    store["reward"][row0 + j] = args.reward if head["success"] else 0.0
                if not success[i] and steps[i] < args.max_steps:
                    still.append(i)
            active = still
        return success, traj, steps

    def evaluate(rounds):
        won = {task: 0 for task in which}
        for r in range(rounds):
            per_task = {task: 0 for task in which}
            init_ids = []
            for i in range(args.envs):  # every task's environments walk its initial states from the first
                init_ids.append(r * sum(1 for e in env_task if e == env_task[i]) + per_task[env_task[i]])
                per_task[env_task[i]] += 1
            success, _, _ = run_episodes(init_ids)
            for i, ok in success.items():
                won[env_task[i]] += int(ok)
        count = {task: rounds * sum(1 for e in env_task if e == task) for task in which}
        return {task: (won[task], count[task]) for task in which}

    def stored_values():
        out = []
        for p in trained:
            t = torch.empty(p.shape, dtype=torch_dtype[p.dtype], device=dev)
            trainer.read_param(p.index, t)
            out.append(t)
        return out

    a_sde_t, b_sde_t, s_sde_t = (torch.from_numpy(x).to(dev) for x in (a_sde, b_sde, s_sde))
    for iteration in range(args.iterations + 1):
        row = {"iteration": iteration, "gemm_algo": args.gemm_algo, "adamw": args.adamw, "noise_level": args.noise_level, "tasks": which,
               "seed": args.seed}
        if args.eval_every and iteration % args.eval_every == 0:
            te = time.time()
            ev = evaluate(args.eval_rounds)
            row["eval"] = {str(k): v for k, v in ev.items()}
            row["eval_s"] = time.time() - te
            print(f"[{iteration:3d}] eval (deterministic): " + "  ".join(f"task {k}: {w}/{c}" for k, (w, c) in ev.items())
                  + f"   ({row['eval_s']:.0f} s)", flush=True)
        if iteration == args.iterations:
            if args.json:
                with open(args.json, "a") as f:
                    f.write(json.dumps(row) + "\n")
            break

        # ---- rollouts ----
        t0 = time.time()
        clock["policy"] = clock["sim"] = 0.0
        shape = (slots, policy.horizon, ACTION_DIM)
        store = {"n": 0, "x": torch.empty(shape, device=dev), "v": torch.empty(shape, device=dev), "x_next": torch.empty(shape, device=dev),
                 "k": torch.zeros(slots, dtype=torch.long, device=dev), "feat": torch.empty(slots, feature_dim, device=dev),
                 "value": torch.zeros(slots, device=dev), "reward": torch.zeros(slots, device=dev)}
        adv, ret, weight = torch.zeros(slots), torch.zeros(slots), torch.zeros(slots)
        wins = episodes = 0
        for _ in range(args.rollouts):
            init_ids = [int(rng.integers(0, len(inits[env_task[i]]))) for i in range(args.envs)]
            success, traj, steps = run_episodes(init_ids, store)
            wins, episodes = wins + sum(success.values()), episodes + args.envs
            values, rewards = store["value"].cpu(), store["reward"].cpu()
            for i, rows_i in traj.items():  # GAE over the episode's chunks; nothing is bootstrapped past its end
                next_value, gae = 0.0, 0.0
                for r_ in reversed(rows_i):
                    delta = float(rewards[r_]) + args.gamma * next_value - float(values[r_])
                    gae = delta + args.gamma * args.lam * gae
                    adv[r_], ret[r_] = gae, gae + float(values[r_])
                    next_value = float(values[r_])
                    weight[r_] = args.max_steps / steps[i]  # the episode's share of the step limit, inverted
        n = store["n"]
        t_roll = time.time() - t0
        adv, ret, weight = adv.to(dev), ret.to(dev), weight.to(dev)
        k_all = store["k"][:n]
        a_k, b_k, s_k = a_sde_t[k_all], b_sde_t[k_all], s_sde_t[k_all]
        times = t_ode[k_all.cpu().numpy()]
        logp_old_el = log_prob_elements(store["v"][:n], store["x"][:n], store["x_next"][:n], a_k, b_k, s_k, args.execute)
        logp_old = joint_log_prob(logp_old_el)
        adv_n = (adv[:n] - adv[:n].mean()) / (adv[:n].std() + 1e-5)

        def forward(idx):
            """The update's forward for transitions idx: the kept prefix in, the velocity out (left open for a backward)."""
            keep = records.get(idx)
            trainer.policy_import(keep)
            x = store["x"][idx].contiguous()
            v = torch.empty_like(x)
            trainer.policy_forward_kept(x, times[idx.cpu().numpy()], v)
            return v, x, keep

        # ---- what the update's forward makes of this rollout, before any step ----
        t1 = time.time()
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed * 1000 + iteration)).to(dev)
        differing = total = 0
        gaps, log_ratios = [], []
        for lo in range(0, min(n, args.replay_check), args.micro_batch):
            idx = order[lo:lo + args.micro_batch]
            v, x, _keep = forward(idx)
            trainer.synchronize()
            differing += int((v != store["v"][idx]).sum())
            total += v.numel()
            new = log_prob_elements(v, x, store["x_next"][idx], a_k[idx], b_k[idx], s_k[idx], args.execute)
            gaps.append(new - logp_old_el[idx])
            log_ratios.append(joint_log_prob(new) - logp_old[idx])  # the log-ratio the update forms, by its own sum
        row.update({"transitions": n, "train_success": wins / episodes, "rollout_s": t_roll, "policy_s": clock["policy"], "sim_s": clock["sim"]})
        if gaps:
            gap = torch.cat(gaps).double()
            joint = torch.cat(log_ratios).double()
            row.update({"replay_differing": differing, "replay_elements": total, "logprob_gap": float(gap.abs().mean()),
                        "joint_logprob_gap_max": float(joint.abs().max()), "log_ratio_rms": float(joint.pow(2).mean().sqrt()),
                        "ratio_min": float(joint.min().exp()), "ratio_max": float(joint.max().exp()),
                        "clipped_before_update": float(((joint.exp() - 1.0).abs() > args.clip).double().mean())})
        t_check = time.time() - t1

        # ---- updates: an optimizer step per global batch, the same batches every epoch ----
        t2 = time.time()
        progress = min(iteration / max(args.lr_iterations, 1), 1.0)
        lr_scale = args.min_lr_rate + (1.0 - args.min_lr_rate) * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in value_opt.param_groups:
            group["lr"] = args.value_lr * lr_scale
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed * 1000 + iteration * 10 + 1)).to(dev)
        parts = [p for p in torch.tensor_split(order, global_batches) if p.numel()]
        if args.mismatch_gradient:  # what the rollout's reference does to the first step's direction, before anything moves
            def first_gradient(rescored):
                trainer.zero_gradients()
                for lo in range(0, parts[0].numel(), args.micro_batch):
                    idx = parts[0][lo:lo + args.micro_batch]
                    v, x, _keep = forward(idx)
                    leaf = v.clone().requires_grad_(True)
                    logp = joint_log_prob(log_prob_elements(leaf, x, store["x_next"][idx], a_k[idx], b_k[idx], s_k[idx], args.execute))
                    ratio = torch.exp(logp - (logp.detach() if rescored else logp_old[idx]))
                    loss = torch.max(-adv_n[idx] * ratio, -adv_n[idx] * torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip))
                    ((loss * weight[idx]).sum() / args.global_batch).backward()
                    trainer.policy_backward(leaf.grad.contiguous())
                out = []
                for p in trained:
                    g = torch.empty(p.shape, dtype=torch_dtype[p.dtype], device=dev)
                    trainer.read_grad(p.index, g)
                    out.append(g)
                return out

            g_rollout, g_rescored = first_gradient(False), first_gradient(True)
            dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(g_rollout, g_rescored))
            n_rollout = math.sqrt(sum(float((a.double() ** 2).sum()) for a in g_rollout))
            n_rescored = math.sqrt(sum(float((b.double() ** 2).sum()) for b in g_rescored))
            grad_differing = sum(int((a != b).sum()) for a, b in zip(g_rollout, g_rescored))
            row.update({"gradient_cosine": dot / (n_rollout * n_rescored), "gradient_norm_rollout": n_rollout,
                        "gradient_norm_rescored": n_rescored, "gradient_elements_differing": grad_differing})
            print(f"[{iteration:3d}] first global batch, gradient from the rollout's log-probabilities against the rescored reference: "
                  f"cosine {row['gradient_cosine']:.6f}, norms {n_rollout:.4f} / {n_rescored:.4f}, {grad_differing} elements differ", flush=True)
            del g_rollout, g_rescored
        before = stored_values() if iteration == 0 else None
        stats = {"loss": [], "clipped": [], "kl": [], "vloss": [], "grad_norm": [], "clip_coefficient": []}
        for epoch in range(args.update_epochs):
            for part in parts:
                trainer.zero_gradients()
                value_opt.zero_grad(set_to_none=True)
                sums = {"loss": 0.0, "clipped": 0.0, "kl": 0.0, "vloss": 0.0}
                for lo in range(0, part.numel(), args.micro_batch):
                    idx = part[lo:lo + args.micro_batch]
                    v, x, _keep = forward(idx)
                    leaf = v.clone().requires_grad_(True)
                    logp = joint_log_prob(log_prob_elements(leaf, x, store["x_next"][idx], a_k[idx], b_k[idx], s_k[idx], args.execute))
                    ratio = torch.exp(logp - logp_old[idx])
                    unclipped = -adv_n[idx] * ratio
                    clipped = -adv_n[idx] * torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip)
                    loss = (torch.max(unclipped, clipped) * weight[idx]).sum() / args.global_batch
                    loss.backward()
                    trainer.policy_backward(leaf.grad.contiguous())
                    value = value_head(store["feat"][idx])
                    old = store["value"][idx]
                    value_clipped = old + (value - old).clamp(-args.value_clip, args.value_clip)
                    vloss = torch.max(huber(ret[idx] - value, args.huber_delta), huber(ret[idx] - value_clipped, args.huber_delta))
                    vloss = (vloss * weight[idx]).sum() / args.global_batch
                    vloss.backward()
                    with torch.no_grad():
                        sums["loss"] += float(loss)
                        sums["vloss"] += float(vloss)
                        sums["clipped"] += float((unclipped < clipped).float().sum())
                        sums["kl"] += float((logp_old[idx] - logp).sum())
                result = trainer.optimizer_step(args.lr * lr_scale)
                torch.nn.utils.clip_grad_norm_(value_head.parameters(), 1.0)
                value_opt.step()
                stats["loss"].append(sums["loss"])
                stats["vloss"].append(sums["vloss"])
                stats["clipped"].append(sums["clipped"] / part.numel())
                stats["kl"].append(sums["kl"] / part.numel())
                stats["grad_norm"].append(result.grad_total_norm)
                stats["clip_coefficient"].append(result.clip_coefficient)
        t_update = time.time() - t2
        with torch.no_grad():
            residual = ret[:n] - value_head(store["feat"][:n])
            explained = 1.0 - float(residual.var() / ret[:n].var().clamp_min(1e-12))
        row.update({"update_s": t_update, "check_s": t_check, "optimizer_steps": len(stats["loss"]), "lr": args.lr * lr_scale,
                    "loss": float(np.mean(stats["loss"])), "clip_fraction": float(np.mean(stats["clipped"])),
                    "approx_kl": float(np.mean(stats["kl"])), "approx_kl_last": stats["kl"][-1], "value_loss": float(np.mean(stats["vloss"])),
                    "grad_norm": float(np.mean(stats["grad_norm"])), "clip_coefficient": float(np.mean(stats["clip_coefficient"])),
                    "explained_variance": explained, "advantage_std": float(adv[:n].std())})
        if before is not None:  # what the first iteration's steps moved, among the stored values
            moved = {}
            for p, x0, x1 in zip(trained, before, stored_values()):
                m = moved.setdefault(p.dtype, [0, 0])
                m[0] += int((x0 != x1).sum())
                m[1] += x0.numel()
            row["moved"] = moved
            print(f"[{iteration:3d}] stored parameter values changed by this iteration's {len(stats['loss'])} steps: "
                  + ", ".join(f"{m} of {c} {dt} = {100.0 * m / c:.2f}%" for dt, (m, c) in sorted(moved.items())), flush=True)
            del before
        replay = (f"replay: {differing} of {total} velocity elements differ, log-prob gap {row['logprob_gap']:.2e} per element, "
                  f"{row['joint_logprob_gap_max']:.2e} at most per sample, ratio in [{row['ratio_min']:.4f}, {row['ratio_max']:.4f}]; ") if gaps else ""
        print(f"[{iteration:3d}] train success {wins}/{episodes} = {wins / episodes:.2f}; {n} transitions; {replay}"
              f"update: {len(stats['loss'])} steps, kl {row['approx_kl']:+.2e} (last {row['approx_kl_last']:+.2e}), clip fraction "
              f"{row['clip_fraction']:.3f}, grad norm {row['grad_norm']:.3f}, value loss {row['value_loss']:.4f}, explained variance "
              f"{explained:+.2f}; rollout {t_roll:.0f} s (policy {clock['policy']:.0f}, simulators {clock['sim']:.0f}), update {t_update:.0f} s",
              flush=True)
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps(row) + "\n")
    if args.save:
        state = {p.name: x.cpu() for p, x in zip(trained, stored_values())}
        torch.save({"parameters": state, "value_head": value_head.state_dict(), "args": vars(args)}, args.save)
    pool.close()


if __name__ == "__main__":
    main()
