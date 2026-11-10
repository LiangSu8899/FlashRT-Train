"""On-policy fine-tuning of pi0.5 on LIBERO with the rollout and the update on one arithmetic.

PPO over the flow policy's denoising chain, the way RLinf's piRL configures it for LIBERO: at every environment step one
denoising step, picked at random, is the flow-SDE transition and the others are deterministic; the policy's
log-probability is that transition's, over the executed part of the action chunk; the action expert trains, the vision
tower and the language model do not; a value function reads the language model's features.

What this loop adds is where the two forwards run. The rollout is FlashRT-Train's policy schedule and so is the update:
every transition's prefix is kept as a record, and the update evaluates the action expert against it, forward and
backward (`policy_import` / `policy_forward_kept` / `policy_backward`). With `--gemm-algo invariant` the update's forward
returns the rollout's velocity bit for bit, so every probability ratio is exactly 1 before a parameter moves. With
`--gemm-algo heuristic` the same engine picks its GEMM algorithms per call shape, as a framework does, and the two
forwards differ whenever the rollout's width is not the update's: the control arm.

Each iteration prints what the update's forward makes of the fresh rollout before any step (`replay`: elements of the
velocity that differ, and the spread of the probability ratio), then the update's statistics and the success rates.

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/policy_libero/ppo_libero.py \
        --checkpoint-dir <dir> --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> \
        --suite libero_10 --tasks 5,8 --envs 32 --iterations 50 --json run.jsonl
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from libero_policy import ACTION_DIM, ENV_ACTION_DIM, MAX_STEPS, EnvPool, Policy, Tasks, flow_schedule  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--libero", required=True)
    ap.add_argument("--sim-python", required=True)
    ap.add_argument("--libero-config", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="5", help="comma-separated task indices; the environments are dealt round robin")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--rollouts", type=int, default=2, help="episodes per environment per iteration")
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--steps", type=int, default=5, help="denoising steps")
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk")
    ap.add_argument("--max-steps", type=int, default=480, help="episode length in environment steps")
    ap.add_argument("--noise-level", type=float, default=0.5, help="the flow-SDE transition's noise level")
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--reward", type=float, default=5.0, help="reward at success")
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-every", type=int, default=5, help="iterations between deterministic evaluations (0: never)")
    ap.add_argument("--eval-rounds", type=int, default=1, help="evaluation episodes per environment (the first initial states)")
    ap.add_argument("--buffer-device", default="cpu", help="where the prefix records wait for the update: cpu or cuda:N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=24.0)
    ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


class Critic(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, 1024), torch.nn.SiLU(), torch.nn.Linear(1024, 512), torch.nn.SiLU(),
                                       torch.nn.Linear(512, 256), torch.nn.SiLU(), torch.nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def log_prob(v, x, x_next, a, b, s, execute):
    """The chosen transition's log-probability over the executed actions: [batch]. mean = a x + b v, formed as the engine does."""
    mean = a[:, None, None] * x + b[:, None, None] * v
    z = (x_next - mean) / s[:, None, None]
    lp = -torch.log(s)[:, None, None] - 0.5 * math.log(2.0 * math.pi) - 0.5 * z * z
    return lp[:, :execute, :ENV_ACTION_DIM].sum(dim=(1, 2))


def main():
    args = parse()
    rng = np.random.default_rng(args.seed)
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")]
    horizon_chunks = args.max_steps // args.execute
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, trainable=True, arena_gib=args.arena_gib,
                    trainer_kwargs={"gemm_algo": args.gemm_algo, "beta2": 0.95, "weight_decay": 0.01})
    trainer, dev = policy.trainer, policy.device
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
    print(f"{args.suite} tasks {which}: {args.envs} environments, {args.rollouts} episodes each per iteration, up to {horizon_chunks} chunks; "
          f"{args.steps} denoising steps, noise level {args.noise_level}; GEMM algorithms: {args.gemm_algo}", flush=True)

    critic = Critic(trainer.policy_feature_dim()).to(dev)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.value_lr)
    capacity = args.envs * args.rollouts * horizon_chunks
    record_bytes = trainer.policy_record_bytes()
    buf_dev = torch.device(args.buffer_device)
    records = torch.empty(capacity, record_bytes, dtype=torch.uint8, device=buf_dev)
    print(f"prefix records: {record_bytes / 2**20:.1f} MiB each, room for {capacity} on {buf_dev} ({capacity * record_bytes / 2**30:.1f} GiB)", flush=True)

    def act(obs, active, schedule, eps_step=None, trace=False):
        """Prefix and one rollout for the active environments; returns (raw actions, trace tensors or None, the prefix feature)."""
        policy.prefix([obs[i] for i in active], [prompts[i] for i in active])
        feat = torch.empty(len(active), trainer.policy_feature_dim(), device=dev)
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
        return actions, (tx, tv), feat

    def run_episodes(init_ids, collect):
        """One episode per environment from the given initial states. With `collect`, the stochastic policy and its transitions."""
        ids = list(range(args.envs))
        replies = pool.reset(ids, [inits[env_task[i]][init_ids[i] % len(inits[env_task[i]])] for i in ids])
        obs = {i: r[1] for i, r in zip(ids, replies)}
        steps, success, active = {i: 0 for i in ids}, {i: False for i in ids}, list(ids)
        traj = {i: [] for i in ids}  # per environment: its transitions' buffer rows, in order
        last_value = {i: 0.0 for i in ids}
        while active:
            if collect:
                k = int(rng.integers(0, args.steps))
                sigma = np.zeros(args.steps, dtype=np.float32)
                sigma[k] = s_sde[k]
                a, b = a_ode.copy(), b_ode.copy()
                a[k], b[k] = a_sde[k], b_sde[k]
                raw, (tx, tv), feat = act(obs, active, (t_ode, a, b, sigma), eps_step=k, trace=True)
                with torch.no_grad():
                    value = critic(feat)
                n, row0 = len(active), store["n"]
                rows = slice(row0, row0 + n)
                rec = torch.empty(n, record_bytes, dtype=torch.uint8, device=dev)
                trainer.policy_export(rec)
                records[rows] = rec.to(buf_dev)
                x_next = tx[k + 1] if k + 1 < args.steps else raw
                store["x"][rows], store["v"][rows], store["x_next"][rows] = tx[k], tv[k], x_next
                store["k"][rows] = k
                store["feat"][rows], store["value"][rows] = feat, value
                store["n"] = row0 + n
            else:
                raw, _, _ = act(obs, active, ode)
            chunks = policy.env_actions(raw)[:, : args.execute]
            trainer.synchronize()
            replies = pool.step(active, [chunks[j][: args.max_steps - steps[i]] for j, i in enumerate(active)])
            still = []
            for j, (i, (head, arrays)) in enumerate(zip(active, replies)):
                obs[i], steps[i], success[i] = arrays, steps[i] + head["steps"], head["success"]
                if collect:
                    traj[i].append(row0 + j)
                    store["reward"][row0 + j] = args.reward if head["success"] else 0.0
                    store["done"][row0 + j] = 1.0 if head["success"] else 0.0
                if not success[i] and steps[i] < args.max_steps:
                    still.append(i)
            active = still
        if collect:  # an episode cut by the step limit bootstraps from its last observation's value
            cut = [i for i in ids if not success[i]]
            if cut:
                policy.prefix([obs[i] for i in cut], [prompts[i] for i in cut])
                feat = torch.empty(len(cut), trainer.policy_feature_dim(), device=dev)
                trainer.policy_prefix_features(feat)
                with torch.no_grad():
                    for i, val in zip(cut, critic(feat).tolist()):
                        last_value[i] = val
        return success, traj, last_value

    def evaluate(rounds):
        won = {task: 0 for task in which}
        for r in range(rounds):
            per_task = {task: 0 for task in which}
            init_ids = []
            for i in range(args.envs):  # every task's environments walk its initial states from the first
                init_ids.append(r * sum(1 for e in env_task if e == env_task[i]) + per_task[env_task[i]])
                per_task[env_task[i]] += 1
            success, _, _ = run_episodes(init_ids, collect=False)
            for i, ok in success.items():
                won[env_task[i]] += int(ok)
        count = {task: rounds * sum(1 for e in env_task if e == task) for task in which}
        return {task: (won[task], count[task]) for task in which}

    store = {}
    a_sde_t, b_sde_t, s_sde_t = (torch.from_numpy(x).to(dev) for x in (a_sde, b_sde, s_sde))
    t_ode_np = t_ode
    for iteration in range(args.iterations + 1):
        row = {"iteration": iteration, "gemm_algo": args.gemm_algo, "noise_level": args.noise_level, "tasks": which, "seed": args.seed}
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
        shape = (capacity, policy.horizon, ACTION_DIM)
        store = {"n": 0, "x": torch.empty(shape, device=dev), "v": torch.empty(shape, device=dev), "x_next": torch.empty(shape, device=dev),
                 "k": torch.zeros(capacity, dtype=torch.long, device=dev), "feat": torch.empty(capacity, trainer.policy_feature_dim(), device=dev),
                 "value": torch.zeros(capacity, device=dev), "reward": torch.zeros(capacity, device=dev), "done": torch.zeros(capacity, device=dev)}
        adv, ret = torch.zeros(capacity, device=dev), torch.zeros(capacity, device=dev)
        wins = episodes = 0
        for _ in range(args.rollouts):
            init_ids = [int(rng.integers(0, len(inits[env_task[i]]))) for i in range(args.envs)]
            success, traj, last_value = run_episodes(init_ids, collect=True)
            wins, episodes = wins + sum(success.values()), episodes + args.envs
            for i, rows_i in traj.items():  # GAE over the episode's chunks
                next_value, gae = last_value[i], 0.0
                for r_ in reversed(rows_i):
                    not_done = 1.0 - float(store["done"][r_])
                    delta = float(store["reward"][r_]) + args.gamma * next_value * not_done - float(store["value"][r_])
                    gae = delta + args.gamma * args.lam * not_done * gae
                    adv[r_], ret[r_] = gae, gae + float(store["value"][r_])
                    next_value = float(store["value"][r_])
        n = store["n"]
        t_roll = time.time() - t0
        k_all = store["k"][:n]
        a_k, b_k, s_k = a_sde_t[k_all], b_sde_t[k_all], s_sde_t[k_all]
        times = t_ode_np[k_all.cpu().numpy()]
        logp_old = log_prob(store["v"][:n], store["x"][:n], store["x_next"][:n], a_k, b_k, s_k, args.execute)
        adv_n = (adv[:n] - adv[:n].mean()) / (adv[:n].std() + 1e-8)

        def forward(idx):
            """The update's forward for transitions idx: the kept prefix in, the velocity out (left open for a backward)."""
            keep = records[idx.to(buf_dev)].to(dev).contiguous()
            trainer.policy_import(keep)
            x = store["x"][idx].contiguous()
            v = torch.empty_like(x)
            trainer.policy_forward_kept(x, times[idx.cpu().numpy()], v)
            return v, x, keep

        # ---- what the update's forward makes of this rollout, before any step ----
        t1 = time.time()
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed * 1000 + iteration)).to(dev)
        differing = total = 0
        log_ratios = []
        for lo in range(0, min(n, 1024), args.minibatch):
            idx = order[lo:lo + args.minibatch]
            v, x, _keep = forward(idx)
            trainer.synchronize()
            differing += int((v != store["v"][idx]).sum())
            total += v.numel()
            log_ratios.append(log_prob(v, x, store["x_next"][idx], a_k[idx], b_k[idx], s_k[idx], args.execute) - logp_old[idx])
        lr_all = torch.cat(log_ratios).double()
        row.update({"transitions": n, "train_success": wins / episodes, "rollout_s": t_roll, "replay_differing": differing, "replay_elements": total,
                    "log_ratio_rms": float(lr_all.pow(2).mean().sqrt()), "ratio_min": float(lr_all.min().exp()), "ratio_max": float(lr_all.max().exp())})
        t_check = time.time() - t1

        # ---- updates ----
        t2 = time.time()
        stats = {"loss": [], "clipped": [], "kl": [], "vloss": []}
        for epoch in range(args.update_epochs):
            order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed * 1000 + iteration * 10 + epoch + 1)).to(dev)
            for lo in range(0, n, args.minibatch):
                idx = order[lo:lo + args.minibatch]
                v, x, _keep = forward(idx)
                leaf = v.clone().requires_grad_(True)
                logp = log_prob(leaf, x, store["x_next"][idx], a_k[idx], b_k[idx], s_k[idx], args.execute)
                ratio = torch.exp(logp - logp_old[idx])
                surrogate = torch.min(ratio * adv_n[idx], torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_n[idx])
                loss = -surrogate.mean()
                loss.backward()
                cot = leaf.grad.contiguous()
                trainer.policy_backward(cot)
                trainer.optimizer_step(args.lr)
                value = critic(store["feat"][idx])
                vloss = 0.5 * (value - ret[idx]).pow(2).mean()
                critic_opt.zero_grad(set_to_none=True)
                vloss.backward()
                critic_opt.step()
                with torch.no_grad():
                    stats["loss"].append(float(loss))
                    stats["clipped"].append(float(((ratio - 1.0).abs() > args.clip).float().mean()))
                    stats["kl"].append(float((logp_old[idx] - logp).mean()))
                    stats["vloss"].append(float(vloss))
        t_update = time.time() - t2
        row.update({"update_s": t_update, "check_s": t_check, "loss": float(np.mean(stats["loss"])), "clipped": float(np.mean(stats["clipped"])),
                    "kl": float(np.mean(stats["kl"])), "value_loss": float(np.mean(stats["vloss"])),
                    "first_minibatch_clipped": stats["clipped"][0]})
        print(f"[{iteration:3d}] train success {wins}/{episodes} = {wins / episodes:.2f}; {n} transitions; replay: {differing} of {total} velocity "
              f"elements differ, log-ratio rms {row['log_ratio_rms']:.2e}, ratio in [{row['ratio_min']:.4f}, {row['ratio_max']:.4f}]; "
              f"update: loss {row['loss']:+.4f}, kl {row['kl']:+.2e}, clipped {row['clipped']:.3f}, value loss {row['value_loss']:.3f}; "
              f"rollout {t_roll:.0f} s, update {t_update:.0f} s", flush=True)
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps(row) + "\n")
    pool.close()


if __name__ == "__main__":
    main()
