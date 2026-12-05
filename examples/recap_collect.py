"""The rollout stage of advantage-conditioned improvement: a policy's episodes on LIBERO, kept frame by frame, and its evaluation.

One stage of RECAP's algorithm 1 (pi*0.6, arXiv 2511.14759): the current policy acts, and what it did becomes
experience (`flashrt_train.rl.experience`) for the value function and the next policy to be trained on. Every frame
of an episode is kept with the action taken at it, as a demonstration is, so a rollout and a demonstration are the
same kind of data.

The policy is a checkpoint directory (the architecture and the action statistics) with, optionally, the parameters of
a training stage over it (`--weights`, `flashrt_train.rl.weights`), on FlashRT-Train's policy schedule: the
deterministic sampler from addressed noise, so an episode is a function of the weights, its initial state and its key.
`--mark positive` prompts the policy with the improvement mark (a policy trained with marks); `none` leaves the
task's text as it is.

    --out <set>            collect `--episodes` episodes per task from drawn initial states and write them as a set
    --eval-episodes N      evaluate on each task's first N initial states: successes, and the steps successes took

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/recap_collect.py \
        --checkpoint-dir <dir> --weights policy.bin --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> \
        --tasks 0 --mark positive --eval-episodes 50 --episodes 128 --out <set> --json collect.jsonl
"""

import argparse
import json
import time

import numpy as np

from flashrt_train.rl import recap, weights
from flashrt_train.rl.collect import Collector
from flashrt_train.rl.draws import Draws
from flashrt_train.rl.envs.libero import ACTION_DIM, EnvPool, Policy, Tasks, reset_check
from flashrt_train.rl.experience import Writer

TRAINING, EVALUATION, STARTS = 0, 1, 3  # key spaces: episodes of each kind, and the rounds' initial states


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--weights", default=None, help="a parameter file to load over the checkpoint")
    ap.add_argument("--libero", required=True)
    ap.add_argument("--sim-python", required=True)
    ap.add_argument("--libero-config", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0", help="comma-separated task indices; the environments are dealt round robin")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--mark", default="none", choices=("positive", "negative", "none"))
    ap.add_argument("--steps", type=int, default=10, help="denoising steps")
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk")
    ap.add_argument("--max-steps", type=int, default=480, help="episode length in environment steps")
    ap.add_argument("--episodes", type=int, default=0, help="episodes per task to collect into --out")
    ap.add_argument("--round", type=int, default=0, help="which collection this is: its episodes' keys and starts follow from it")
    ap.add_argument("--out", default=None, help="directory of the experience set to write")
    ap.add_argument("--eval-episodes", type=int, default=0, help="each task's first N initial states")
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--text-tokens", type=int, default=48)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--keep-scene", action="store_true",
                    help="an environment's resets after its first keep the scene; the check of "
                         "tools/pi05/libero_reset_check.py runs first, and a task that fails it stops the run")
    ap.add_argument("--arena-gib", type=float, default=16.0)
    ap.add_argument("--sim-log", default=None)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def run(args):
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")]
    if args.keep_scene:  # no collection on a task whose kept scene is another episode
        reset_check.require(args.suite, {t: (tasks.names[t], tasks.init_states(t)) for t in which}, args.sim_python, args.libero_config,
                            egl_device=args.egl_device, seed=args.seed, log=args.sim_log)
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, arena_gib=args.arena_gib, device=args.device,
                    trainer_kwargs={"gemm_algo": args.gemm_algo})
    if args.weights:
        weights.load(policy.trainer, args.weights)
    pool = EnvPool(args.envs, args.sim_python, args.libero_config, egl_device=args.egl_device, log=args.sim_log, keep_scene=args.keep_scene)
    env_task = [which[i % len(which)] for i in range(args.envs)]
    envs_of = {task: [i for i in range(args.envs) if env_task[i] == task] for task in which}
    text, inits = {}, {}
    for task in which:
        text[task] = pool.make(args.suite, tasks.names[task], seed=args.seed, ids=envs_of[task])
        inits[task] = tasks.init_states(task)
    mark = {"positive": True, "negative": False, "none": None}[args.mark]
    prompts = [recap.marked_prompt(text[t], mark) for t in env_task]
    draws = Draws(args.seed)
    collector = Collector(policy, pool, prompts, action_dim=ACTION_DIM, steps=args.steps, noise_level=0.0, execute=args.execute,
                          max_steps=args.max_steps, draws=draws)
    row = {"tasks": which, "mark": args.mark, "weights": args.weights, "seed": args.seed, "round": args.round}

    def starts(init_ids):
        states = [inits[env_task[i]][init_ids[i] % len(inits[env_task[i]])] for i in range(args.envs)]
        seeds = [(args.seed * 1_000_003 + env_task[i] * 10_007 + init_ids[i] % len(inits[env_task[i]])) % 2**32 for i in range(args.envs)]
        return states, seeds

    if args.eval_episodes:
        t0, won, steps_won = time.time(), {task: 0 for task in which}, {task: [] for task in which}
        for r in range(max(-(-args.eval_episodes // len(envs_of[task])) for task in which)):
            init_ids = [r * len(envs_of[env_task[i]]) + envs_of[env_task[i]].index(i) for i in range(args.envs)]
            keys = [(EVALUATION, env_task[i] * 1_000_000 + init_ids[i]) for i in range(args.envs)]  # the same noise at every evaluation
            states, seeds = starts(init_ids)
            success, _, steps = collector.episodes(range(args.envs), states, keys, scene_seeds=seeds, groups=2)
            for i in range(args.envs):
                if init_ids[i] < args.eval_episodes and success[i]:
                    won[env_task[i]] += 1
                    steps_won[env_task[i]].append(steps[i])
        row["eval"] = {str(t): [won[t], args.eval_episodes] for t in which}
        row["eval_steps_of_successes"] = {str(t): (float(np.mean(steps_won[t])) if steps_won[t] else None) for t in which}
        row["eval_s"] = time.time() - t0
        print("eval: " + "  ".join(f"task {t}: {won[t]}/{args.eval_episodes}" + (f" in {np.mean(steps_won[t]):.0f} steps" if steps_won[t] else "")
                                   for t in which) + f"   (mark: {args.mark}; {row['eval_s']:.0f} s)", flush=True)

    if args.out and args.episodes:
        t0, writer, wins, lengths = time.time(), Writer(args.out), {task: 0 for task in which}, []
        rounds = max(-(-args.episodes // len(envs_of[task])) for task in which)
        counted = {task: 0 for task in which}
        for r in range(rounds):
            round_id = args.round * 1000 + r
            init_ids = [draws.index((STARTS, round_id), i, len(inits[env_task[i]])) for i in range(args.envs)]
            keys = {i: (TRAINING, round_id * args.envs + i) for i in range(args.envs)}
            states, seeds = starts(init_ids)
            replies = pool.reset(list(range(args.envs)), states, seeds)
            obs = {i: reply[1] for i, reply in zip(range(args.envs), replies)}
            frames = {i: {"image": [], "wrist_image": []} for i in range(args.envs)}
            actions, success, steps = {i: [] for i in range(args.envs)}, {i: False for i in range(args.envs)}, {i: 0 for i in range(args.envs)}
            active, decision = list(range(args.envs)), 0
            while active:
                raw, _, _ = collector.act(obs, active, keys, decision, collector.ode)
                chunks = policy.env_actions(raw)[:, : args.execute]
                sent = [chunks[j][: args.max_steps - steps[i]] for j, i in enumerate(active)]
                replies = pool.step(active, sent, record=True)
                still = []
                for i, chunk, (head, arrays) in zip(active, sent, replies):
                    k = head["steps"]
                    for key in frames[i]:  # the frame each action was taken at: the observation, then the views after the steps before the last
                        frames[i][key].append(obs[i][key][None])
                        if k > 1:
                            frames[i][key].append(arrays["steps." + key][: k - 1])
                    actions[i].append(np.asarray(chunk[:k], dtype=np.float32))
                    obs[i] = {key: arrays[key] for key in ("image", "wrist_image")}
                    steps[i], success[i] = steps[i] + k, bool(head["success"])
                    if not success[i] and steps[i] < args.max_steps:
                        still.append(i)
                active, decision = still, decision + 1
            for i in range(args.envs):
                task = env_task[i]
                if counted[task] >= args.episodes:  # the last round's environments past a task's count ran along
                    continue
                counted[task] += 1
                writer.add({key: np.concatenate(parts) for key, parts in frames[i].items()}, np.concatenate(actions[i]), task=task,
                           success=success[i], source="rollout", round=args.round, mark=args.mark)
                wins[task] += int(success[i])
                lengths.append(steps[i])
        writer.close()
        row.update({"collected": {str(t): [wins[t], counted[t]] for t in which}, "frames": writer.frames, "collect_s": time.time() - t0,
                    "out": args.out})
        print("collected: " + "  ".join(f"task {t}: {wins[t]}/{counted[t]} successes" for t in which)
              + f"; {writer.frames} frames -> {args.out}   ({row['collect_s']:.0f} s)", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(row) + "\n")
    pool.close()


if __name__ == "__main__":
    run(parse())
