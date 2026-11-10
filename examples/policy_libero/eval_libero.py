"""Success rate of a pi0.5 checkpoint on a LIBERO suite, rolled out through FlashRT-Train's policy schedule.

Every task runs `--episodes` initial states over `--envs` simulator processes; the policy acts for all running
episodes in one batch (with width-invariant GEMMs an episode's actions do not depend on how many others share the batch,
so the result does not depend on --envs).

    PYTHONPATH=<FlashRT-Train>:<openpi>/src FRT_TRAIN_LIB=<libflashrt_train.so> python examples/policy_libero/eval_libero.py \
        --checkpoint-dir <dir with model.safetensors and assets/> --libero <LIBERO checkout> --sim-python <simulator venv>/bin/python \
        --libero-config <dir with config.yaml> --suite libero_10 --envs 10 --episodes 10
"""

import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from libero_policy import MAX_STEPS, EnvPool, Policy, Tasks, flow_schedule  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--libero", required=True, help="the LIBERO checkout")
    ap.add_argument("--sim-python", required=True, help="the simulator environment's python")
    ap.add_argument("--libero-config", required=True, help="directory holding LIBERO's config.yaml")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="", help="comma-separated task indices (default: all)")
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=10, help="initial states per task")
    ap.add_argument("--steps", type=int, default=5, help="denoising steps")
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk")
    ap.add_argument("--max-steps", type=int, default=0, help="episode length (0: the suite's)")
    ap.add_argument("--text-tokens", type=int, default=64)
    ap.add_argument("--tokenizer", default=None, help="PaliGemma's SentencePiece model (default: openpi's cache)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def main():
    args = parse()
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(len(tasks.names)))
    max_steps = args.max_steps or MAX_STEPS[args.suite]
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens)
    schedule = flow_schedule(args.steps)
    gen = torch.Generator(device=policy.device).manual_seed(args.seed)
    pool = EnvPool(args.envs, args.sim_python, args.libero_config, egl_device=args.egl_device, log=args.sim_log)
    rows, t_policy, t_env, calls = [], 0.0, 0.0, 0
    try:
        for task in which:
            t0 = time.time()
            language = pool.make(args.suite, tasks.names[task], seed=args.seed)
            inits = tasks.init_states(task)
            successes, episodes = 0, 0
            for first in range(0, args.episodes, args.envs):
                ids = list(range(min(args.envs, args.episodes - first)))
                replies = pool.reset(ids, [inits[(first + i) % len(inits)] for i in ids])
                obs = {i: r[1] for i, r in zip(ids, replies)}
                steps = {i: 0 for i in ids}
                done = {i: False for i in ids}
                active = list(ids)
                while active:
                    ta = time.time()
                    policy.prefix([obs[i] for i in active], [language] * len(active))
                    raw, _ = policy.sample(len(active), schedule, generator=gen)
                    chunks = policy.env_actions(raw)[:, : args.execute]
                    policy.trainer.synchronize()
                    tb = time.time()
                    replies = pool.step(active, [chunks[k][: max_steps - steps[i]] for k, i in enumerate(active)])
                    t_policy, t_env, calls = t_policy + tb - ta, t_env + time.time() - tb, calls + 1
                    for i, (head, arrays) in zip(active, replies):
                        obs[i], steps[i] = arrays, steps[i] + head["steps"]
                        done[i] = head["success"]
                    active = [i for i in active if not done[i] and steps[i] < max_steps]
                successes += sum(done.values())
                episodes += len(ids)
            rate = successes / episodes
            print(f"task {task:2d} {successes:3d}/{episodes:<3d} = {rate:.2f}  ({time.time() - t0:.0f} s)  {language}", flush=True)
            rows.append({"suite": args.suite, "task": task, "language": language, "successes": successes, "episodes": episodes})
    finally:
        pool.close()
    total, n = sum(r["successes"] for r in rows), sum(r["episodes"] for r in rows)
    print(f"{args.suite}: {total}/{n} = {total / max(n, 1):.3f}; policy {t_policy / max(calls, 1) * 1e3:.0f} ms and simulator "
          f"{t_env / max(calls, 1) * 1e3:.0f} ms per chunk at up to {args.envs} episodes", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"suite": args.suite, "checkpoint": args.checkpoint_dir, "steps": args.steps, "execute": args.execute,
                                "max_steps": max_steps, "successes": total, "episodes": n, "tasks": rows}) + "\n")


if __name__ == "__main__":
    main()
