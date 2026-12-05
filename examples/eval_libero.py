"""Success rate of a pi0.5 checkpoint on a LIBERO suite, rolled out through FlashRT-Train's policy schedule.

Every task runs `--episodes` initial states over `--envs` simulator processes; the policy acts for all running
episodes in one batch. With width-invariant GEMMs an episode's actions do not depend on how many others share the batch,
and its noise is addressed by its task and initial state, so the result does not depend on --envs.

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/eval_libero.py \
        --checkpoint-dir <dir with model.safetensors and assets/> --libero <LIBERO checkout> --sim-python <simulator venv>/bin/python \
        --libero-config <dir with config.yaml> --suite libero_10 --envs 10 --episodes 10
"""

import argparse
import json
import time

from flashrt_train.rl.collect import Collector
from flashrt_train.rl.draws import Draws
from flashrt_train.rl.envs.libero import ACTION_DIM, MAX_STEPS, EnvPool, Policy, Tasks, reset_check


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
    ap.add_argument("--cameras", type=int, default=2, choices=(2, 3), help="camera slots the model runs (2: the absent third left out; 3: a blank, masked third)")
    ap.add_argument("--gemm-algo", default="invariant", choices=("invariant", "heuristic"))
    ap.add_argument("--arena-gib", type=float, default=24.0)
    ap.add_argument("--groups", type=int, default=1, help="groups of environments that take turns (simulators and policy overlap)")
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--keep-scene", action="store_true",
                    help="an environment's resets after its first at a task keep the scene; the check of "
                         "tools/pi05/libero_reset_check.py runs first, and a task that fails it stops the run")
    ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def main():
    args = parse()
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(len(tasks.names)))
    max_steps = args.max_steps or MAX_STEPS[args.suite]
    if args.keep_scene:  # no evaluation of a task whose kept scene is another episode
        reset_check.require(args.suite, {t: (tasks.names[t], tasks.init_states(t)) for t in which}, args.sim_python, args.libero_config,
                            egl_device=args.egl_device, seed=args.seed, log=args.sim_log)
    policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, cameras=args.cameras, arena_gib=args.arena_gib,
                    trainer_kwargs={"gemm_algo": args.gemm_algo})
    pool = EnvPool(args.envs, args.sim_python, args.libero_config, egl_device=args.egl_device, log=args.sim_log, keep_scene=args.keep_scene)
    collector = Collector(policy, pool, [None] * args.envs, action_dim=ACTION_DIM, steps=args.steps, noise_level=0.0,
                          execute=args.execute, max_steps=max_steps, draws=Draws(args.seed))
    rows, chunks = [], 0
    try:
        for task in which:
            t0 = time.time()
            language = pool.make(args.suite, tasks.names[task], seed=args.seed)
            collector.prompts = [language] * args.envs
            inits = tasks.init_states(task)
            successes, episodes, outcomes = 0, 0, {}
            for first in range(0, args.episodes, args.envs):
                ids = list(range(min(args.envs, args.episodes - first)))
                starts = [(first + i) % len(inits) for i in ids]
                keys = [(0, task * 1_000_000 + start) for start in starts]  # an episode's noise goes with its task and initial state
                scenes = [(args.seed * 1_000_003 + task * 10_007 + start) % 2**32 for start in starts]
                success, _, steps = collector.episodes(ids, [inits[start] for start in starts], keys, scene_seeds=scenes, groups=args.groups)
                successes += sum(success.values())
                outcomes.update({starts[i]: int(success[i]) for i in ids})
                episodes += len(ids)
                chunks += max(-(-n // args.execute) for n in steps.values())
            rate = successes / episodes
            print(f"task {task:2d} {successes:3d}/{episodes:<3d} = {rate:.2f}  ({time.time() - t0:.0f} s)  {language}", flush=True)
            rows.append({"suite": args.suite, "task": task, "language": language, "successes": successes, "episodes": episodes,
                         "outcomes": [outcomes[k] for k in sorted(outcomes)]})  # by initial state
    finally:
        pool.close()
    t_policy, t_env, calls = collector.clock["policy"], collector.clock["sim"], chunks
    total, n = sum(r["successes"] for r in rows), sum(r["episodes"] for r in rows)
    print(f"{args.suite}: {total}/{n} = {total / max(n, 1):.3f}; policy {t_policy / max(calls, 1) * 1e3:.0f} ms and simulator "
          f"{t_env / max(calls, 1) * 1e3:.0f} ms per chunk at up to {args.envs} episodes", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"suite": args.suite, "checkpoint": args.checkpoint_dir, "steps": args.steps, "execute": args.execute,
                                "max_steps": max_steps, "cameras": args.cameras, "gemm_algo": args.gemm_algo, "seed": args.seed, "successes": total, "episodes": n,
                                "tasks": rows}) + "\n")


if __name__ == "__main__":
    main()
