"""Two camera slots against three with the third masked, on LIBERO observations.

LIBERO has two views. The host policy feeds the model's third slot a blank image with its mask off; the engine can
also leave the slot out (`cameras=2`): no tower rows and no prefix tokens for it. A masked camera's tokens are attended
by nothing and not counted in the positions, so the two are the same function, and they differ only by the order the
attention's sums over keys run in. This script reads how much that is, next to a difference of the same kind that is
already there in any framework: the three-slot form on shape-dependent GEMM algorithms against itself on invariant ones.

Episodes are driven by the three-slot policy (deterministic sampler); at every decision the same observations and the
same noise go through all three, and the prefix features and the actions are compared.

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/camera_slots_libero.py \
        --checkpoint-dir <dir> --libero <LIBERO> --sim-python <sim venv>/bin/python --libero-config <dir> --tasks 0,7
"""

import argparse
import json

import numpy as np

from flashrt_train.rl.collect import Collector
from flashrt_train.rl.draws import Draws
from flashrt_train.rl.envs.libero import ACTION_DIM, ENV_ACTION_DIM, EnvPool, Policy, Tasks


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--libero", required=True)
    ap.add_argument("--sim-python", required=True)
    ap.add_argument("--libero-config", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0,7")
    ap.add_argument("--envs", type=int, default=12,
                    help="episodes in the batch; not the engine's reference width (8), where the heuristic's algorithms are the invariant ones")
    ap.add_argument("--decisions", type=int, default=24, help="decisions per episode compared")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--execute", type=int, default=10)
    ap.add_argument("--text-tokens", type=int, default=40)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--arena-gib", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--egl-device", type=int, default=0)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


class Reading:
    """Differences of one quantity between an arm and the reference, over every decision."""

    def __init__(self):
        self.sq, self.ref_sq, self.n, self.max, self.differing = 0.0, 0.0, 0, 0.0, 0

    def add(self, got, ref):
        """`got`, `ref`: host arrays."""
        d = got.astype(np.float64) - ref.astype(np.float64)
        self.sq += float((d * d).sum())
        self.ref_sq += float((ref.astype(np.float64) ** 2).sum())
        self.n += d.size
        self.max = max(self.max, float(np.abs(d).max()))
        self.differing += int((got != ref).sum())

    def row(self):
        return {"rms": (self.sq / self.n) ** 0.5, "relative_rms": (self.sq / max(self.ref_sq, 1e-300)) ** 0.5, "max": self.max,
                "differing": self.differing, "elements": self.n}


def main():
    args = parse()
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")]
    pool = EnvPool(args.envs, args.sim_python, args.libero_config, egl_device=args.egl_device)
    env_task = [which[i % len(which)] for i in range(args.envs)]
    prompts, inits = [None] * args.envs, {}
    for task in which:
        ids = [i for i in range(args.envs) if env_task[i] == task]
        language = pool.make(args.suite, tasks.names[task], seed=args.seed, ids=ids)
        inits[task] = tasks.init_states(task)
        for i in ids:
            prompts[i] = language

    def arm(cameras, algo):
        policy = Policy(args.checkpoint_dir, tokenizer=args.tokenizer, text_tokens=args.text_tokens, arena_gib=args.arena_gib, cameras=cameras,
                        trainer_kwargs={"gemm_algo": algo})
        return Collector(policy, pool, prompts, action_dim=ACTION_DIM, steps=args.steps, noise_level=0.0, execute=args.execute,
                         max_steps=args.decisions * args.execute, draws=Draws(args.seed))

    reference = arm(3, "invariant")
    arms = {"two slots": arm(2, "invariant"), "three slots, heuristic GEMM": arm(3, "heuristic")}
    readings = {name: {"feature": Reading(), "action": Reading()} for name in arms}

    everyone = list(range(args.envs))
    start = [i // len(which) for i in everyone]
    keys = dict(zip(everyone, [(0, i) for i in everyone]))
    scenes = [(args.seed * 1_000_003 + env_task[i] * 10_007 + start[i]) % 2**32 for i in everyone]
    replies = pool.reset(everyone, [inits[env_task[i]][start[i]] for i in everyone], scenes)
    obs, active, decisions = {i: r[1] for i, r in zip(everyone, replies)}, list(everyone), 0
    try:
        for decision in range(args.decisions):
            if not active:
                break
            raw, _, feat = reference.act(obs, active, keys, decision, reference.ode)
            raw, feat = raw.numpy(), feat.numpy()  # the collector's arrays are its own until its next decision
            executed = raw[:, : args.execute, :ENV_ACTION_DIM]
            for name, collector in arms.items():
                raw_arm, _, feat_arm = collector.act(obs, active, keys, decision, collector.ode)
                readings[name]["feature"].add(feat_arm.numpy(), feat)
                readings[name]["action"].add(raw_arm.numpy()[:, : args.execute, :ENV_ACTION_DIM], executed)
            chunks = reference.policy.env_actions(raw)[:, : args.execute]
            replies = pool.step(active, [chunks[j] for j in range(len(active))])
            still = []
            for i, (head, arrays) in zip(active, replies):
                obs[i] = arrays
                if not head["success"]:
                    still.append(i)
            active, decisions = still, decisions + 1
    finally:
        pool.close()

    rows = {name: {q: r.row() for q, r in qs.items()} for name, qs in readings.items()}
    print(f"{args.suite} tasks {which}: {args.envs} episodes, {decisions} decisions each at most; against three slots on invariant GEMM "
          f"algorithms, on the same observations and noise (actions are the model's normalized ones, executed horizon and dimensions)")
    for name, qs in rows.items():
        for q, r in qs.items():
            print(f"  {name:28s} {q:8s} rms {r['rms']:.3e} ({r['relative_rms']:.3e} of the reference's), max {r['max']:.3e}, "
                  f"{r['differing']} of {r['elements']} elements differ")
    ratio = {}
    for q in ("feature", "action"):
        own = rows["three slots, heuristic GEMM"][q]["rms"]
        ratio[q] = rows["two slots"][q]["rms"] / own if own > 0.0 else None
    print("  two slots over the heuristic's own difference: "
          + ", ".join(f"{q} {r:.2f}x" if r is not None else f"{q}: the heuristic arm does not differ at this width" for q, r in ratio.items()))
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"suite": args.suite, "tasks": which, "envs": args.envs, "decisions": decisions, "readings": rows, "ratio": ratio}) + "\n")


if __name__ == "__main__":
    main()
