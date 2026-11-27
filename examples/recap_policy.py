"""The policy's training stage of advantage-conditioned improvement: the whole model's supervised step on stored experience.

One stage of RECAP's algorithm 1 (pi*0.6, arXiv 2511.14759): a policy is trained by flow matching on the actions the
experience holds, every frame's improvement mark written into its prompt and left out of a share of the samples
(eq. 3). The same program serves the three places the algorithm trains a policy, by what the marks are:

    --marks <labels.npz>   the marks a value function gave the frames (the pre-training on demonstrations, an iteration)
    --marks positive       every frame marked improved (the fine-tuning on a task's demonstrations)
    --marks none           no mark at all: the plain supervised baseline

The step is the engine's own (`Trainer.step`: forward, backward, clipping, AdamW over every parameter), on one device
or as a data-parallel group with a process per device. A global batch is accumulated over micro-batches: the engine
adds up each backward's gradient of its own mean loss, so the accumulated gradient is the global batch's times the
number of backwards per device, and it is clipped at that number (the global batch's gradient clipped at 1; AdamW does
not see the scale). The recipe's defaults are the public pi0.5 LIBERO fine-tuning's (batch 256, AdamW, peak learning rate 5e-5 after a linear warm-up
over the first third of the steps, gradient clipping at 1, flow times from Beta(1.5, 1)). Every draw is addressed: the
order of the frames by the epoch, a sample's time, noise and mark dropout by the frame and the epoch.

The parameters come from a checkpoint and, optionally, a parameter file of an earlier stage (`--weights-in`), and go
to a parameter file (`--weights-out`) that a rollout on the policy schedule loads (`flashrt_train.rl.weights`).

    PYTHONPATH=<FlashRT-Train> FRT_TRAIN_LIB=<libflashrt_train.so> python examples/recap_policy.py \
        --checkpoint <pi05 model.safetensors> --norm-stats <norm_stats.json> --libero <LIBERO> --data <set> [<set> ...] \
        --marks positive --steps 200 --devices 0,1 --weights-out policy.bin --json train.jsonl
"""

import argparse
import json
import time

import numpy as np

import os
import shutil

from flashrt_train import device as arrays
from flashrt_train import native, train_state
from flashrt_train.rl import group, recap, weights
from flashrt_train.rl.draws import Draws
from flashrt_train.rl.envs.libero import ACTION_DIM, Prompts, Tasks, device_images
from flashrt_train.rl.envs.libero.demos import action_statistics, model_actions
from flashrt_train.rl.experience import Experience

SAMPLES, ORDER = 4, 5  # key spaces: a training sample's draws, an epoch's order


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="the model's safetensors file (its architecture, and the weights unless --weights-in)")
    ap.add_argument("--weights-in", default=None, help="a parameter file of an earlier stage to start from")
    ap.add_argument("--weights-out", default=None)
    ap.add_argument("--norm-stats", required=True, help="the dataset's norm_stats.json (the actions' quantiles)")
    ap.add_argument("--libero", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--data", nargs="+", required=True, help="experience sets, in the order the marks were made in")
    ap.add_argument("--marks", required=True, help="a labels file (.npz with `indicator`), or `positive`, or `none`")
    ap.add_argument("--drop-share", type=float, default=0.3, help="share of samples whose mark is left out")
    ap.add_argument("--steps", type=int, required=True, help="optimizer steps")
    ap.add_argument("--global-batch", type=int, default=256, help="frames per optimizer step, over all devices")
    ap.add_argument("--micro-batch", type=int, default=16, help="frames per backward on a device")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=None, help="linear warm-up (default: a third of --steps)")
    ap.add_argument("--adamw", default="fused_fp32_master", choices=("fused_fp32_master", "foreach", "fused_bf16"))
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--text-tokens", type=int, default=48)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--devices", default="0", help="CUDA ordinals, one process each")
    ap.add_argument("--arena-gib", type=float, default=24.0, help="the engine's activation arena on each device; what it has no room to keep is recomputed")
    ap.add_argument("--state", default=None, help="directory for the run's state, to continue from after an interruption (a local disk)")
    ap.add_argument("--state-every", type=int, default=200, help="optimizer steps between saved states")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def run(args, link):
    world, rank, root = link.world, link.rank, link.root
    devices = [int(d) for d in args.devices.split(",")]
    per_rank = args.global_batch // world
    if args.global_batch % world or per_rank % args.micro_batch:
        raise SystemExit(f"a global batch of {args.global_batch} is not {world} devices x whole micro-batches of {args.micro_batch}")
    data = Experience(args.data)
    if args.marks in ("positive", "none"):
        marks = None
    else:
        marks = np.load(args.marks)["indicator"]
        if len(marks) != data.n:
            raise SystemExit(f"{args.marks}: {len(marks)} marks, the sets have {data.n} frames")
    tasks = Tasks(args.libero, args.suite)
    text = {int(t): tasks.language(int(t)) for t in np.unique(data.task)}
    q01, q99 = action_statistics(args.norm_stats)
    prompts = Prompts(args.tokenizer, args.text_tokens)
    backwards = per_rank // args.micro_batch
    trainer = native.Trainer(args.checkpoint, objective="flow_matching", adamw=args.adamw, text_tokens=args.text_tokens,
                             suffix_len=args.horizon, cameras=2, max_grad_norm=float(backwards), device=devices[rank],
                             arena_bytes=int(args.arena_gib * (1 << 30)))
    held = {}  # device arrays by micro-batch size
    if args.weights_in:
        weights.load(trainer, args.weights_in)
    if world > 1:
        trainer.set_comm(world, rank, link.broadcast(native.comm_unique_id() if root else None))
    trainer.set_gradient_accumulation(True)
    draws = Draws(args.seed)
    warmup = args.steps // 3 if args.warmup_steps is None else args.warmup_steps
    if root:
        positive = "every frame" if args.marks == "positive" else "none" if marks is None else f"{float(np.mean(marks > 0)):.1%} of the frames"
        print(f"{data.n} frames of {len(data.episodes)} episodes, tasks {sorted(text)}; marked improved: {positive}, the mark left out of "
              f"{args.drop_share:.0%} of the samples; {args.steps} steps of {args.global_batch} frames ({world} devices x "
              f"{backwards} backwards of {args.micro_batch}), lr {args.lr:g} after {warmup} warm-up steps, AdamW {args.adamw}",
              flush=True)

    def epoch_order(epoch):
        return np.random.Generator(np.random.Philox(key=[args.seed, ORDER], counter=[epoch, 0, 0, 0])).permutation(data.n)

    def batch_rows(step):
        """The global batch of a step: the next frames of the epoch's order; the same on every rank."""
        first = step * args.global_batch
        rows = []
        while len(rows) < args.global_batch:
            epoch, at = divmod(first + len(rows), data.n)
            order = orders.setdefault(epoch, epoch_order(epoch))
            take = order[at:at + args.global_batch - len(rows)]
            rows += [(int(j), epoch) for j in take]
        return rows

    def mark_of(j):
        if args.marks == "none":
            return None
        return True if marks is None else bool(marks[j] > 0)

    # the run's state: every rank's files in <state>/new, then the directory renamed to <state>/kept once all are in
    kept = os.path.join(args.state, "kept") if args.state else None
    first = 0
    if kept and os.path.isdir(kept):
        first = train_state.load_training_state(trainer, kept)["extra"]["step"]
        if root:
            print(f"continuing from {kept}: {first} steps taken", flush=True)

    def save_state(step):
        fresh = os.path.join(args.state, "new")
        if root:
            shutil.rmtree(fresh, ignore_errors=True)
        link.broadcast(None)  # the ranks write after rank 0 has cleared the directory
        train_state.save_training_state(trainer, fresh, extra={"step": step, "seed": args.seed, "marks": args.marks})
        link.gather(None)     # every rank's files are in
        if root:
            shutil.rmtree(kept, ignore_errors=True)
            os.replace(fresh, kept)

    orders, t0, window = {}, time.time(), []
    for step in range(first, args.steps):
        lr = args.lr * min(1.0, (step + 1) / max(warmup, 1))
        mine = batch_rows(step)[rank::world]  # the ranks deal the batch out row by row
        for stale in [e for e in orders if e < (step * args.global_batch) // data.n]:
            del orders[stale]
        trainer.zero_gradients()
        loss = 0.0
        for lo in range(0, per_rank, args.micro_batch):
            part = mine[lo:lo + args.micro_batch]
            rows = [j for j, _ in part]
            texts, times = [], np.empty(len(part), dtype=np.float32)
            noise = np.empty((len(part), args.horizon, ACTION_DIM), dtype=np.float32)
            for b, (j, epoch) in enumerate(part):
                keep = recap.keep_mark(draws.uniform(recap.DROP, (SAMPLES, j), epoch), args.drop_share)
                texts.append(recap.marked_prompt(text[int(data.task[j])], mark_of(j) if keep else None))
                times[b] = recap.flow_time(draws.uniform(recap.TIME, (SAMPLES, j), epoch))
                noise[b] = draws.normal(recap.TARGET_NOISE, (SAMPLES, j), epoch, (args.horizon, ACTION_DIM))
            frames, n = data.frames(rows), len(part)
            if n not in held:  # a micro-batch's device arrays, kept and reused
                size = frames["image"].shape[1:3]
                held[n] = {"pixels": arrays.Array(trainer, (n, *size, 3), np.uint8),
                           "images": [arrays.Array(trainer, (n, 3, *size), arrays.BF16) for _ in range(2)],
                           "tokens": arrays.Array(trainer, (n, args.text_tokens), np.int64),
                           "actions": arrays.Array(trainer, (n, args.horizon, ACTION_DIM)), "noise": arrays.Array(trainer, (n, args.horizon, ACTION_DIM))}
            on = held[n]
            images = [device_images(trainer, frames[key], out=on["images"][slot], pixels=on["pixels"]) for slot, key in enumerate(("image", "wrist_image"))]
            tokens, masks = prompts(texts)
            actions = on["actions"].set(model_actions(data.action_chunks(rows, args.horizon), q01, q99, ACTION_DIM))
            r = trainer.forward_backward(images, on["tokens"].set(tokens), masks, actions, on["noise"].set(noise), actions_dtype="f32", time=times)
            loss += r.loss_mean * len(part) / per_rank
        result = trainer.optimizer_step(lr)
        losses = link.gather(loss)
        if kept and (step + 1) % args.state_every == 0 and step + 1 < args.steps:
            trainer.synchronize()
            save_state(step + 1)
        if not root:
            continue
        window.append(float(np.mean(losses)))
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            done = (step + 1) * args.global_batch
            rate = (step + 1 - first) * args.global_batch / (time.time() - t0)
            row = {"step": step + 1, "frames": done, "epochs": done / data.n, "loss": float(np.mean(window)), "lr": lr,
                   "grad_norm": result.grad_total_norm / backwards, "clip_coefficient": result.clip_coefficient, "seconds": time.time() - t0}
            print(f"[{step + 1:5d}] loss {row['loss']:.5f}  grad norm {row['grad_norm']:.3f}  lr {lr:.2e}  {done / data.n:.2f} epochs  "
                  f"{rate:.1f} frames/s", flush=True)
            window = []
            if args.json:
                with open(args.json, "a") as f:
                    f.write(json.dumps(row) + "\n")
    trainer.synchronize()
    if root and args.weights_out:
        weights.save(trainer, args.weights_out, extra={"steps": args.steps, "marks": args.marks, "data": args.data, "seed": args.seed})
        free, total = trainer.device_memory()
        print(f"parameters -> {args.weights_out}  ({time.time() - t0:.0f} s; {(total - free) / 2**30:.1f} GiB of device {devices[rank]} in use)", flush=True)


def main():
    args = parse()
    world = len(args.devices.split(","))
    if world == 1:
        run(args, group.Link())
    else:
        group.spawn(run, world, (args,))


if __name__ == "__main__":
    main()
