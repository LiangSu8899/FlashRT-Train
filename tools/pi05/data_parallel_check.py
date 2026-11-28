"""Data-parallel steps in every form the reduction takes, checked for what all of them must keep: after a step every
rank holds the same parameters.

One process per GPU, each with the whole model and its own samples; rank 0 makes the communicator id and the others
join it (`Trainer.set_comm`). What a step does with the ranks' gradients depends on the form:

  * no clipping, sharded optimizer: each layer is reduce-scattered, updated in slices and all-gathered behind the backward;
  * no clipping, replicated optimizer: each layer is all-reduced and updated by every rank behind the backward;
  * clipping: the update waits for the whole gradient's norm, so the layers are all-reduced behind the backward and the
    optimizer steps afterwards; sharded, the norm is summed across the ranks' slices and every layer's updated
    parameters are gathered from their owners after the step;
  * a profile with bf16 shadows of fp32 parameters (`f32_autocast`): the same path as clipping, whatever the clipping;
  * gradient accumulation (`Trainer.set_gradient_accumulation`): nothing is reduced behind a backward; every rank sums
    its own backwards, as many as it has, and the optimizer step reduces the sums once. The ranks may run different
    numbers of backwards, one of them none.

Each form runs a few steps from the checkpoint in fresh processes. It passes when every rank finishes, the ranks start
from the same bits, end on the same bits (two position-weighted integer sums over every parameter's stored bits, per
parameter) and the parameters moved. For two forms that differ only in where the optimizer's state lives, the tool also
reads whether they end on the same parameters: they need not under clipping (the norm's sum runs in another order).
One pair must: a sum of one backward per rank is that backward, so accumulating one and stepping is the plain step.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/data_parallel_check.py \
        --checkpoint model.safetensors [--devices 0,1] [--forms clip,shadows]
"""

import argparse
import json
import math
import multiprocessing
import os
import queue
import sys
import time
import traceback

ACTION_DIM = 32
MASK64 = (1 << 64) - 1
CHUNK = 1 << 22

FORMS = {
    "noclip": ("no clipping, sharded optimizer", {"profile": "openpi_bf16", "max_grad_norm": 0.0, "shard_optimizer": True}),
    "noclip-replicated": ("no clipping, replicated optimizer", {"profile": "openpi_bf16", "max_grad_norm": 0.0, "shard_optimizer": False}),
    "clip": ("clipping, sharded optimizer", {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": True}),
    "clip-replicated": ("clipping, replicated optimizer", {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": False}),
    "shadows": ("bf16 shadows (f32_autocast), sharded optimizer", {"profile": "f32_autocast", "max_grad_norm": 0.0, "shard_optimizer": True}),
    # "backwards": accumulated backwards per step, by rank (not a Trainer argument)
    "accumulated-one": ("one accumulated backward per rank, clipping, sharded optimizer",
                        {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": True, "backwards": (1, 1)}),
    "accumulated": ("two accumulated backwards on rank 0 and one on the others, clipping, sharded optimizer",
                    {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": True, "backwards": (2, 1)}),
    "accumulated-replicated": ("two accumulated backwards on rank 0 and one on the others, clipping, replicated optimizer",
                               {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": False, "backwards": (2, 1)}),
    "accumulated-idle": ("two accumulated backwards on rank 0 and none on the others, clipping, sharded optimizer",
                         {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": True, "backwards": (2, 0)}),
}
PAIRS = (("noclip", "noclip-replicated"), ("clip", "clip-replicated"), ("accumulated", "accumulated-replicated"))
SAME = (("clip", "accumulated-one"),)  # pairs that must end on the same parameters


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--devices", default="0,1", help="CUDA ordinals, one rank each")
    ap.add_argument("--forms", default=",".join(FORMS), help="of: " + ", ".join(FORMS))
    ap.add_argument("--batch", type=int, default=2, help="samples per rank")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--text-tokens", type=int, default=64)
    ap.add_argument("--adamw", default="foreach", choices=["foreach", "fused_bf16", "fused_fp32_master"])
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--margin-gib", type=float, default=4.0, help="device memory left outside the engine's arena, for this tool's tensors")
    ap.add_argument("--sum-gib", type=float, default=12.0, help="more device memory left outside the arena in the accumulated forms, for the running sum of the gradients")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds a form may take")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def sample(batch, text_tokens, horizon, seed, device):
    import numpy as np
    import torch

    g = torch.Generator().manual_seed(seed)
    images = [(torch.randint(0, 256, (batch, 3, 224, 224), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0)
              .to(device, torch.bfloat16).contiguous() for _ in range(3)]
    tokens = torch.randint(1, 257152, (batch, text_tokens), generator=g)
    mask = torch.zeros(batch, text_tokens, dtype=torch.bool)
    for b in range(batch):
        mask[b, : text_tokens - 5 * (b % 8)] = True
    actions = torch.randn(batch, horizon, ACTION_DIM, generator=g).to(device).contiguous()
    noise = torch.randn(batch, horizon, ACTION_DIM, generator=g).to(device).contiguous()
    t = (torch.rand(batch, generator=g) * 0.998 + 0.001).numpy().astype(np.float32)
    return images, (tokens * mask).to(device).contiguous(), mask.numpy().astype(np.uint8), actions, noise, t


def checksums(trainer, device):
    """Per parameter, two wrapping integer sums over its stored bits: the elements, and the elements weighted by their
    position. Computed on the device, in the same order on every rank."""
    import torch

    kinds = {"bf16": (torch.bfloat16, torch.int16), "f32": (torch.float32, torch.int32)}
    out = []
    for p in trainer.params():
        dtype, bits_dtype = kinds[p.dtype]
        buf = torch.empty(p.shape, dtype=dtype, device=device)
        trainer.read_param(p.index, buf)
        bits = buf.reshape(-1).view(bits_dtype)
        plain = weighted = 0
        for lo in range(0, bits.numel(), CHUNK):
            v = bits[lo:lo + CHUNK].to(torch.int64)
            w = torch.arange(lo, lo + v.numel(), dtype=torch.int64, device=device) % 65521 + 1
            plain += int(v.sum())
            weighted += int((v * w).sum())
        out.append((p.name, plain & MASK64, weighted & MASK64))
        del buf, bits
    return out


def open_trainer(rank, world, device_index, form, args, inbox, outbox):
    """This rank's trainer in the given form, joined to its group when there is one: (trainer, torch device)."""
    import torch

    from flashrt_train.native import Trainer, comm_unique_id

    margin = args.margin_gib + (getattr(args, "sum_gib", 0.0) if "backwards" in form else 0.0)  # the running sum is a second gradient
    form = {k: v for k, v in form.items() if k != "backwards"}
    trainer = Trainer(args.checkpoint, objective="flow_matching", text_tokens=args.text_tokens, device=device_index,
                      arena_margin_bytes=int(margin * (1 << 30)), **{"adamw": args.adamw, **form})
    if world > 1:
        if rank == 0:
            outbox.put(("id", rank, comm_unique_id()))
        trainer.set_comm(world, rank, inbox.get())
    return trainer, torch.device(f"cuda:{device_index}")


def take_steps(trainer, device, rank, args, first, last, backwards=None):
    """Steps `first` to `last` - 1 on this rank's samples (a step's samples depend on the step and the rank alone). With
    `backwards` (a count per rank), a step is that many accumulated backwards, each on its own samples (the first on the
    plain step's), and the optimizer step that reduces the ranks' sums."""
    out = []
    if backwards is not None:
        trainer.set_gradient_accumulation(True)
    for step in range(first, last):
        seed = args.seed + 1000 * step + rank
        if backwards is None:
            images, tokens, mask, actions, noise, t = sample(args.batch, args.text_tokens, trainer.suffix_len, seed, device)
            r = trainer.step(images, tokens, mask, actions, noise, lr=args.lr, actions_dtype="f32", time=t)
            loss = r.loss_mean
        else:
            trainer.zero_gradients()
            loss = 0.0
            for j in range(backwards[min(rank, len(backwards) - 1)]):
                images, tokens, mask, actions, noise, t = sample(args.batch, args.text_tokens, trainer.suffix_len, seed + 100 * j, device)
                loss = trainer.forward_backward(images, tokens, mask, actions, noise, actions_dtype="f32", time=t).loss_mean
            r = trainer.optimizer_step(args.lr)
        out.append((loss, r.grad_total_norm, r.clip_coefficient))
    trainer.synchronize()
    return out


def leave(outbox, rank, error):
    """A failing rank must not leave its peers waiting in the reduction: it reports and exits, and the parent stops them."""
    traceback.print_exc()
    outbox.put(("error", rank, f"{type(error).__name__}: {error}"))
    outbox.close()
    outbox.join_thread()
    os._exit(1)


def rank_main(rank, world, device_index, form, args, inbox, outbox):
    try:
        trainer, device = open_trainer(rank, world, device_index, form, args, inbox, outbox)
        before = checksums(trainer, device)
        steps = take_steps(trainer, device, rank, args, 0, args.steps, form.get("backwards"))
        outbox.put(("done", rank, {"before": before, "after": checksums(trainer, device), "steps": steps}))
        inbox.get()  # every rank has reported: leave the group together
        trainer.close()
    except BaseException as e:
        leave(outbox, rank, e)


def run_group(ctx, target, devices, payload, args):
    """One process per device running `target(rank, world, device, *payload, args, inbox, outbox)`: ({rank: result}, [errors])."""
    world = len(devices)
    outbox, inboxes = ctx.Queue(), [ctx.Queue() for _ in devices]
    procs = [ctx.Process(target=target, args=(rank, world, devices[rank], *payload, args, inboxes[rank], outbox)) for rank in range(world)]
    for p in procs:
        p.start()
    done, errors, deadline = {}, [], time.time() + args.timeout

    def take(msg):
        kind, rank, body = msg
        if kind == "id":
            for q in inboxes:
                q.put(body)
        elif kind == "done":
            done[rank] = body
        else:
            errors.append(f"rank {rank}: {body}")

    try:
        while len(done) < world and not errors:
            try:
                take(outbox.get(timeout=1.0))
            except queue.Empty:
                dead = [rank for rank, p in enumerate(procs) if p.exitcode not in (None, 0)]
                if dead:
                    errors.append(f"rank {dead[0]}: exited with code {procs[dead[0]].exitcode}")
                elif time.time() > deadline:
                    errors.append(f"no result after {args.timeout:.0f} s")
        if errors:  # the other ranks' own errors, when they have any
            time.sleep(2.0)
            while True:
                try:
                    take(outbox.get_nowait())
                except queue.Empty:
                    break
    finally:
        for q in inboxes:
            q.put(None)
        for p in procs:
            p.join(timeout=5.0 if errors else 120.0)
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join()
    return done, errors


def differing(a, b):
    return [x[0] for x, y in zip(a, b) if x != y]


def main():
    args = parse()
    devices = [int(d) for d in args.devices.split(",")]
    names = [f for f in args.forms.split(",") if f]
    for f in names:
        if f not in FORMS:
            sys.exit(f"unknown form {f!r}; of: {', '.join(FORMS)}")
    if len(devices) < 2:
        sys.exit("data-parallel needs two devices at least")
    ctx = multiprocessing.get_context("spawn")
    print(f"data-parallel check: {len(devices)} ranks on devices {devices}, {args.batch} samples per rank, {args.steps} steps, adamw {args.adamw}", flush=True)
    rows, finals, failed = {}, {}, False
    for name in names:
        title, form = FORMS[name]
        t0 = time.time()
        done, errors = run_group(ctx, rank_main, devices, (form,), args)
        row = {"form": form, "errors": errors, "seconds": time.time() - t0}
        if not errors:
            first = done[0]
            row["start_differs"] = sorted({n for r in done for n in differing(first["before"], done[r]["before"])})
            row["end_differs"] = sorted({n for r in done for n in differing(first["after"], done[r]["after"])})
            row["moved"] = len(differing(first["before"], first["after"]))
            row["parameters"] = len(first["after"])
            row["steps"] = {r: done[r]["steps"] for r in sorted(done)}
            finite = all(math.isfinite(x) for r in done for s in done[r]["steps"] for x in s[:2])
            if row["start_differs"]:
                errors.append(f"the ranks start from different bits in {len(row['start_differs'])} parameters ({row['start_differs'][0]}, ...)")
            if row["end_differs"]:
                errors.append(f"the ranks end on different bits in {len(row['end_differs'])} of {row['parameters']} parameters ({row['end_differs'][0]}, ...)")
            if row["moved"] == 0:
                errors.append("no parameter moved")
            if not finite:
                errors.append("a loss or a gradient norm is not finite")
            finals[name] = first["after"]
        rows[name] = row
        if errors:
            failed = True
            print(f"  FAIL  {title}: " + "; ".join(errors), flush=True)
        else:
            losses = ", ".join(f"{s[0]:.4f}" for s in row["steps"][0])
            norms = ", ".join(f"{s[1]:.4f}" for s in row["steps"][0])
            print(f"  PASS  {title}: every rank holds the same parameters ({row['moved']} of {row['parameters']} moved); "
                  f"rank 0 loss {losses}; gradient norm {norms}  ({row['seconds']:.0f} s)", flush=True)
    pairs = {}
    for a, b in PAIRS:
        if a in finals and b in finals:
            d = differing(finals[a], finals[b])
            pairs[f"{a} / {b}"] = len(d)
            print(f"  {FORMS[a][0]} and {FORMS[b][0]}: " + ("the same parameters" if not d else f"{len(d)} of {len(finals[a])} parameters differ"), flush=True)
    for a, b in SAME:
        if a in finals and b in finals:
            d = differing(finals[a], finals[b])
            pairs[f"{a} / {b}"] = len(d)
            failed = failed or bool(d)
            print(f"  {'FAIL' if d else 'PASS'}  {FORMS[a][0]} and {FORMS[b][0]}: "
                  + ("the same parameters" if not d else f"{len(d)} of {len(finals[a])} parameters differ"), flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"devices": devices, "batch": args.batch, "steps": args.steps, "adamw": args.adamw, "forms": rows, "pairs": pairs}) + "\n")
    print("DATA PARALLEL CHECK " + ("FAIL" if failed else "PASS"), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
