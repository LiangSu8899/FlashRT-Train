"""A run stopped and resumed against the run that did not stop: the same bits, on one device and in a data-parallel group.

Between two steps a trainer's state is its trained parameters, the optimizer's state of each (AdamW's two moments and,
under fp32 master weights, the master copy) and the step count. The optimizer's state is addressed by parameter and
byte, the same for any group; a trainer holds all of a state, or its rank's slice of it once the optimizer is sharded
(`Trainer.state_range`), and reads or writes the bytes it holds through host memory in ranges (`Trainer.read_state`,
`Trainer.read_param_bytes`), so nothing is allocated on the device.

For each form this tool runs, in fresh processes every time,
  * the run that does not stop;
  * the same run stopped part way, every rank writing the bytes it holds to its own file, and resumed from the files;
  * a control resumed from the parameters alone with a new optimizer, which must not end where the first two do
    (else the check would not see the optimizer's state);
and, for a sharded group without clipping, the files its ranks wrote restored into a replicated group, where every rank
assembles whole states from the slices.

A form passes when every rank of the resumed run ends on the uninterrupted run's parameters, optimizer state and step
count (position-weighted integer sums over the stored bits, per parameter and state) and the control does not.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/resume_check.py \
        --checkpoint model.safetensors --dir <scratch directory> [--devices 0,1] [--forms one,sharded]

The files of one stop take the trained parameters once and the optimizer's state once: about 20 GB for the whole
model, 46 GB under fp32 master weights. They are removed after each form.
"""

import argparse
import glob
import json
import multiprocessing
import os
import shutil
import sys
import time

from data_parallel_check import CHUNK, MASK64, checksums, leave, open_trainer, run_group, take_steps

STATES = (("exp_avg", 0), ("exp_avg_sq", 1), ("master", 2))
BUFFER = 64 << 20

# name: (title, a group or one device, the trainer's form)
FORMS = {
    "one": ("one device, clipping", False, {"profile": "openpi_bf16", "max_grad_norm": 1.0}),
    "one-master": ("one device, fp32 master weights, clipping", False,
                   {"profile": "openpi_bf16", "adamw": "fused_fp32_master", "max_grad_norm": 1.0}),
    "sharded": ("group, sharded optimizer, no clipping", True, {"profile": "openpi_bf16", "max_grad_norm": 0.0, "shard_optimizer": True}),
    "sharded-clip": ("group, sharded optimizer, clipping", True, {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": True}),
    "sharded-master": ("group, sharded optimizer, fp32 master weights, no clipping", True,
                       {"profile": "openpi_bf16", "adamw": "fused_fp32_master", "max_grad_norm": 0.0, "shard_optimizer": True}),
    "replicated": ("group, replicated optimizer, clipping", True, {"profile": "openpi_bf16", "max_grad_norm": 1.0, "shard_optimizer": False}),
}
ACROSS = "sharded"  # the form whose files are also restored into a replicated group


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dir", required=True, help="scratch directory for the stopped runs' files")
    ap.add_argument("--devices", default="0,1", help="CUDA ordinals; the first is the one-device forms', all are the group's")
    ap.add_argument("--forms", default=",".join(FORMS), help="of: " + ", ".join(FORMS))
    ap.add_argument("--batch", type=int, default=2, help="samples per rank")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--stop-after", type=int, default=2, help="steps before the stop")
    ap.add_argument("--text-tokens", type=int, default=64)
    ap.add_argument("--adamw", default="foreach", choices=["foreach", "fused_bf16", "fused_fp32_master"], help="where the form does not say")
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--margin-gib", type=float, default=4.0, help="device memory left outside the engine's arena, for this tool's tensors")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds one run may take")
    ap.add_argument("--keep", action="store_true", help="leave the files in place")
    ap.add_argument("--json", default=None)
    return ap.parse_args()


def trained(trainer):
    return [p for p in trainer.params() if p.grad is not None]


def save_state(trainer, directory, rank):
    """This rank's file: the bytes it holds of every optimizer state, by parameter and byte range; rank 0 also writes
    the trained parameters, which every rank holds alike."""
    import numpy as np

    buffer = np.empty(BUFFER, dtype=np.uint8)
    pieces = []
    with open(os.path.join(directory, f"rank{rank}.bin"), "wb") as f:
        def put(kind, name, lo, hi, read):
            pieces.append([kind, name, lo, hi, f.tell()])
            for at in range(lo, hi, BUFFER):
                view = buffer[: min(BUFFER, hi - at)]
                read(view, at)
                f.write(view)

        for p in trained(trainer):
            if rank == 0:
                put("value", p.name, 0, p.nbytes, lambda view, at, p=p: trainer.read_param_bytes(p.index, view, at))
            lo, hi = trainer.state_range(p.index)
            for kind, which in STATES:
                if hi > lo and trainer.state_bytes(p.index, which):
                    put(kind, p.name, lo, hi, lambda view, at, p=p, which=which: trainer.read_state(p.index, which, view, at))
        f.flush()
        os.fsync(f.fileno())
    with open(os.path.join(directory, f"rank{rank}.json"), "w") as f:
        json.dump({"rank": rank, "optimizer_steps": trainer.optimizer_steps, "pieces": pieces}, f)


def load_state(trainer, directory, optimizer=True):
    """Into a trainer that has not stepped: the trained parameters and the bytes it holds of every optimizer state,
    from whichever ranks' files have them (the saving group may have shared the state differently), and the step count.
    `optimizer=False`: the parameters alone, under a new optimizer."""
    import numpy as np

    indexes = [json.load(open(path)) for path in sorted(glob.glob(os.path.join(directory, "rank*.json")))]
    if not indexes or len({i["optimizer_steps"] for i in indexes}) != 1:
        raise ValueError(f"{directory}: no state, or ranks stopped at different steps")
    pieces, files = {}, {}
    for index in indexes:
        files[index["rank"]] = open(os.path.join(directory, f"rank{index['rank']}.bin"), "rb")
        for kind, name, lo, hi, offset in index["pieces"]:
            pieces.setdefault((kind, name), []).append((lo, hi, index["rank"], offset))
    buffer = np.empty(BUFFER, dtype=np.uint8)

    def get(kind, name, lo, hi, write):
        at = lo
        for plo, phi, rank, offset in sorted(pieces.get((kind, name), ())):
            if plo > at or at >= hi:
                break
            end = min(hi, phi)
            if end <= at:
                continue
            f = files[rank]
            f.seek(offset + at - plo)
            while at < end:
                view = buffer[: min(BUFFER, end - at)]
                if f.readinto(view) != len(view):
                    raise ValueError(f"{directory}: rank {rank}'s file is truncated")
                write(view, at)
                at += len(view)
        if at < hi:
            raise ValueError(f"{directory}: bytes {at} to {hi} of {name}'s {kind} are in no rank's file")

    try:
        for p in trained(trainer):
            get("value", p.name, 0, p.nbytes, lambda view, at, p=p: trainer.write_param_bytes(p.index, view, at))
        if not optimizer:
            trainer.reset_optimizer_state()
            return
        for p in trained(trainer):
            lo, hi = trainer.state_range(p.index)
            for kind, which in STATES:
                if hi > lo and trainer.state_bytes(p.index, which):
                    get(kind, p.name, lo, hi, lambda view, at, p=p, which=which: trainer.write_state(p.index, which, view, at))
        trainer.optimizer_steps = indexes[0]["optimizer_steps"]
    finally:
        for f in files.values():
            f.close()


def state_sums(trainer, device):
    """Per trained parameter and state, two wrapping integer sums over the bytes this trainer holds, every byte weighted
    by its position in the state, and whether the trainer holds every state whole. The sums of a sharded group's ranks
    add up to the whole state's."""
    import torch

    chunk = torch.empty(4 * CHUNK, dtype=torch.uint8, device=device)
    sums, whole = {}, True
    for p in trained(trainer):
        lo, hi = trainer.state_range(p.index)
        for kind, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if not nbytes:
                continue
            whole = whole and (lo, hi) == (0, nbytes)
            plain = weighted = 0
            for at in range(lo, hi, chunk.numel()):
                view = chunk[: min(chunk.numel(), hi - at)]
                trainer.read_state(p.index, which, view, at)
                v = view.to(torch.int64)
                w = torch.arange(at, at + v.numel(), dtype=torch.int64, device=device) % 65521 + 1
                plain += int(v.sum())
                weighted += int((v * w).sum())
            sums[f"{p.name}/{kind}"] = (plain & MASK64, weighted & MASK64)
    return sums, whole


def rank_main(rank, world, device_index, form, plan, args, inbox, outbox):
    try:
        trainer, device = open_trainer(rank, world, device_index, form, args, inbox, outbox)
        if plan["load"]:
            load_state(trainer, plan["load"], optimizer=plan["optimizer"])
        steps = take_steps(trainer, device, rank, args, plan["first"], plan["last"])
        if plan["save"]:
            save_state(trainer, plan["save"], rank)
        sums, whole = state_sums(trainer, device)
        outbox.put(("done", rank, {"params": checksums(trainer, device), "states": sums, "whole": whole,
                                   "optimizer_steps": trainer.optimizer_steps, "steps": steps}))
        inbox.get()  # every rank has reported: leave the group together
        trainer.close()
    except BaseException as e:
        leave(outbox, rank, e)


def group_state(done):
    """The group's optimizer state as sums over whole states: a rank's own where the ranks hold them whole, the ranks'
    sums added where they hold slices."""
    if done[0]["whole"]:
        return done[0]["states"]
    return {key: tuple(sum(done[r]["states"][key][i] for r in done) & MASK64 for i in range(2)) for key in done[0]["states"]}


def same_end(a, b):
    """What differs between two runs' ends, rank by rank: a list of words, empty when nothing does."""
    out = []
    for rank in sorted(a):
        n = sum(x != y for x, y in zip(a[rank]["params"], b[rank]["params"]))
        if n:
            out.append(f"rank {rank}: {n} of {len(a[rank]['params'])} parameters differ")
        n = sum(a[rank]["states"][k] != b[rank]["states"].get(k) for k in a[rank]["states"])
        if n or a[rank]["states"].keys() != b[rank]["states"].keys():
            out.append(f"rank {rank}: {n} of {len(a[rank]['states'])} optimizer states differ")
        if a[rank]["optimizer_steps"] != b[rank]["optimizer_steps"]:
            out.append(f"rank {rank}: step count {b[rank]['optimizer_steps']} against {a[rank]['optimizer_steps']}")
    return out


def main():
    args = parse()
    devices = [int(d) for d in args.devices.split(",")]
    names = [f for f in args.forms.split(",") if f]
    for f in names:
        if f not in FORMS:
            sys.exit(f"unknown form {f!r}; of: {', '.join(FORMS)}")
    if not 0 < args.stop_after < args.steps:
        sys.exit("--stop-after must leave steps on both sides of the stop")
    ctx = multiprocessing.get_context("spawn")
    print(f"resume check: {args.steps} steps, stopped after {args.stop_after}; {args.batch} samples per rank; devices {devices}", flush=True)
    rows, failed = {}, False
    for name in names:
        title, group, form = FORMS[name]
        if group and len(devices) < 2:
            print(f"  SKIP  {title}: one device given", flush=True)
            continue
        ranks = devices if group else devices[:1]
        directory = os.path.join(args.dir, name)
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory)
        t0 = time.time()
        problems, readings = [], []

        def run(what, plan, run_form=form):
            done, errors = run_group(ctx, rank_main, ranks, (run_form, plan), args)
            problems.extend(f"{what}: {e}" for e in errors)
            return None if errors else done

        whole = {"first": 0, "last": args.steps, "load": None, "save": None, "optimizer": True}
        full = run("the run that does not stop", whole)
        part = full and run("the run to the stop", {**whole, "last": args.stop_after, "save": directory})
        rest = {**whole, "first": args.stop_after, "load": directory}
        resumed = part and run("the resumed run", rest)
        control = resumed and run("the control", {**rest, "optimizer": False})
        if resumed:
            problems.extend(f"the resumed run, {d}" for d in same_end(full, resumed))
        if control and not same_end(full, control):
            problems.append("the control, resumed under a new optimizer, ends where the uninterrupted run does")
        if control and group and name == ACROSS and not problems:
            across = run("the replicated group resumed from the sharded group's files", rest, {**form, "shard_optimizer": False})
            if across:
                same = (all(across[r]["params"] == full[0]["params"] for r in across) and all(across[r]["whole"] for r in across)
                        and all(across[r]["states"] == group_state(full) for r in across))
                readings.append("a replicated group resumed from these files ends on the same parameters and whole states"
                                if same else "a replicated group resumed from these files ends on other bits")
        if not args.keep:
            shutil.rmtree(directory, ignore_errors=True)
        rows[name] = {"form": form, "ranks": len(ranks), "problems": problems, "readings": readings, "seconds": time.time() - t0}
        if problems:
            failed = True
            print(f"  FAIL  {title}: " + "; ".join(problems), flush=True)
        else:
            states = len(full[0]["states"])
            print(f"  PASS  {title}: the resumed run ends on the uninterrupted run's bits on every rank ({len(full[0]['params'])} parameters, "
                  f"{states} optimizer states, step count {full[0]['optimizer_steps']}); the control does not"
                  + "".join(f"; {r}" for r in readings) + f"  ({rows[name]['seconds']:.0f} s)", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"devices": devices, "batch": args.batch, "steps": args.steps, "stop_after": args.stop_after, "forms": rows}) + "\n")
    print("RESUME CHECK " + ("FAIL" if failed else "PASS"), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
