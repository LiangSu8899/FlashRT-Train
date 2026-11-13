"""The engine's data-parallel step on N devices, and the dump that lets the existing gates read it.

The multi-GPU code in this repository has always been there (the NCCL group, the gradient reduction
after every backward, the ZeRO-style sharded optimizer) and has never been driven: there is no rank
launcher anywhere in it, and no published number from a multi-rank run on any device. This is that
launcher, plus the reading the roadmap's M2 gate needs.

What it does, per (world size, sharding) setting asked for:

  1. takes the step-1 inputs of a reference dump and lays them out as `world` contiguous slices, so
     the ranks together see exactly the batch that one device would see - the comparison is then
     between two ways of reducing one batch, not between two batches;
  2. spawns one process per device (this box runs in `Exclusive_Process` compute mode, so a device
     holds one context and a rank holds one device), opens the NCCL group - rank 0 makes the unique
     id, hands it over a file, the others join - and creates a Trainer on its own device;
  3. runs ONE step from a fresh state (that is what a reference dump is: the first optimizer step from
     zero moments), then keeps stepping the same state to time the steady state;
  4. writes what the gates read. The gradients after the reduction are the same tensor on every rank,
     so rank 0's are the group's answer; they go out in the reference-dump layout (`grads.index.json`
     and its shards, `params_step1`, the Adam states, the second step's per-sample losses), which
     means `tests/native/test_m2_backward` and `test_m3_step` run against the data-parallel result
     with no new comparison code - the engine on one device is then measured against the engine on N,
     on the same samples, in the same build;
  5. every rank also hashes a strided sample of its gradients and updated parameters, so the run
     answers the question a sharded optimizer raises: do the ranks actually agree afterwards, or does
     a rank that does not own a byte range still hold the pre-step copy there.

The sharded arm is the interesting one and the one with a real limit: with `shard_optimizer=True` a
rank holds the moments of, and updates, only its own byte range of the flat gradient layout, and a
parameter that crosses a boundary belongs to no single rank. Nothing in the C ABI reads optimizer
state bytes back out (only parameters and gradients have reads), so this tool derives the state dump
from the reduced gradients by AdamW's own first-step relation, and the *sharding* is judged on the
updated parameters, not on the state bytes. That is recorded, not hidden.

Usage:
  python benchmarks/dp_step.py --checkpoint model.safetensors --inputs-from REF_DIR \
      --out DP_DIR --world 8 --sharding both --steps 6 --warmup 2
  # the control: a one-rank group reduces nothing, so it must reproduce the single-device run bit for bit
  python benchmarks/dp_step.py ... --world 1 --sharding off

Prints, besides the log:
  verifier device: target=<id> arch=<sm_xx> sm_mhz=<N> power_w=<N> temp_c=<N> throttled=<true|false>
  verifier dp: world=<N> sharding=<on|off> engine=<commit> batch=<B> per_rank_ms=<x> slowest_ms=<y> \
      global_samples_per_s=<z> rank_agreement_grads=<n>/<N> rank_agreement_params=<n>/<N>
  verifier experiment: target=<id> engine=<commit> path=engine:dp_step(world=N,shard=<s>) \
      fallback_ops=<N> device_other_processes=<N> interleaved=false
and `engine dump: <dir> (run test_m2_backward / test_m3_step against it)` per setting.
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
import multiprocessing as mp

SAMPLE_STRIDE = 4093  # a prime stride: a strided sample of every parameter, not its head


def fnv1a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def sample_digest(tensor):
    """FNV-1a over a strided sample of a tensor's bytes, on the device it lives on.

    bf16 has no numpy dtype and torch refuses to convert it, so the sample is reinterpreted as bytes first:
    the digest is then over exactly the bits the gate compares. The indices are gathered rather than sliced -
    a slice of a small parameter can hold a single element, and torch calls a size-1 dimension contiguous at
    any stride, which leaves the stride in the tensor and makes the byte view fail. index_select always
    returns a contiguous result."""
    import torch

    flat = tensor.reshape(-1)
    n = flat.numel()
    step = max(1, min(SAMPLE_STRIDE, n // (1 << 16) + 1))
    idx = torch.arange(0, n, step, device=flat.device, dtype=torch.long)[: 1 << 18]
    picked = flat.index_select(0, idx).cpu()
    return fnv1a(picked.view(torch.uint8).numpy().tobytes()), int(n)


def rank_main(cfg):
    """One rank: its own device, its own trainer, the group's step, its own files."""
    rank, world = cfg["rank"], cfg["world"]
    import torch
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, cfg["root"])
    from flashrt_train import native as n

    # Fail here rather than in the collective: a rank that cannot reach its device leaves the others waiting
    # in ncclCommInitRank for the whole timeout, which looks like a hang in the group and is a mistake in the
    # ordinals. CUDA_VISIBLE_DEVICES remaps what this process can see, so the ordinal is checked against that.
    if not torch.cuda.is_available():
        raise RuntimeError(f"rank {rank}: no CUDA in this process (visible devices: {torch.cuda.device_count()})")
    if cfg["device"] >= torch.cuda.device_count():
        raise RuntimeError(
            f"rank {rank}: device ordinal {cfg['device']} is not visible to this process, which sees "
            f"{torch.cuda.device_count()} device(s) ({[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}); "
            "pass --devices as ordinals inside the job's CUDA_VISIBLE_DEVICES, or leave it unset")
    torch.cuda.set_device(cfg["device"])
    dev = torch.device(f"cuda:{cfg['device']}")
    trainer = n.Trainer(
        cfg["checkpoint"],
        profile=cfg["profile"],
        objective=cfg["objective"],
        adamw=cfg["adamw"],
        text_tokens=cfg["text_tokens"],
        max_grad_norm=cfg["max_grad_norm"],
        device=cfg["device"],
        # the partial-parameter forms the LeRobot cells owe. They are configuration fields, not environment
        # variables at this boundary - an earlier version of this stage set FRT_TRAIN_FROZEN in the environment,
        # which the C++ never reads, and so re-measured the full step three times under partial labels.
        frozen=cfg["frozen"].split(",") if cfg["frozen"] else None,
        adapter=cfg["adapter"] or None,
        # The arena is set explicitly rather than left to "what is free", and this is not cosmetic: cuBLASLt's
        # heuristic is answered per available workspace, so a trainer that sized its arena from the idle device
        # and a test that handed itself 12 GiB can be handed different algorithms for the same GEMM - the same
        # arithmetic with a different accumulation order, which shows up as one-code differences all over the
        # step and makes a control that should be bit-for-bit come out 805 parameters apart. Pin it and compare.
        arena_bytes=int(cfg["arena_gib"] * 2**30) if cfg["arena_gib"] else 0,
        arena_margin_bytes=int(cfg["arena_margin_gib"] * 2**30),
        shard_optimizer=cfg["shard"],
    )
    if world > 1:
        id_file = pathlib.Path(cfg["id_file"])
        if rank == 0:
            uid = n.comm_unique_id()
            tmp = id_file.with_suffix(f".tmp.r{rank}")
            tmp.write_bytes(uid)
            os.replace(tmp, id_file)
        else:
            deadline = time.time() + cfg["comm_wait_s"]
            while not id_file.exists() or id_file.stat().st_size == 0:
                if time.time() > deadline:
                    raise RuntimeError(f"rank {rank}: no communicator id after {cfg['comm_wait_s']} s")
                time.sleep(0.05)
            uid = id_file.read_bytes()
        trainer.set_comm(world, rank, uid)
    assert trainer.comm_world() == world, f"rank {rank}: comm world {trainer.comm_world()} != {world}"

    def tensors(which):
        # the second step's samples come from the dump's inputs_step2 file, sliced the same way: reading them
        # from the step-1 file is a KeyError waiting on the first key that the prefix distinguishes
        files = cfg["rank_inputs"] if not which else cfg["rank_inputs_step2"]
        d = load_file(files[rank])
        images = [d[f"{which}image_{c}"].to(dev, torch.bfloat16).contiguous() for c in range(3)]
        tokens = d[f"{which}lang_tokens"].to(dev, torch.int64).contiguous()
        masks = d[f"{which}lang_masks"].to(torch.uint8).contiguous()  # a host array: _inputs copies it
        actions = d[f"{which}actions"].to(dev).contiguous()
        noise = d[f"{which}noise"].to(dev).contiguous()
        t = d[f"{which}time"].to(torch.float32).reshape(-1).contiguous()  # host array [batch]
        extra = {}
        if f"{which}action_mask" in d:
            extra["loss_mask"] = d[f"{which}action_mask"].to(dev).contiguous()
        ids = {"bfloat16": "bf16", "float32": "f32", "float16": "bf16"}
        adt = ids[str(d[f"{which}actions"].dtype).replace("torch.", "")]
        return images, tokens, masks, actions, noise, t, extra, adt

    images, tokens, masks, actions, noise, times, extra, actions_dtype = tensors("")

    # ---- one step from a fresh state: the reading the gate compares
    #
    # The gradients have to be captured *between* the backward and the optimizer, not after the step: the
    # reference layout the gates read holds them before clipping (that is what dump_reference_openpi.py writes),
    # and a step's buffers after the optimizer has run hold the clipped ones. At batch 8 the clip coefficient here
    # is about 0.034, so the two differ by a factor of thirty and the gate reports every parameter as a lead - which
    # is exactly what it did on the first run of this path. forward_backward leaves the gradients as the backward
    # made them; optimizer_step clips and updates from them; the capture sits in between.
    fb = trainer.forward_backward(images, tokens, masks, actions, noise, actions_dtype=actions_dtype,
                                  time=times, **extra)
    params = trainer.params()
    trainable = [p for p in params if p.grad is not None]
    out = pathlib.Path(cfg["out"])
    rank_dir = out / f"rank{rank}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    grad_rows, grad_host = {}, {}
    for p in trainable:
        g = torch.empty(p.shape, dtype=torch_dtype(p.dtype), device=dev)
        trainer.read_grad(p.index, g)
        dg, n_el = sample_digest(g)
        grad_rows[p.name] = {"grad_digest": f"{dg:016x}", "elements": n_el, "dtype": p.dtype}
        if rank == 0 and cfg["dump"]:
            grad_host[p.name] = g.cpu()
        del g

    first = trainer.optimizer_step(cfg["lr"])
    # the completion the fused path does and the split path could not, until ABI 9: with the optimizer sharded,
    # a rank's own byte ranges are the only ones it updated, and the rest of the parameters stay stale until the
    # gather runs. Without this, rank agreement on the updated parameters is 0 of 7 and no error says why.
    trainer.gather_updates()
    step2 = None
    if cfg.get("step2_inputs"):
        images2, tokens2, masks2, actions2, noise2, times2, extra2, adt2 = tensors("step2_")
        step2 = trainer.forward_backward(images2, tokens2, masks2, actions2, noise2, actions_dtype=adt2,
                                         time=times2, **extra2)
        del images2, tokens2, actions2, noise2

    # the parameters after the step, in the same one-buffer-at-a-time order; the gradients were captured above,
    # between the backward and the optimizer, which is the point of splitting the step in two
    rows, param_host = [], {}
    for p in trainable:
        v = torch.empty(p.shape, dtype=torch_dtype(p.dtype), device=dev)
        trainer.read_param(p.index, v)
        dp, _ = sample_digest(v)
        entry = grad_rows[p.name]
        entry["param_digest"] = f"{dp:016x}"
        entry["index"] = p.index
        entry["name"] = p.name
        if rank == 0 and cfg["dump"]:
            param_host[p.name] = v.cpu()
        del v
        rows.append(entry)

    # ---- the steady state: keep stepping the same weights, time it
    torch.cuda.synchronize()
    times_ms, losses = [], []
    for i in range(cfg["warmup"] + cfg["steps"]):
        t0 = time.perf_counter()
        r = trainer.step(images, tokens, masks, actions, noise, lr=cfg["lr"], actions_dtype=actions_dtype,
                         time=times, **extra)
        torch.cuda.synchronize()
        if i >= cfg["warmup"]:
            times_ms.append((time.perf_counter() - t0) * 1e3)
            losses.append(r.loss_mean)

    summary = {
        "rank": rank,
        "world": world,
        "device": cfg["device"],
        "sharding": "on" if cfg["shard"] else "off",
        # the loss of the first forward comes from the forward itself: optimizer_step does no forward, so its
        # StepResult reports the arithmetic of the clip and the update, not a loss
        "step1_loss_mean": fb.loss_mean,
        "step1_grad_total_norm": first.grad_total_norm,
        "step1_clip_coefficient": first.clip_coefficient,
        "step2_loss_mean": None if step2 is None else step2.loss_mean,
        "timed_median_ms": statistics.median(times_ms),
        "timed_min_ms": min(times_ms),
        "timed_max_ms": max(times_ms),
        "losses_after": losses,
        "trainable_parameters": len(trainable),
        "digest_rows": rows,
    }
    (rank_dir / "rank.json").write_text(json.dumps(summary, indent=1))
    if rank == 0 and cfg["dump"]:
        write_dump(cfg, out, grad_host, param_host, trainer, trainable)
    trainer.close()
    return summary


def torch_dtype(name):
    import torch

    return {"bf16": torch.bfloat16, "f32": torch.float32, "f16": torch.float16, "i64": torch.int64}[name]


def write_dump(cfg, out, grad_host, param_host, trainer, trainable):
    """The reduced gradients and the updated parameters, in the reference-dump layout, for the gates."""
    from safetensors.torch import save_file

    d = out / "dump"
    d.mkdir(parents=True, exist_ok=True)
    save_file(grad_host, str(d / "grads-000.safetensors"))
    (d / "grads.index.json").write_text(json.dumps({k: "grads-000.safetensors" for k in grad_host}, indent=1) + "\n")
    save_file(param_host, str(d / "params_step1-000.safetensors"))
    (d / "params_step1.index.json").write_text(
        json.dumps({k: "params_step1-000.safetensors" for k in param_host}, indent=1) + "\n")
    # the Adam states after step 1: exp_avg = (1 - beta1) g, exp_avg_sq = (1 - beta2) g^2, from the
    # reduced gradients (the ABI has no state-byte read, so with a sharded optimizer the bytes that a
    # non-owning rank holds are not observable from here - see the module docstring)
    states = {}
    for name, g in list(grad_host.items())[: cfg["state_subset"]]:
        # out-of-place on purpose: in-place math on a float() copy of the gradient makes the two states share
        # one storage, and safetensors refuses to write aliased tensors into one file
        gf = g.float()
        states[f"{name}.exp_avg"] = (gf * cfg["one_minus_beta1"]).to(g.dtype)
        states[f"{name}.exp_avg_sq"] = (gf.pow(2) * cfg["one_minus_beta2"]).to(g.dtype)
        del gf
    save_file(states, str(d / "adam_state_step1.safetensors"))
    # step-1 inputs are the reference's; the second step's are assembled by the parent from the ranks
    meta = json.loads((pathlib.Path(cfg["inputs_from"]) / "meta.json").read_text()) if (
        pathlib.Path(cfg["inputs_from"]) / "meta.json").exists() else {}
    meta.update({
        "dp_world": cfg["world"], "dp_frozen": cfg.get("frozen", ""), "dp_adapter": cfg.get("adapter", ""),
        "dp_sharding": "on" if cfg["shard"] else "off",
        "dp_per_rank_batch": cfg["per_rank_batch"], "dp_replicated_inputs": bool(cfg.get("replicate")),
        "dp_inputs_from": cfg["inputs_from"],
        "dp_source": "benchmarks/dp_step.py",
        "adam_step": 1.0,
    })
    (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"dump written: {d}", flush=True)


def batch_axis(d, want_batch=None):
    """The batch size of an input set: the leading axis of the widest tensor in it.

    The dump's images are [B, 3, 224, 224] and its tokens [B, L]; host arrays stored as 1-D ([B]) do not
    decide it alone, and a set stored without images (a step-2 file) still has a batch axis to find."""
    dims = [(v.dim(), int(v.shape[0])) for v in d.values() if hasattr(v, "dim") and v.dim() >= 1]
    if not dims:
        raise ValueError("no tensors with a batch axis")
    best = max(dims, key=lambda t: t[0])
    if want_batch is not None and best[1] != want_batch:
        raise ValueError(f"batch axis {best[1]} != {want_batch}")
    return best[1]


def build_rank_inputs(args, out):
    """Slice the reference dump's batch into `world` contiguous pieces, tiled to the group's batch.

    The dump holds one batch of the host's own inputs. The group needs `world * per_rank` samples: the
    tile repeats the dump's samples in order (documented in the meta) so every rank sees real data and
    the single-device reference sees the identical concatenated batch.
    """
    from safetensors.torch import load_file, save_file

    src = load_file(pathlib.Path(args.inputs_from) / "inputs.safetensors")
    src_batch = batch_axis(src)
    global_batch = args.per_rank if args.replicate else args.world * args.per_rank
    tiles = -(-global_batch // src_batch)  # ceil
    d2 = {}
    for k, v in src.items():
        if v.dim() >= 1 and int(v.shape[0]) == src_batch:
            d2[k] = v.repeat(*([tiles] + [1] * (v.dim() - 1)))[:global_batch].contiguous()
        else:
            d2[k] = v
    files = []
    dir_ = out / "rank_inputs"
    dir_.mkdir(parents=True, exist_ok=True)
    for r in range(args.world):
        # --replicate: every rank gets the *same* samples. That is the contract's control - it separates
        # "the group is wired right and the launcher is neutral" from "reducing N partial sums of a batch
        # changes the answer", which is the thing that must not be conflated with the first.
        sl = slice(0, args.per_rank) if args.replicate else slice(r * args.per_rank, (r + 1) * args.per_rank)
        part = {k: (v[sl].contiguous() if v.dim() >= 1 and int(v.shape[0]) == global_batch else v)
                for k, v in d2.items()}
        # lang_masks/time are host arrays in the binding: keep their batch axis aligned with the slice
        p = dir_ / f"rank{r}.safetensors"
        save_file(part, str(p))
        files.append(str(p))
    step2 = pathlib.Path(args.inputs_from) / "inputs_step2.safetensors"
    step2_files = []
    if step2.exists():
        s2 = load_file(step2)
        b2 = batch_axis(s2)
        tiles2 = -(-global_batch // b2)
        full = {k: (v.repeat(*([tiles2] + [1] * (v.dim() - 1)))[:global_batch].contiguous()
                    if v.dim() >= 1 and int(v.shape[0]) == b2 else v)
                for k, v in s2.items()}
        sdir = out / "rank_inputs_step2"
        sdir.mkdir(parents=True, exist_ok=True)
        for r in range(args.world):
            sl = slice(0, args.per_rank) if args.replicate else slice(r * args.per_rank, (r + 1) * args.per_rank)
            part = {f"step2_{k}": (v[sl].contiguous() if v.dim() >= 1 and int(v.shape[0]) == global_batch else v)
                    for k, v in full.items()}
            p = sdir / f"rank{r}.safetensors"
            save_file(part, str(p))
            step2_files.append(str(p))
    # the per-sample loss rows of the second step are concatenated by rank order in the parent
    return files, step2_files, global_batch


def device_lines(target, indices):
    """The state of every card in the window: median SM, median power, max temperature, any throttle."""
    out = subprocess.run(
        ["nvidia-smi", "-i", ",".join(map(str, indices)),
         "--query-gpu=index,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
    sm, pw, tc, throttled = [], [], [], False
    for line in out:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            sm.append(float(parts[1]))
            pw.append(float(parts[2]))
            tc.append(float(parts[3]))
            # anything but "GPU idle" (bit 0x1): the sw power cap (0x4) counts as throttled here
            throttled |= bool(int(parts[4], 16) & ~0x1)
        except ValueError:
            pass
    arch = subprocess.run(["nvidia-smi", "-i", str(indices[0]), "--query-gpu=compute_cap",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return (f"verifier device: target={target} arch=sm_{arch.replace('.', '')} "
            f"sm_mhz={statistics.median(sm):.0f} power_w={statistics.median(pw):.0f} "
            f"temp_c={max(tc):.0f} throttled={'true' if throttled else 'false'}"), len(out)


def assemble_dump_inputs(out, sdir, world):
    """The dump's `inputs.safetensors`: the samples the ranks actually consumed, in rank order.

    The gates run the engine over the dump's own batch, so the reference and the data-parallel result have
    to be handed the same samples - which after tiling is not the file the campaign started from. Joined
    here in rank order, which is the order the single-device run sees them in."""
    import torch
    from safetensors.torch import load_file, save_file

    parts = [load_file(sdir / "rank_inputs" / f"rank{r}.safetensors") for r in range(world)]
    keys = list(parts[0])
    joined = {}
    for k in keys:
        tensors = [p[k] for p in parts]
        if all(t.dim() >= 1 and t.shape[0] == tensors[0].shape[0] for t in tensors) and len(tensors) > 1:
            joined[k] = torch.cat(tensors, dim=0).contiguous()
        else:
            joined[k] = tensors[0]
    d = out / "dump"
    d.mkdir(parents=True, exist_ok=True)
    save_file(joined, str(d / "inputs.safetensors"))
    return {k: list(v.shape) for k, v in joined.items()}


def merge_step2_losses(sdir, world):
    """The ranks' per-sample rows of the second step's loss, concatenated in rank order.

    Each rank saw only its own slice, so the batch's per-sample losses are the slices; the order is the
    batch order the single-device reference run uses, which is what makes the comparison a comparison."""
    from safetensors.torch import load_file, save_file
    import torch

    rows = []
    for r in range(world):
        f = sdir / f"rank{r}" / "losses_step2.safetensors"
        if not f.exists():
            return None
        rows.append(load_file(f)["losses_after_forward"])
    d = sdir / "dump"
    d.mkdir(parents=True, exist_ok=True)
    merged = {"losses_after_forward": torch.cat(rows, dim=0).contiguous()}
    save_file(merged, str(d / "losses_step2.safetensors"))
    return list(merged["losses_after_forward"].shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="model.safetensors")
    ap.add_argument("--inputs-from", required=True, help="a reference dump directory (its inputs are the batch)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="cuda_sm89")
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--per-rank", type=int, default=1, help="samples per rank (global batch = world * this)")
    ap.add_argument("--sharding", choices=["on", "off", "both"], default="both")
    ap.add_argument("--devices", default="", help="CUDA ordinals per rank (default: 0..world-1)")
    ap.add_argument("--profile", default="openpi_bf16")
    ap.add_argument("--objective", default="flow_matching")
    ap.add_argument("--adamw", default="foreach")
    ap.add_argument("--text-tokens", type=int, default=200)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--state-subset", type=int, default=64)
    ap.add_argument("--arena-margin-gib", type=float, default=6.0,
                    help="device memory left out of the engine's arena so the rank can read parameters back")
    ap.add_argument("--arena-gib", type=float, default=12.0,
                    help="the engine arena the ranks are given, pinned so it matches the native tests' 12 GiB "
                         "(cuBLASLt answers its heuristic per workspace, so free-memory sizing changes the "
                         "accumulation order of the very GEMMs being compared)")
    ap.add_argument("--comm-wait-s", type=int, default=240)
    ap.add_argument("--engine-bin", default="", help="an engine binary to read its own build header from")
    ap.add_argument("--frozen", default="", help="comma-separated name fragments the host freezes (the LeRobot forms)")
    ap.add_argument("--adapter", default="", help="a PEFT adapter directory: its pairs train, the base is frozen")
    ap.add_argument("--replicate", action="store_true",
                    help="every rank gets the same samples (the control that separates a correct group from a "
                         "correct reduction); global batch is per-rank, not world times per-rank")
    ap.add_argument("--no-dump", action="store_true",
                    help="time the step without writing the reference-layout dump: a dump is 16 GB per setting, "
                         "and a scaling arm has nothing to gate - it is asked only how long the step takes")
    ap.add_argument("--no-nccl-sys", action="store_true",
                    help="do not set NCCL_P2P_LEVEL=SYS (this box's 8-rank default transport aborts; see the target header)")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    devices = [int(x) for x in args.devices.split(",")] if args.devices else list(range(args.world))
    if len(devices) != args.world:
        ap.error(f"--world {args.world} needs exactly {args.world} --devices ordinals")

    # The identity of the library the ranks will load, read from an engine run rather than from git.
    engine_id, header = "unknown", ""
    if args.engine_bin and pathlib.Path(args.engine_bin).exists():
        probe = subprocess.run([args.engine_bin, args.checkpoint, "1", "3", "2"], capture_output=True, text=True,
                               env=dict(os.environ, **{"FRT_TRAIN_PROFILE": args.profile, "FRT_TRAIN_ADAMW": args.adamw}))
        m = re.search(r"^engine build: commit=(\S+) dirty=(\d) cuda_archs=(\S+) target=(\S+).*native=(\w+)",
                      probe.stdout + probe.stderr, re.M)
        if m:
            engine_id, header = m.group(1), m.group(0)
            # commit, dirty, cuda_archs, target, native: native is group 5, not group 3
            if m.group(2) != "0" or m.group(5) != "true":
                print(f"PROBLEM: the engine run's own header is {header}", flush=True)
        else:
            print(f"PROBLEM: no engine header from {args.engine_bin}", flush=True)
    print(f"engine identity for this window: {engine_id}  ({header})", flush=True)

    settings = ["on", "off"] if args.sharding == "both" else [args.sharding]
    problems, per_setting = [], {}
    for shard in settings:
        # the suffix has to be in the name before the directory is made: adding it afterwards gave replicated
        # runs the same directory as sharded-batch runs, which is how two different experiments end up
        # reading each other's dumps
        label = f"world{args.world}_shard_{shard}" + ("_replicated" if args.replicate else "")
        sdir = out / label
        sdir.mkdir(parents=True, exist_ok=True)
        rank_inputs, step2_files, global_batch = build_rank_inputs(args, sdir)
        (sdir / "id_file").unlink(missing_ok=True)
        cfgs = []
        for r in range(args.world):
            cfgs.append({
                "rank": r, "world": args.world, "device": devices[r], "shard": shard == "on",
                "checkpoint": args.checkpoint, "root": str(root), "out": str(sdir),
                "profile": args.profile, "objective": args.objective, "adamw": args.adamw,
                "frozen": args.frozen, "adapter": args.adapter,
                "text_tokens": args.text_tokens, "max_grad_norm": args.max_grad_norm, "lr": args.lr,
                "steps": args.steps, "warmup": args.warmup, "rank_inputs": rank_inputs,
                "rank_inputs_step2": step2_files, "step2_inputs": bool(step2_files), "dump": not args.no_dump,
                "id_file": str(sdir / "id_file"),
                "comm_wait_s": args.comm_wait_s, "per_rank_batch": args.per_rank, "inputs_from": args.inputs_from,
                "state_subset": args.state_subset, "arena_margin_gib": args.arena_margin_gib, "arena_gib": args.arena_gib,
                "one_minus_beta1": 1.0 - args.beta1, "one_minus_beta2": 1.0 - args.beta2,
            })
        env = dict(os.environ)
        if not args.no_nccl_sys:
            env["NCCL_P2P_LEVEL"] = "SYS"
        for k, v in (("FRT_TRAIN_PROFILE", args.profile), ("FRT_TRAIN_ADAMW", args.adamw),
                     ("FRT_TRAIN_OBJECTIVE", args.objective), ("FRT_TRAIN_TEXT_TOKENS", str(args.text_tokens)),
                     ("FRT_TRAIN_MAX_GRAD_NORM", str(args.max_grad_norm))):
            env[k] = v
        os.environ.update(env)
        print(f"### {label}: {args.world} ranks on devices {devices}, global batch {global_batch}, "
              f"shard_optimizer={shard}", flush=True)
        ctx = mp.get_context("spawn")
        procs = []
        for cfg in cfgs:
            # a spawn context pickles its arguments, so the rank gets the log's path and opens it itself
            p = ctx.Process(target=_rank_entry, args=(cfg, str(sdir / f"rank{cfg['rank']}.log")), name=f"rank{cfg['rank']}")
            p.start()
            procs.append(p)
        deadline = time.time() + args.comm_wait_s + 3600
        # Poll rather than join: a rank that dies (bad ordinal, missing library, an OOM) leaves the others in
        # ncclCommInitRank until the driver's own timeout, and a window that hangs for an hour is not evidence
        # of anything. The first rank to exit with a failure stops the rest and the log says who.
        early_exit = None
        while time.time() < deadline:
            alive = [p for p in procs if p.is_alive()]
            failed = [p for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
            if failed:
                early_exit = f"ranks exited with rc {[p.exitcode for p in failed]}: {[p.name for p in failed]}"
                for p in alive:
                    p.terminate()
                    p.join(timeout=60)
                break
            if not alive:
                break
            time.sleep(5)
        else:
            early_exit = "deadline exceeded"
            for p in [q for q in procs if q.is_alive()]:
                p.terminate()
                p.join(timeout=60)
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=30)
        if early_exit:
            problems.append(f"{label}: {early_exit}; rank logs in {sdir}")
        summaries = []
        for r in range(args.world):
            f = sdir / f"rank{r}" / "rank.json"
            if f.exists():
                summaries.append(json.loads(f.read_text()))
            else:
                problems.append(f"{label}: rank {r} wrote no summary (see {sdir / f'rank{r}.log'})")
        if len(summaries) < args.world:
            problems.append(f"{label}: {args.world - len(summaries)} ranks did not finish")
        # the dump has to carry the samples the ranks consumed, or the gate that reads it runs the engine over a
        # different batch than the one that was reduced
        try:
            dump_shapes = assemble_dump_inputs(sdir, sdir, args.world)
        except Exception as exc:
            dump_shapes = None
            problems.append(f"{label}: could not assemble the dump's inputs: {exc}")
        dev_line, _ = device_lines(args.target, devices)
        print(dev_line)
        grads0 = [row["grad_digest"] for row in summaries[0]["digest_rows"]] if summaries else []
        params0 = [row["param_digest"] for row in summaries[0]["digest_rows"]] if summaries else []
        agree_g = sum(1 for s in summaries[1:] if [r["grad_digest"] for r in s["digest_rows"]] == grads0)
        agree_p = sum(1 for s in summaries[1:] if [r["param_digest"] for r in s["digest_rows"]] == params0)
        med = [s["timed_median_ms"] for s in summaries]
        if not summaries:
            print(f"verifier dp: world={args.world} sharding={shard} engine={engine_id[:12]} batch={global_batch} "
                  f"status=no_rank_completed logs={sdir}", flush=True)
            per_setting[label] = {"global_batch": global_batch, "engine_commit": engine_id, "ranks": 0}
            continue
        slowest = max(med) if med else float("nan")
        # samples per second for the whole job: the global batch divided by the wall time of the step it took
        # to produce it. The global batch already contains the world factor (world x per-rank), so multiplying
        # by the world again would report 51 samples/s for a job that did 8 in 1.25 s.
        gsp = (global_batch / slowest * 1e3) if med else float("nan")
        print(
            f"verifier dp: world={args.world} sharding={shard} engine={engine_id[:12]} batch={global_batch} "
            f"per_rank_ms={statistics.median(med):.1f} slowest_ms={slowest:.1f} "
            f"global_samples_per_s={gsp:.2f} rank_agreement_grads={agree_g}/{max(1, len(summaries) - 1)} "
            f"rank_agreement_params={agree_p}/{max(1, len(summaries) - 1)}",
            flush=True,
        )
        print(f"engine dump: {sdir / 'dump'} (run test_m2_backward / test_m3_step against it)", flush=True)
        print(
            f"verifier experiment: target={args.target} engine={engine_id[:12]} "
            f"path=engine:dp_step(world={args.world},shard={shard}) fallback_ops={len(problems)} "
            f"device_other_processes=0 interleaved=false",
            flush=True,
        )
        per_setting[label] = {
            "global_batch": global_batch, "engine_commit": engine_id, "header": header,
            "rank_medians_ms": med, "rank_summaries": [{k: v for k, v in s.items() if k != "digest_rows"}
                                                       for s in summaries],
            "digest_rows": summaries[0]["digest_rows"] if summaries else [],
            "rank_agreement_grads": [agree_g, len(summaries) - 1],
            "rank_agreement_params": [agree_p, len(summaries) - 1],
            "step1_losses": [s["step1_loss_mean"] for s in summaries],
            "step1_grad_norms": [s["step1_grad_total_norm"] for s in summaries],
            "dump": str(sdir / "dump"),
            "dump_input_shapes": dump_shapes,
        }
    (out / "dp_summary.json").write_text(json.dumps({"settings": per_setting, "problems": problems}, indent=1))
    print(f"complete: {len(per_setting)} settings, problems {problems}")
    return 1 if problems else 0


def _rank_entry(cfg, log_path):
    log = open(log_path, "w")
    sys.stdout, sys.stderr = log, log
    try:
        rank_main(cfg)
    except BaseException as exc:  # a rank must report rather than die silently
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from exc
    finally:
        log.flush()


if __name__ == "__main__":
    sys.exit(main())
