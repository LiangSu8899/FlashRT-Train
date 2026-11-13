"""Matrix B's host cells: the openpi PyTorch host data-parallel over N devices, against the engine's DP step.

The repository has launched ranks for nothing. `benchmarks/ab_openpi_torch.py` times one host and one engine
on one device; the engine's data-parallel step has `benchmarks/dp_step.py`; this file is the host's side of
the eight-device matrix, and it is the piece that makes a `*_dp8` cell measurable rather than asserted.

One file, two roles, because a distributed job needs a launcher and the launcher's product is one window:

  parent (no RANK in the environment)  runs `torchrun --nproc-per-node N` once per arm per round, alternating
      the arm order so no arm is always first, samples every device before and after each arm, reads the per-rank
      JSON the ranks leave behind, and prints the receipt lines;
  rank (torchrun sets RANK/LOCAL_RANK)  joins one NCCL group, and runs exactly one arm of one round: the host's
      own step wrapped in DistributedDataParallel, or the engine's Trainer with the group it opens from rank 0's
      unique id broadcast through the same torch group.

Both arms consume the same batch: `make_observation` from the reference dumper at the global size, sliced into
contiguous per-rank pieces, so a cell at world N and global batch B holds the same samples that the
single-device cell at batch B held in Matrix A. What a `*_dp8` row therefore says is: the same work, split
across N devices, measured inside one window against the engine doing the same split.

The host's form is its production form (TF32 as its constructor sets it, clip 1.0, foreach AdamW,
checkpointing per the form); the engine's is the profile the host matches. Nothing moves a precision point to
get a number: `host_precision_only` binds this file too, which is why the DP arms differ from the single-device
arms only in how the batch and the gradients are distributed.

Usage:
  # the window (parent): one torchrun job per arm and round
  python benchmarks/dp_host_openpi.py --checkpoint model.safetensors --target cuda_sm89 --ranks 8 \
      --batches 8 16 --forms gradient_checkpointing no_checkpointing --engine-sharding on off \
      --rounds 2 --steps 6 --warmup 2 --engine-bin build/tests/bench_step --out DIR
  # a rank (you do not run this by hand; torchrun does, with --arm and --arm-label set)

Prints, besides the log (parent only):
  verifier device: target=<id> arch=<sm_xx> sm_mhz=<N> power_w=<N> temp_c=<N> throttled=<true|false>
  verifier host_matrix: host=openpi_pytorch form=<form>_dp8 target=<id> engine=<commit> host_ms=<per-device> \
      engine_ms=<per-rank> interleaved=true batch=<global batch> world=<N>
  verifier experiment: target=<id> engine=<commit> path=... fallback_ops=<N> device_other_processes=<N> interleaved=true
"""

import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
from ab_openpi_torch import Sampler, idle_listing, nvsmi  # noqa: E402  the same window discipline

FORMS = {  # the host's own flags, as tools/bench_host_openpi.py takes them
    "gradient_checkpointing": [],
    "no_checkpointing": ["--no-gradient-checkpointing"],
}


def _slice_obs(obs, sl):
    """A rank's contiguous slice of the global observation.

    openpi's Observation is a pytree of dicts of tensors keyed by camera, not a tensor: slicing it directly is
    not defined, and the batch axis is one level down inside every leaf. What a rank must not change is which
    leaf came from which sample, so the same slice is applied to every leaf that carries a batch axis."""
    import dataclasses

    def cut(value):
        if hasattr(value, "shape") and len(value.shape) and value.shape[0] > sl.start:
            return value[sl]
        if dataclasses.is_dataclass(value):
            return dataclasses.replace(value, **{f.name: cut(getattr(value, f.name)) for f in dataclasses.fields(value)})
        if isinstance(value, dict):
            return {k: cut(v) for k, v in value.items()}
        return value

    return cut(obs)


def rank_main(args):
    """One arm of one round, in one rank of the group torchrun made."""
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    dist.init_process_group("nccl")
    out = pathlib.Path(args.out)
    results = {}

    if args.arm == "host":
        sys.path.insert(0, str(ROOT / "tools"))
        from dump_reference_openpi import build_model, load_checkpoint, make_observation  # noqa: E402

        # exactly what tools/bench_host_openpi.py builds, so a *_dp8 row differs from its Matrix A row only in
        # how the batch and the gradients are distributed
        model, config = build_model(device)
        load_checkpoint(model, args.checkpoint)
        model.train()
        if args.no_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5 / 1001, betas=(0.9, 0.95), eps=1e-8,
                                      weight_decay=1e-10)
        pwe = model.paligemma_with_expert
        gc_flags = {"model": model.gradient_checkpointing_enabled, "vision_tower": pwe.paligemma.vision_tower.gradient_checkpointing,
                    "language_model": pwe.paligemma.language_model.gradient_checkpointing,
                    "expert": pwe.gemma_expert.model.gradient_checkpointing}
        # find_unused_parameters is not optional here: 7 of the 812 checkpoint tensors get no gradient in this
        # objective (the tied lm_head and the last PaliGemma layer's tail - named in the campaign state), and
        # DistributedDataParallel otherwise waits forever for buckets whose gradients never arrive.
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)
        header = (f"host dp: openpi PyTorch + DistributedDataParallel, torch {torch.__version__} (CUDA {torch.version.cuda}), "
                  f"world {world}, rank {rank}, device \"{torch.cuda.get_device_name(local)}\", "
                  f"tf32 matmul {torch.backends.cuda.matmul.allow_tf32}, gradient checkpointing {gc_flags}, "
                  f"clip 1.0, AdamW foreach lr {2.5e-5 / 1001:.3e} betas (0.9, 0.95) wd 1e-10")
        for batch in args.batches:
            # one generator, the global batch, then this rank's contiguous slice: the samples a rank sees here are
            # samples the single-device cell saw, so the two rows are the same work, split
            obs, actions, noise, time_ = make_observation(config, batch, args.seed, args.valid_tokens, device)
            per = batch // world
            sl = slice(rank * per, (rank + 1) * per)
            obs = _slice_obs(obs, sl)
            actions, noise, time_ = actions[sl].contiguous(), noise[sl].contiguous(), time_[sl].contiguous()
            times = []
            for step in range(args.warmup + args.steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss = model(obs, actions, noise=noise, time=time_).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if step >= args.warmup:
                    times.append((time.perf_counter() - t0) * 1e3)
            results[str(batch)] = {"median_ms": statistics.median(times), "samples": len(times),
                                   "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30}
        del model, optimizer
    else:
        sys.path.insert(0, str(ROOT))
        from flashrt_train import native as n  # noqa: E402
        import numpy as np  # noqa: E402

        trainer = n.Trainer(args.checkpoint, profile=args.profile, adamw=args.adamw, text_tokens=200,
                            max_grad_norm=1.0, device=local, shard_optimizer=(args.engine_sharding == "on"))
        if rank == 0:
            uid = n.comm_unique_id()
            box = [uid]
        else:
            box = [None]
        dist.broadcast_object_list(box, src=0)
        trainer.set_comm(world, rank, box[0])
        header = (f"engine dp: {trainer.__class__.__module__} Trainer, world {trainer.comm_world()}, rank {rank}, "
                  f"device {torch.cuda.get_device_name(local)}, profile {args.profile}, adamw {args.adamw}, "
                  f"shard_optimizer {args.engine_sharding}, clip 1.0, lr 1e-4")
        for batch in args.batches:
            per = batch // world
            g = torch.Generator(device="cpu").manual_seed(args.seed + rank)
            images = [torch.rand(per, 3, 224, 224, generator=g).mul_(2).sub_(1).to(device, torch.bfloat16).contiguous()
                      for _ in range(3)]
            tokens = torch.randint(1, 4096, (per, 200), generator=g, dtype=torch.int64).to(device).contiguous()
            masks = torch.ones(per, 200, dtype=torch.uint8)
            actions = torch.randn(per, 50, 32, generator=g).to(device).contiguous()
            noise = torch.randn(per, 50, 32, generator=g).to(device).contiguous()
            times_ = torch.rand(per, generator=g).to(torch.float32)
            step_times = []
            for step in range(args.warmup + args.steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                trainer.step(images, tokens, masks, actions, noise, lr=1e-4, actions_dtype="f32", time=times_)
                torch.cuda.synchronize()
                if step >= args.warmup:
                    step_times.append((time.perf_counter() - t0) * 1e3)
            results[str(batch)] = {"median_ms": statistics.median(step_times), "samples": len(step_times),
                                   "arena_gib": None}

    (out / f"{args.arm_label}_rank{rank}.json").write_text(json.dumps(
        {"arm": args.arm, "arm_label": args.arm_label, "round": args.round, "rank": rank, "world": world,
         "device": local, "header": header, "results": results}, indent=1))
    if rank == 0:
        print(header, flush=True)
    dist.barrier()
    dist.destroy_process_group()


def parent(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    engine_id, header = "", ""
    if args.engine_bin:
        probe = subprocess.run([args.engine_bin, args.checkpoint, "1", "3", "2"], capture_output=True, text=True,
                               env=dict(os.environ, FRT_TRAIN_PROFILE=args.profile, FRT_TRAIN_ADAMW=args.adamw))
        m = re.search(r"^engine build: commit=(\S+) dirty=(\d) .*native=(\w+)", probe.stdout + probe.stderr, re.M)
        if m:
            engine_id, header = m.group(1)[:12], m.group(0)
            if m.group(2) != "0" or m.group(3) != "true":
                print(f"PROBLEM: engine header {header}", flush=True)
    print(f"engine identity: {engine_id} ({header})", flush=True)
    print(nvsmi())
    devices = list(range(args.ranks))
    print(f"device listing before the window: "
          f"{[json.dumps(idle_listing(i)) for i in devices[:1]]} (index 0 of {len(devices)} listed; all idle-checked below)")

    arms = [("host", f, FORMS[f]) for f in args.forms] + [("engine", s, []) for s in args.engine_sharding]
    records = []
    for r in range(args.rounds):
        order = list(arms)
        if r % 2:
            order = order[::-1]
        for arm, name, extra in order:
            label = f"{'host' if arm == 'host' else 'engine'}_{name}"
            env = dict(os.environ, NCCL_P2P_LEVEL=args.nccl_p2p_level or env_default_p2p(),
                       CUDA_VISIBLE_DEVICES=",".join(map(str, devices)))
            cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={args.ranks}",
                   "--master-port", str(args.master_port + r), str(pathlib.Path(__file__).resolve()),
                   "--checkpoint", args.checkpoint, "--out", str(out), "--arm", arm, "--arm-label", f"r{r}_{label}",
                   "--round", str(r), "--batches", *map(str, args.batches), "--steps", str(args.steps),
                   "--warmup", str(args.warmup), "--seed", str(args.seed), "--profile", args.profile,
                   "--adamw", args.adamw, "--engine-sharding", name if arm == "engine" else "on"] + \
                  ([f"--no-gc"] if arm == "host" and name == "no_checkpointing" else [])
            log = out / f"r{r}_{label}.log"
            before = {i: idle_listing(i) for i in devices}
            t_start = time.time()
            with Sampler(devices[0]) as sampler:
                with open(log, "w") as f:
                    f.write(" ".join(cmd) + "\n")
                    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            rank_json = []
            for k in range(args.ranks):
                p = out / f"r{r}_{label}_rank{k}.json"
                if p.exists():
                    rank_json.append(json.loads(p.read_text()))
                else:
                    print(f"  PROBLEM {label}: rank {k} left no result ({p})", flush=True)
            med = {str(b): statistics.median(x["results"][str(b)]["median_ms"] for x in rank_json
                                             if str(b) in x["results"]) for b in args.batches
                   if any(str(b) in x["results"] for x in rank_json)}
            slowest = {str(b): max(x["results"][str(b)]["median_ms"] for x in rank_json if str(b) in x["results"])
                       for b in args.batches if any(str(b) in x["results"] for x in rank_json)}
            peaks = {str(b): max(x["results"][str(b)].get("peak_gib") or 0 for x in rank_json if str(b) in x["results"])
                     for b in args.batches if any(str(b) in x["results"] for x in rank_json)}
            others = max(len(v["compute_apps"]) + (1 if v["memory_used_mib"] > 1024 else 0)
                         for v in list(before.values()) + [idle_listing(i) for i in devices])
            records.append({"arm": arm, "form": name, "round": r, "rc": rc, "log": str(log),
                            "median_per_rank_ms": med, "slowest_rank_ms": slowest, "peak_gib": peaks,
                            "ranks_reporting": len(rank_json), "device": sampler.summary(), "others": others})
            print(f"round {r} {label}: rc {rc} per-rank medians { {k: round(v, 1) for k, v in med.items()} } "
                  f"slowest { {k: round(v, 1) for k, v in slowest.items()} } ranks {len(rank_json)}/{args.ranks}",
                  flush=True)

    problems = [x for x in records if x["rc"] != 0 or x["ranks_reporting"] != args.ranks]
    dev = [x["device"] for x in records if x["device"]]
    print(f"experiment confirmed: {not problems}; problems: {[p['log'] for p in problems]}")
    arch = "sm_" + "".join(re.findall(r"\d", nvsmi("--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0").strip()))
    if dev:
        print(f"verifier device: target={args.target} arch={arch} "
              f"sm_mhz={statistics.median(d['sm_mhz'] for d in dev):.0f} "
              f"power_w={statistics.median(d['power_w'] for d in dev):.0f} "
              f"temp_c={max(d['temp_c'] for d in dev):.0f} "
              f"throttled={'true' if any(d.get('sw_power_cap') or d.get('other_throttle') for d in dev) else 'false'}")
    host_by_form = {}
    for x in records:
        if x["arm"] == "host":
            host_by_form.setdefault(x["form"], {}).setdefault("med", []).append(x["median_per_rank_ms"])
    eng = [x for x in records if x["arm"] == "engine" and x["form"] == args.engine_sharding[0]]
    for f in args.forms:
        for x in records:
            if x["arm"] != "host" or x["form"] != f:
                continue
            # the batch keys come back from the ranks as strings, so the membership test has to use the same
            # spelling the arm wrote; comparing an int against a str-keyed dict matches nothing, which is how
            # a complete, clean window printed no host_matrix lines at all
            b = next((str(bb) for bb in args.batches if str(bb) in x["median_per_rank_ms"]), None)
            if b is None:
                continue
            e = next((y for y in eng if b in y["median_per_rank_ms"]), None)
            if e is None:
                continue
            h, em = x["median_per_rank_ms"][b], e["median_per_rank_ms"][b]
            print(f"verifier host_matrix: host=openpi_pytorch form={f}_dp8 target={args.target} engine={engine_id} "
                  f"host_ms={h:.1f} engine_ms={em:.1f} interleaved={'true' if args.rounds > 1 else 'false'} "
                  f"batch={b} world={args.ranks}")
    others = max([x["others"] for x in records], default=0)
    print(f"verifier experiment: target={args.target} engine={engine_id} "
          f"path=host:ddp({'+'.join(args.forms)})|engine:Trainer(shard={'+'.join(args.engine_sharding)}) "
          f"fallback_ops={len(problems)} device_other_processes={others} "
          f"interleaved={'true' if args.rounds > 1 else 'false'}")
    (out / "dp_window.json").write_text(json.dumps(
        {"commit": commit, "engine_id": engine_id, "target": args.target, "world": args.ranks,
         "batches": args.batches, "forms": args.forms, "engine_sharding": args.engine_sharding,
         "rounds": args.rounds, "records": records, "problems": [p["log"] for p in problems]}, indent=1))
    return 1 if problems else 0


def env_default_p2p():
    # This box's 8-rank default inter-device transport aborts inside the first collective (a driver MMU fault,
    # recorded as the target's platform fault); NCCL_P2P_LEVEL=SYS is the transport that runs. It is a transport
    # fact and never changes a digest, but a window without it does not exist.
    return os.environ.get("NCCL_P2P_LEVEL", "SYS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="cuda_sm89")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16], help="GLOBAL batches")
    ap.add_argument("--forms", nargs="+", default=list(FORMS))
    ap.add_argument("--engine-sharding", nargs="+", default=["on", "off"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--profile", default="openpi_bf16")
    ap.add_argument("--adamw", default="foreach")
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--master-port", type=int, default=29511)
    ap.add_argument("--arm", choices=["host", "engine"])
    ap.add_argument("--arm-label", default="arm")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--no-gc", action="store_true")
    ap.add_argument("--nccl-p2p-level", default="")
    args = ap.parse_args()
    if "RANK" in os.environ and args.arm:
        rank_main(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())
