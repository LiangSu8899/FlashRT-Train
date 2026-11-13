"""Matrix B, the LeRobot host at N devices, against the engine at N devices, in one window.

The sibling of dp_host_openpi.py for the third host. Same parent/rank structure (a parent that runs one
torchrun job per arm per round, alternating which arm goes first, and reads the per-rank JSON the ranks leave
behind; a rank that runs exactly one arm), because the window discipline must not have two implementations that
can drift apart. What differs is the arm: the policy, its optimizer preset and its clipping are built the way
`tools/bench_host_lerobot.py` builds them - the form fields read from the installed host (its dtype is a string
in this checkout, its PEFT path refuses a policy that cannot name a base), the identity normalization statistics,
the task string through the policy's own preprocessor - and then wrapped in DistributedDataParallel with the same
contiguous per-rank slice of the global batch the single-device LeRobot cells saw.

`find_unused_parameters=True` is required and is not a stylistic choice: the partial forms freeze most of the
model, so ranks would otherwise wait forever on gradients that never arrive.

Usage (the parent; a rank is launched by torchrun with --arm set):
  python benchmarks/dp_host_lerobot.py --checkpoint $CKPT --host-checkpoint $CKPT \\
      --target cuda_sm89 --ranks 8 --forms bf16 --batches 8 \\
      --engine-bin build/tests/bench_step --rounds 2 --steps 4 --warmup 1 --out DIR

Prints (parent): the same `verifier device:` / `verifier host_matrix:` / `verifier experiment:` lines, with
`form=<lerobot form>_dp8` and `world=<N>`.
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
from ab_openpi_torch import Sampler, idle_listing, nvsmi  # noqa: E402  the shared window discipline

# the engine form that matches each host form, so a cell compares one form implemented twice rather than two
# forms side by side. The path is filled in by the parent from --adapter-dir before the arms are built.
ENGINE_FORM = {"bf16": ("", ""), "bf16_gradient_checkpointing": ("", ""), "fp32": ("", ""),
               "lora": ("", "<adapter>"), "train_expert_only": ("paligemma.", ""),
               "freeze_vision_encoder": ("vision_tower", "")}

FORMS = {  # the flags tools/bench_host_lerobot.py takes for each form the matrix owes
    "bf16": [],
    "bf16_gradient_checkpointing": ["--gradient-checkpointing"],
    "fp32": ["--dtype", "float32"],
    "lora": ["--lora"],
    "train_expert_only": ["--train-expert-only"],
    "freeze_vision_encoder": ["--freeze-vision-encoder"],
}


def rank_main(args):
    """One arm of one round, in one rank of the group torchrun made."""
    import torch
    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    out = pathlib.Path(args.out)
    dist.init_process_group("nccl")
    results = {}

    if args.arm == "host":
        sys.path.insert(0, str(ROOT / "tools"))
        from bench_host_lerobot import load_checkpoint_keys  # noqa: E402
        from lerobot.configs.policies import PreTrainedConfig  # noqa: E402  (import side effects register the policy)
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors

        torch.manual_seed(args.seed)
        config = PI05Config.from_pretrained(args.host_checkpoint)
        field = getattr(config, "__dataclass_fields__", {}).get("dtype")
        wants_string = "torch.dtype" not in str(getattr(field, "type", "str"))
        config.dtype = args.dtype if wants_string else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float32)
        config.gradient_checkpointing = args.gradient_checkpointing
        config.freeze_vision_encoder = args.freeze_vision_encoder
        config.train_expert_only = args.train_expert_only
        config.compile_model = False
        config.device = f"cuda:{local}"
        policy = PI05Policy.from_pretrained(args.host_checkpoint, config=config)
        load_checkpoint_keys(policy, args.host_checkpoint)
        policy.to(device)
        policy.train()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.lora:
            config.pretrained_path = args.host_checkpoint
            policy = policy.wrap_with_peft()
        trainable = [p for p in policy.parameters() if p.requires_grad]
        opt_preset = config.get_optimizer_preset()
        optimizer = opt_preset.build(trainable)
        clip = config.optimizer_grad_clip_norm
        n_train = sum(p.numel() for p in trainable)
        # the host needs its own parameter before PEFT wraps it, and DDP before the step loop
        model = policy
        # Two memory options that are not tuning knobs here: this form keeps fp32 moments for 4.14 B
        # parameters - 33 GB - on a card with 44.42 GiB, and DDP's default behaviour would add a second
        # full set of gradient buckets on top. gradient_as_bucket_view makes the parameter gradients
        # *be* the bucket storage instead of a copy of it, and a smaller bucket cap holds less of it at
        # once. Neither changes what a gradient is; the first run of this arm died in the optimizer
        # with 44.40 GiB in use and 10 MiB free.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], find_unused_parameters=True,
            gradient_as_bucket_view=True, bucket_cap_mb=8)
        stats = {}
        for key, feat in list(config.input_features.items()) + list(config.output_features.items()):
            shape = tuple(feat.shape)
            stats[key] = {"mean": torch.zeros(shape), "std": torch.ones(shape),
                          "q01": torch.zeros(shape), "q99": torch.ones(shape)}
        preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=stats)
        image_keys = [k for k, f in config.input_features.items() if str(f.type).endswith("VISUAL")]
        state_dim = config.input_features["observation.state"].shape[0]
        action_dim = config.output_features["action"].shape[0]
        header = (f"host dp: LeRobot PI05Policy + DistributedDataParallel, torch {torch.__version__} "
                  f"(CUDA {torch.version.cuda}), world {world}, rank {rank}, device \"{torch.cuda.get_device_name(local)}\", "
                  f"form: dtype {args.dtype} checkpointing {args.gradient_checkpointing} "
                  f"freeze_vision {args.freeze_vision_encoder} expert_only {args.train_expert_only} lora {args.lora}; "
                  f"trainable {n_train}; tf32 matmul {torch.backends.cuda.matmul.allow_tf32}; "
                  f"optimizer {type(optimizer).__name__} wd {opt_preset.weight_decay} clip {clip}")
        for batch in args.batches:
            per = batch // world
            g = torch.Generator().manual_seed(args.seed)
            # one generator, the global batch, built identically on every rank exactly the way
            # tools/bench_host_lerobot.py builds it, then this rank's contiguous slice: a *_dp8 row is the
            # same work as the single-device row at that global batch, split, and nothing else
            raw = {k: torch.rand(batch, 3, 224, 224, generator=g).to(device) for k in image_keys}
            raw["observation.state"] = torch.randn(batch, state_dim, generator=g).to(device)
            raw["action"] = torch.randn(batch, config.chunk_size, action_dim, generator=g).to(device)
            raw["task"] = ["pick up the object and place it in the bin"] * batch
            whole = preprocessor(raw)
            sl = slice(rank * per, (rank + 1) * per)
            part = {}
            for k, v in whole.items():
                if isinstance(v, list) and len(v) == batch:
                    part[k] = v[sl]
                elif hasattr(v, "shape") and len(v.shape) and v.shape[0] == batch:
                    part[k] = v[sl].contiguous()
                else:
                    part[k] = v
            times, losses = [], []
            torch.cuda.reset_peak_memory_stats(device)
            for step in range(args.warmup + args.steps):
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    loss, _ = model(part)  # through DDP's own __call__, not around it
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(trainable, clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if step >= args.warmup:
                    times.append((time.perf_counter() - t1) * 1e3)
                    losses.append(float(loss))
            results[str(batch)] = {"median_ms": statistics.median(times), "samples": len(times),
                                   "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                                   "loss": statistics.median(losses)}
        del model, optimizer, policy
    else:
        sys.path.insert(0, str(ROOT))
        from flashrt_train import native as n  # noqa: E402

        # the engine's side of a partial-form cell has to be in that form: an earlier version of this driver
        # timed LeRobot's LoRA step against the engine's full-parameter step and called it a cell, which
        # measures the difference between two forms rather than between two implementations of one form
        trainer = n.Trainer(args.checkpoint, profile=args.profile, adamw=args.adamw, text_tokens=200,
                            max_grad_norm=1.0, device=local, shard_optimizer=(args.engine_sharding == "on"),
                            arena_bytes=12 << 30,
                            frozen=args.engine_frozen.split(",") if args.engine_frozen else None,
                            adapter=args.engine_adapter or None)
        if rank == 0:
            box = [n.comm_unique_id()]
        else:
            box = [None]
        dist.broadcast_object_list(box, src=0)
        trainer.set_comm(world, rank, box[0])
        header = (f"engine dp: Trainer, world {trainer.comm_world()}, rank {rank}, "
                  f"device \"{torch.cuda.get_device_name(local)}\", profile {args.profile}, adamw {args.adamw}, "
                  f"shard_optimizer {args.engine_sharding}, clip 1.0")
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
                t1 = time.perf_counter()
                trainer.step(images, tokens, masks, actions, noise, lr=1e-4, actions_dtype="f32", time=times_)
                torch.cuda.synchronize()
                if step >= args.warmup:
                    step_times.append((time.perf_counter() - t1) * 1e3)
            results[str(batch)] = {"median_ms": statistics.median(step_times), "samples": len(step_times)}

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
    devices = list(range(args.ranks))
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
    print(f"device listing before the window: {[json.dumps(idle_listing(i)) for i in devices[:1]]}")

    for k in ENGINE_FORM:
        if ENGINE_FORM[k][1] == "<adapter>":
            ENGINE_FORM[k] = (ENGINE_FORM[k][0], args.adapter_dir)
    # one engine arm per host form, each in the matching form: a LoRA cell must be LeRobot's LoRA step against
    # the engine's LoRA step, not against its full-parameter step
    arms = [("host", f, FORMS[f]) for f in args.forms] + [("engine", f, []) for f in args.forms]
    records = []
    for r in range(args.rounds):
        order = list(arms)
        if r % 2:
            order = order[::-1]
        for arm, name, extra in order:
            label = f"{arm}_{name}" if arm == "host" else f"engine_{name}"
            cmd = [args.host_python, "-m", "torch.distributed.run", f"--nproc-per-node={args.ranks}",
                   "--master-port", str(args.master_port + r), str(pathlib.Path(__file__).resolve()),
                   "--checkpoint", args.checkpoint, "--host-checkpoint", args.host_checkpoint,
                   "--out", str(out), "--arm", arm, "--arm-label", f"r{r}_{label}", "--round", str(r),
                   "--batches", *map(str, args.batches), "--steps", str(args.steps), "--warmup", str(args.warmup),
                   "--seed", str(args.seed), "--engine-sharding", "off", "--profile", args.profile,
                   "--adamw", args.adamw,
                   "--engine-frozen", (ENGINE_FORM.get(name, ("", ""))[0] if arm == "engine" else ""),
                   "--engine-adapter", (ENGINE_FORM.get(name, ("", ""))[1] if arm == "engine" else "")] + list(extra)
            log = out / f"r{r}_{label}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, devices)),
                       NCCL_P2P_LEVEL=os.environ.get("NCCL_P2P_LEVEL", "SYS"))
            before = {i: idle_listing(i) for i in devices}
            with Sampler(devices[0]) as sampler, open(log, "w") as f:
                f.write(" ".join(cmd) + "\n")
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            rank_json = [json.loads((out / f"r{r}_{label}_rank{k}.json").read_text())
                         for k in range(args.ranks) if (out / f"r{r}_{label}_rank{k}.json").exists()]
            med = {b: statistics.median(x["results"][b]["median_ms"] for x in rank_json if b in x["results"])
                   for b in (str(bb) for bb in args.batches) if any(b in x["results"] for x in rank_json)}
            others = max(len(v["compute_apps"]) + (1 if v["memory_used_mib"] > 1024 else 0)
                         for v in list(before.values()) + [idle_listing(i) for i in devices])
            records.append({"arm": arm, "form": name, "round": r, "rc": rc, "log": str(log),
                            "median_per_rank_ms": med, "ranks_reporting": len(rank_json),
                            "device": sampler.summary(), "others": others})
            print(f"round {r} {label}: rc {rc} per-rank medians { {k: round(v, 1) for k, v in med.items()} } "
                  f"ranks {len(rank_json)}/{args.ranks}", flush=True)

    problems = [x for x in records if x["rc"] != 0 or x["ranks_reporting"] != args.ranks]
    dev = [x["device"] for x in records if x["device"]]
    print(f"experiment confirmed: {not problems}; problems: {[p['log'] for p in problems]}")
    arch = "sm_" + "".join(re.findall(r"\d", nvsmi("--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0").strip()))
    if dev:
        print(f"verifier device: target={args.target} arch={arch} sm_mhz={statistics.median(d['sm_mhz'] for d in dev):.0f} "
              f"power_w={statistics.median(d['power_w'] for d in dev):.0f} temp_c={max(d['temp_c'] for d in dev):.0f} "
              f"throttled={'true' if any(d.get('sw_power_cap') or d.get('other_throttle') for d in dev) else 'false'}")
    eng = [x for x in records if x["arm"] == "engine"]
    for f in args.forms:
        for x in (y for y in records if y["arm"] == "host" and y["form"] == f):
            for bb in args.batches:
                b = str(bb)
                if b not in x["median_per_rank_ms"]:
                    continue
                # the engine arm that matches this form, not whichever engine arm ran first
                e = next((y for y in eng if y["form"] == f and b in y["median_per_rank_ms"]), None)
                if e is None:
                    continue
                print(f"verifier host_matrix: host=lerobot form={f}_dp8 target={args.target} engine={engine_id} "
                      f"host_ms={x['median_per_rank_ms'][b]:.1f} engine_ms={e['median_per_rank_ms'][b]:.1f} "
                      f"interleaved={'true' if args.rounds > 1 else 'false'} batch={b} world={args.ranks}")
    others = max([x["others"] for x in records], default=0)
    print(f"verifier experiment: target={args.target} engine={engine_id} "
          f"path=host:lerobot-ddp({'+'.join(args.forms)})|engine:Trainer(shard=off) fallback_ops={len(problems)} "
          f"device_other_processes={others} interleaved={'true' if args.rounds > 1 else 'false'}")
    (out / "dp_window.json").write_text(json.dumps(
        {"target": args.target, "engine_id": engine_id, "world": args.ranks, "batches": args.batches,
         "forms": args.forms, "rounds": args.rounds, "records": records,
         "problems": [p["log"] for p in problems]}, indent=1))
    return 1 if problems else 0


import re  # noqa: E402  (used above; kept last so the module-level imports stay readable)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="model.safetensors for the engine")
    ap.add_argument("--host-checkpoint", required=True, help="the LeRobot checkpoint directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="cuda_sm89")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--batches", type=int, nargs="+", default=[8], help="GLOBAL batches")
    ap.add_argument("--forms", nargs="+", default=["bf16"], choices=sorted(FORMS))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--profile", default="openpi_bf16")
    ap.add_argument("--adamw", default="foreach")
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--host-python", default=sys.executable)
    ap.add_argument("--master-port", type=int, default=29611)
    ap.add_argument("--arm", choices=["host", "engine"])
    ap.add_argument("--arm-label", default="arm")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--engine-sharding", default="off")
    ap.add_argument("--engine-frozen", default="", help="the engine arm's frozen fragments, matched to the host form")
    ap.add_argument("--engine-adapter", default="", help="the engine arm's PEFT adapter directory, matched to the host form")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--freeze-vision-encoder", action="store_true")
    ap.add_argument("--train-expert-only", action="store_true")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--adapter-dir", default="", help="the host's PEFT adapter directory, used by both arms")
    ap.add_argument("--form", default="bf16", help="(rank) the form this rank is running, for the host's flags")
    args = ap.parse_args()
    if "RANK" in os.environ and args.arm:
        rank_main(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())
