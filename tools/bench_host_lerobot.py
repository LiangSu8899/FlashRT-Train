"""Step time of the LeRobot π0.5 host (`lerobot.policies.pi05`) on one GPU, in the forms its trainer offers, for
same-window A/B against the engine.

One training step = `policy.forward(batch)` (the mean flow-matching loss), backward, `clip_grad_norm_` at the policy's
`optimizer_grad_clip_norm`, the policy's AdamW preset (`get_optimizer_preset().build`), as `lerobot_train.py` runs it
on one device without gradient accumulation. The batch is the policy's own preprocessor applied to synthetic raw
observations of the checkpoint's features (three 224×224 cameras in [0, 1], a 32-dim state, a 50×32 action chunk,
a task string), so tokenization and normalization are the host's.

Forms (flags map to `PI05Config` fields and `lerobot_train.py` options):
  --dtype bfloat16|float32          PI05Config.dtype (the policy casts its parameters; some stay fp32 by design)
  --amp                             autocast bf16 around the forward, as `--policy.use_amp=true` (fp32 parameters)
  --gradient-checkpointing          PI05Config.gradient_checkpointing
  --compile                         PI05Config.compile_model (mode PI05Config.compile_mode)
  --freeze-vision-encoder           PI05Config.freeze_vision_encoder
  --train-expert-only               PI05Config.train_expert_only
  --lora                            the policy's default PEFT targets through `wrap_with_peft` (`--peft` in the trainer)

Usage (PYTHONPATH=<lerobot>/src, HF_HUB_OFFLINE=1 with the PaliGemma tokenizer cached):
    python tools/bench_host_lerobot.py --checkpoint <lerobot/pi05_base dir> --batch 1 4 8 [--steps 6 --warmup 2] [forms]
"""

import argparse
import json
import statistics
import time


def load_checkpoint_keys(policy, checkpoint):
    """`from_pretrained` remaps the checkpoint's keys to the policy's; a checkpoint written against an older
    transformers names the SigLIP tower `vision_tower.vision_model.*` where the current one has `vision_tower.*`.
    Load those too, and report what is left so a timing never runs on silently random weights."""
    import os

    from safetensors.torch import load_file

    state = load_file(os.path.join(checkpoint, "model.safetensors"))
    own = policy.state_dict()
    remapped = {}
    for k, v in state.items():
        name = k if k.startswith("model.") else "model." + k
        if name not in own:
            name = name.replace(".vision_tower.vision_model.", ".vision_tower.")
        if name in own:
            remapped[name] = v.to(own[name].dtype)
    result = policy.load_state_dict(remapped, strict=False)
    missing = [k for k in result.missing_keys if "lm_head" not in k]
    print(
        f"checkpoint: {len(remapped)} of {len(state)} tensors placed; "
        f"missing in the policy after remap: {len(missing)} {missing[:3]}; unexpected: {len(result.unexpected_keys)}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint", required=True, help="a LeRobot pi05 checkpoint directory (config.json + model.safetensors)"
    )
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--freeze-vision-encoder", action="store_true")
    ap.add_argument("--train-expert-only", action="store_true")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()

    import torch
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    config = PI05Config.from_pretrained(args.checkpoint)
    # The host's own spelling of the form, read from what it declares rather than guessed: this checkout's
    # PI05Config.dtype is `dtype: str = "float32"`, validated against the strings "bfloat16"/"float32", and
    # PI05Pytorch passes it to to_bfloat16_for_selected_params(precision), which compares against the same
    # two strings - handing it a torch.dtype fails with "Invalid precision: torch.bfloat16". Older checkouts
    # declared the torch dtype object, so the field's own annotation decides which spelling the host gets.
    field = getattr(config, "__dataclass_fields__", {}).get("dtype")
    declared = str(getattr(field, "type", "str"))
    wants_string = "torch.dtype" not in declared
    config.dtype = args.dtype if wants_string else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float32)
    config.gradient_checkpointing = args.gradient_checkpointing
    config.compile_model = args.compile
    config.freeze_vision_encoder = args.freeze_vision_encoder
    config.train_expert_only = args.train_expert_only
    config.device = "cuda"
    t0 = time.perf_counter()
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config)
    load_checkpoint_keys(policy, args.checkpoint)
    policy.to(device)
    policy.train()
    # lerobot_train.py's default (TrainPipelineConfig.tf32 = True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.lora:
        # This host refuses to wrap a model it does not know is pretrained ("Training from scratch using PEFT is
        # unlikely to yield good results"), and the trainer's way of saying so is policy.pretrained_path. The bench
        # loads that same checkpoint below, so the field is set to it: the form is fine-tuning the public base,
        # which is what the row in docs/BENCHMARKS.md measures. Without it the arm dies before a single step.
        config.pretrained_path = args.checkpoint
        policy = policy.wrap_with_peft()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in policy.parameters())
    opt_preset = config.get_optimizer_preset()
    optimizer = opt_preset.build(trainable)
    clip = config.optimizer_grad_clip_norm
    dtypes = {}
    for p in policy.parameters():
        dtypes[str(p.dtype).replace("torch.", "")] = dtypes.get(str(p.dtype).replace("torch.", ""), 0) + p.numel()
    print(
        f"lerobot pi05, torch {torch.__version__}, device {torch.cuda.get_device_name(device)}, "
        f"loaded in {time.perf_counter() - t0:.0f} s; parameters by dtype {dtypes}; trainable {n_train} of {n_total}; "
        f"tf32 matmul {torch.backends.cuda.matmul.allow_tf32}; "
        f"form: dtype {args.dtype} amp {args.amp} checkpointing {args.gradient_checkpointing} compile {args.compile} "
        f"freeze_vision {args.freeze_vision_encoder} expert_only {args.train_expert_only} lora {args.lora}; "
        f"optimizer {type(optimizer).__name__} wd {opt_preset.weight_decay} clip {clip}",
        flush=True,
    )

    # identity normalization statistics: the synthetic batch is already in the policy's ranges
    stats = {}
    for key, feat in list(config.input_features.items()) + list(config.output_features.items()):
        shape = tuple(feat.shape)
        stats[key] = {
            "mean": torch.zeros(shape),
            "std": torch.ones(shape),
            "q01": torch.zeros(shape),
            "q99": torch.ones(shape),
        }
    preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=stats)
    image_keys = [k for k, f in config.input_features.items() if str(f.type).endswith("VISUAL")]
    state_dim = config.input_features["observation.state"].shape[0]
    action_dim = config.output_features["action"].shape[0]

    for batch_size in args.batch:
        g = torch.Generator().manual_seed(args.seed)
        raw = {k: torch.rand(batch_size, 3, 224, 224, generator=g).to(device) for k in image_keys}
        raw["observation.state"] = torch.randn(batch_size, state_dim, generator=g).to(device)
        raw["action"] = torch.randn(batch_size, config.chunk_size, action_dim, generator=g).to(device)
        raw["task"] = ["pick up the object and place it in the bin"] * batch_size
        batch = preprocessor(raw)
        times, losses = [], []
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(args.warmup + args.steps):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                loss, _ = policy.forward(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, clip) if clip else None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t1) * 1e3
            if step >= args.warmup:
                times.append(dt)
                losses.append(float(loss))
            norm = "" if grad_norm is None else f" grad_norm {float(grad_norm):.4f}"
            tag = "  (warmup)" if step < args.warmup else ""
            print(f"batch {batch_size} step {step}: {dt:.1f} ms loss {float(loss):.6f}{norm}{tag}", flush=True)
        med = statistics.median(times)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(
            f"batch {batch_size}: median {med:.1f} ms over {len(times)} steps "
            f"(min {min(times):.1f}, max {max(times):.1f}), peak memory {peak:.2f} GiB",
            flush=True,
        )
        if args.json:
            form_keys = (
                "dtype",
                "amp",
                "gradient_checkpointing",
                "compile",
                "freeze_vision_encoder",
                "train_expert_only",
                "lora",
            )
            record = {
                "batch": batch_size,
                "median_ms": med,
                "times_ms": times,
                "peak_gib": peak,
                "form": {k: getattr(args, k) for k in form_keys},
                "trainable": n_train,
                "torch": torch.__version__,
            }
            with open(args.json, "a") as f:
                f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
