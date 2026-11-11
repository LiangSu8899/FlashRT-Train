"""Step time of the openpi PyTorch host on one GPU, in its production form, for same-window A/B against the engine.

One training step = forward (mean flow-matching loss), backward, clip_grad_norm_(1.0), AdamW step, as scripts/train_pytorch.py
runs it on a single device: TF32 on (the model's constructor and the script both enable it), gradient checkpointing as the
host's config sets it, the default (foreach) AdamW. Synthetic inputs of the host's shapes (tools/dump_reference_openpi.py);
per-step wall time with a device synchronization, median over the timed steps.

Usage: python tools/bench_host_openpi.py --checkpoint model.safetensors --batch 1 4 8 [--steps 6 --warmup 2]
       [--no-gradient-checkpointing] [--no-tf32]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_reference_openpi import build_model, load_checkpoint, make_observation  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", help="append one line per batch size here")
    return ap.parse_args()


def main():
    args = parse()
    device = torch.device(args.device)
    model, config = build_model(device)
    load_checkpoint(model, args.checkpoint)
    model.train()
    if args.no_gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    # The host's production precision: TF32 for fp32 matmuls and convolutions (the model's constructor sets "high", the
    # training script enables both); --no-tf32 measures the reference configuration the gates use.
    if args.no_tf32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5 / 1001, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    pwe = model.paligemma_with_expert
    gc_flags = {"model": model.gradient_checkpointing_enabled,
                "vision_tower": pwe.paligemma.vision_tower.gradient_checkpointing,
                "language_model": pwe.paligemma.language_model.gradient_checkpointing,
                "expert": pwe.gemma_expert.model.gradient_checkpointing}
    capability = torch.cuda.get_device_capability(device)
    print(f"host build: openpi PyTorch, torch {torch.__version__} (CUDA {torch.version.cuda}), "
          f"device \"{torch.cuda.get_device_name(device)}\" cc=sm_{capability[0]}{capability[1]}, "
          f"matmul precision {torch.get_float32_matmul_precision()}, cudnn tf32 "
          f"{torch.backends.cudnn.allow_tf32}, gradient checkpointing {gc_flags} (the joint layers are checkpointed in "
          f"training either way: PaliGemmaWithExpertModel.forward forces it for the expert), AdamW foreach")

    for batch in args.batch:
        obs, actions, noise, time_ = make_observation(config, batch, args.seed, args.valid_tokens, device)
        times, losses = [], []
        try:
            for step in range(args.warmup + args.steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                losses_el = model(obs, actions, noise=noise, time=time_)
                loss = losses_el.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                if step >= args.warmup:
                    times.append(dt)
                    losses.append(float(loss))
                warm = "  (warmup)" if step < args.warmup else ""
                print(f"batch {batch} step {step}: {dt:.1f} ms loss {float(loss):.6f}{warm}")
        except torch.cuda.OutOfMemoryError:
            # the memory boundary of this form: report it and stop (a larger batch does not fit either)
            del obs, actions, noise, time_
            losses_el = loss = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"batch {batch}: out of memory (peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB)")
            if args.json:
                with open(args.json, "a") as f:
                    row = {"batch": batch, "oom": True, "gradient_checkpointing": not args.no_gradient_checkpointing}
                    f.write(json.dumps(row) + "\n")
            break
        med = statistics.median(times)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"batch {batch}: median {med:.1f} ms over {len(times)} steps (min {min(times):.1f}, max {max(times):.1f}), peak memory {peak:.2f} GiB")
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps({"batch": batch, "median_ms": med, "times_ms": times, "peak_gib": peak, "tf32": not args.no_tf32,
                                    "gradient_checkpointing": not args.no_gradient_checkpointing,
                                    "torch": torch.__version__,
                                    "device": torch.cuda.get_device_name(device)}) + "\n")
        torch.cuda.reset_peak_memory_stats(device)


if __name__ == "__main__":
    main()
