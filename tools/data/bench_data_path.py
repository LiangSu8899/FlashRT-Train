"""The data path against the step: (1) `LeRobotDataset` and (2) the cached dataset through a DataLoader, samples per
second at a worker count; (3) with `--checkpoint`, the engine's step fed by the cached path (DataLoader -> device
prefetch -> GPU augmentation -> `Trainer.step`) next to the same step on a fixed synthetic batch, and with
`--host-feed` also fed the hosts' way (`LeRobotDataset` decoding video in the workers, LeRobot's CPU image transforms,
the resize on the device as the host model does it). The difference between the step times is what each feed costs
the step; run under `taskset -c` to see it at a core budget per device (the affinity count is printed).

    PYTHONPATH=<repo>:<lerobot>/src FRT_TRAIN_LIB=build/libflashrt_train.so python tools/data/bench_data_path.py \
        --root <dataset> --repo-id <id> --cache <cache dir> --batch 8 --workers 8 --samples 256 \
        [--checkpoint model.safetensors --engine-steps 20] [--json out.jsonl]

The text tokens are synthetic (tokenization is the host's and not part of this path); the actions and images are
the dataset's; the time draw is the host's Beta(1.5, 1).
"""

import argparse
import json
import os
import statistics
import time


def loader_rate(dataset, batch, workers, samples, seed):
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                         persistent_workers=workers > 0, drop_last=True, prefetch_factor=4 if workers > 0 else None,
                                         generator=torch.Generator().manual_seed(seed))
    it = iter(loader)
    next(it)
    batches = max(1, samples // batch)
    t0 = time.perf_counter()
    for _ in range(batches):
        next(it)
    elapsed = time.perf_counter() - t0
    del it, loader
    return batches * batch / elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--checkpoint", default=None, help="pi05 checkpoint for the engine step (needs FRT_TRAIN_LIB)")
    ap.add_argument("--engine-steps", type=int, default=20)
    ap.add_argument("--adapter", default=None, help="PEFT adapter directory: run the engine in the LoRA form")
    ap.add_argument("--frozen", default=None, help="comma-separated name fragments of frozen parameters")
    ap.add_argument("--engine-workers", type=int, default=8)
    ap.add_argument("--text-tokens", type=int, default=200)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--host-feed", action="store_true", help="also feed the engine from LeRobotDataset with LeRobot's CPU image transforms")
    ap.add_argument("--skip-loader", action="store_true", help="skip the loader-rate sweep")
    ap.add_argument("--json", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    from flashrt_train.data import CachedLeRobotDataset, DevicePrefetcher, GpuImageAugment

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta = {"action": [t / meta.fps for t in range(args.horizon)]}
    cameras = list(meta.video_keys)
    shape = tuple(meta.features[cameras[0]]["shape"])
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print(f"dataset {args.repo_id}: {meta.total_episodes} episodes, {meta.total_frames} frames, {len(cameras)} cameras {shape}, fps {meta.fps}; "
          f"cpus {cpus}", flush=True)
    reference = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta)
    cached = CachedLeRobotDataset(args.root, args.repo_id, args.cache, delta_timestamps=delta, uint8_images=True)
    cache_shape = cached.cache.shape(cameras[0])
    print(f"cache {args.cache}: frames {cache_shape}, decoder {cached.cache.index['decoder']}, resize {cached.cache.index['resize']}", flush=True)
    results = {"loader": [], "cpus": cpus}
    for workers in ([] if args.skip_loader else args.workers):
        host = loader_rate(reference, args.batch, workers, args.samples, args.seed)
        ours = loader_rate(cached, args.batch, workers, args.samples, args.seed)
        print(f"workers {workers:3d}: LeRobotDataset {host:8.1f} samples/s | cached {ours:8.1f} samples/s ({ours / host:.1f}x)", flush=True)
        results["loader"].append({"workers": workers, "lerobot_samples_per_s": host, "cached_samples_per_s": ours})

    if args.checkpoint:
        from flashrt_train.native import Trainer

        device = torch.device("cuda")
        form = {}
        if args.adapter:
            form["adapter"] = args.adapter
        if args.frozen:
            form["frozen"] = args.frozen.split(",")
        trainer = Trainer(args.checkpoint, profile="openpi_bf16", objective="flow_matching", adamw="foreach", text_tokens=args.text_tokens,
                          max_grad_norm=1.0, device=0, **form)
        augment = GpuImageAugment(enabled=not args.no_augment, seed=args.seed, device=device)
        B, T = args.batch, args.text_tokens
        rng = np.random.default_rng(args.seed)
        tokens = torch.from_numpy(rng.integers(1, 257152, size=(B, T), dtype=np.int64)).to(device)
        masks = np.zeros((B, T), dtype=np.uint8)
        for b in range(B):
            masks[b, : max(16, 240 - 17 * b)] = 1
        action_dim = int(meta.features["action"]["shape"][0])
        noise = torch.randn(B, args.horizon, action_dim, device=device, dtype=torch.float32)

        def times():
            x, y = rng.gamma(1.5, 1.0, B), rng.gamma(1.0, 1.0, B)
            return (x / (x + y) * 0.999 + 0.001).astype(np.float32)

        def to_engine(batch):
            images = [augment(batch[cam]) for cam in cameras[:3]]
            actions = batch["action"].to(torch.float32)
            return images, actions

        # the step on one fixed batch: the engine alone
        fixed_loader = torch.utils.data.DataLoader(cached, batch_size=B, shuffle=True, num_workers=0, drop_last=True,
                                                   generator=torch.Generator().manual_seed(args.seed))
        fixed = next(iter(fixed_loader))
        fixed = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in fixed.items()}
        images, actions = to_engine(fixed)
        for _ in range(2):
            trainer.step(images, tokens, masks, actions, noise, lr=1e-5, actions_dtype="f32", time=times())
        torch.cuda.synchronize()
        alone = []
        for _ in range(args.engine_steps):
            t0 = time.perf_counter()
            trainer.step(images, tokens, masks, actions, noise, lr=1e-5, actions_dtype="f32", time=times())
            torch.cuda.synchronize()
            alone.append(1e3 * (time.perf_counter() - t0))
        def fed_run(dataset, convert, label, seed):
            """The step fed by a DataLoader over `dataset` through the device prefetcher; `convert` makes the engine's inputs."""
            loader = torch.utils.data.DataLoader(dataset, batch_size=B, shuffle=True, num_workers=args.engine_workers, pin_memory=True,
                                                 persistent_workers=True, drop_last=True, prefetch_factor=4,
                                                 generator=torch.Generator().manual_seed(seed))
            it = iter(DevicePrefetcher(loader, device))
            for _ in range(2):
                images, actions = convert(next(it))
                trainer.step(images, tokens, masks, actions, noise, lr=1e-5, actions_dtype="f32", time=times())
            torch.cuda.synchronize()
            fed, losses = [], []
            t_all = time.perf_counter()
            for _ in range(args.engine_steps):
                t0 = time.perf_counter()
                images, actions = convert(next(it))
                r = trainer.step(images, tokens, masks, actions, noise, lr=1e-5, actions_dtype="f32", time=times())
                torch.cuda.synchronize()
                fed.append(1e3 * (time.perf_counter() - t0))
                losses.append(r.loss_mean)
            wall = time.perf_counter() - t_all
            mf = statistics.median(fed)
            print(f"engine step at batch {B}: alone {ma:.1f} ms median | fed by {label} ({args.engine_workers} workers) {mf:.1f} ms median, "
                  f"max {max(fed):.1f}; {args.engine_steps * B / wall:.1f} samples/s end to end; data path cost per step {mf - ma:+.1f} ms; "
                  f"loss {losses[-1]:.4f}", flush=True)
            del it, loader
            return {"fed_ms": fed, "fed_median_ms": mf, "fed_max_ms": max(fed), "end_to_end_samples_per_s": args.engine_steps * B / wall,
                    "workers": args.engine_workers}

        ma = statistics.median(alone)
        results["engine"] = {"batch": B, "alone_ms": alone, "alone_median_ms": ma, "augment": not args.no_augment,
                             "adapter": args.adapter, "frozen": args.frozen}
        # the cached path: uint8 frames from the cache -> prefetch on a side stream -> GPU augmentation -> step
        results["engine"]["cached"] = fed_run(cached, to_engine, f"the cached data path, GPU augmentation {'off' if args.no_augment else 'on'}",
                                              args.seed + 1)
        if args.host_feed:
            # the hosts' feed: LeRobotDataset decodes video in the workers and applies LeRobot's CPU image transforms;
            # the host model resizes on the device (resize_with_pad), so the resize is on the device here too
            from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig

            host_ds = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta,
                                     image_transforms=ImageTransforms(ImageTransformsConfig(enable=True)))

            def host_to_engine(batch):
                images = []
                for cam in cameras[:3]:
                    x = batch[cam].to(torch.float32)  # [B, 3, H, W] in [0, 1]
                    if tuple(x.shape[-2:]) != (224, 224):
                        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
                    images.append((x * 2 - 1).to(torch.bfloat16).contiguous())
                return images, batch["action"].to(torch.float32)

            results["engine"]["host"] = fed_run(host_ds, host_to_engine, "LeRobotDataset + LeRobot CPU image transforms", args.seed + 2)
        trainer.close()
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"root": args.root, "cache": args.cache, "shape": shape, "cache_shape": list(cache_shape), "batch": args.batch,
                                "horizon": args.horizon, **results}) + "\n")
    print("BENCH_DATA_PATH_DONE")


if __name__ == "__main__":
    main()
