"""Throughput of the LeRobot data path (what openpi's PyTorch trainer and LeRobot's own trainer feed the step from):
`LeRobotDataset` with an action window of `--horizon` frames, through `torch.utils.data.DataLoader`, samples per second
against worker count, with the time of one sample split into video decode, the rest of the item, and image transforms.

Single process (`--workers 0`) gives the split; the worker sweep gives the throughput a machine's CPUs deliver, to be
read against the engine's step rate (`--engine-step-ms` at the same batch: how many devices this data path feeds).

Usage (LeRobot checkout on PYTHONPATH):
    python tools/hosts/lerobot/bench_dataloader_lerobot.py --root /data/synth_pi05 --repo-id synthetic/pi05_cams --batch 8 \
        --workers 0 1 4 8 16 32 --samples 256 [--transforms] [--engine-step-ms 624] [--json out.jsonl]
"""

import argparse
import json
import os
import statistics
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="synthetic/pi05_cams")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 4, 8, 16])
    ap.add_argument("--samples", type=int, default=256, help="samples drawn per worker setting (after a warm-up batch)")
    ap.add_argument("--horizon", type=int, default=50, help="action window (openpi's action_horizon)")
    ap.add_argument("--transforms", action="store_true", help="apply LeRobot's ImageTransforms (enable=True) per sample on the CPU")
    ap.add_argument("--video-backend", default=None, help="pyav | torchcodec; LeRobot's default picks torchcodec when it loads")
    ap.add_argument("--engine-step-ms", type=float, default=None, help="the engine's step time at --batch, for the devices-fed reading")
    ap.add_argument("--json", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from lerobot.datasets import dataset_reader, video_utils
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    torch.manual_seed(args.seed)
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    fps = meta.fps
    delta = {"action": [t / fps for t in range(args.horizon)]}
    image_transforms = None
    if args.transforms:
        from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig

        image_transforms = ImageTransforms(ImageTransformsConfig(enable=True))
    dataset = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta, image_transforms=image_transforms,
                             video_backend=args.video_backend)
    cameras = list(meta.video_keys)
    backend_name = getattr(dataset, "video_backend", None) or getattr(dataset, "_video_backend", None)
    print(f"dataset {args.repo_id}: {meta.total_episodes} episodes, {meta.total_frames} frames, {len(cameras)} cameras "
          f"{meta.features[cameras[0]]['shape'] if cameras else ''}, fps {fps}, backend {backend_name}, "
          f"horizon {args.horizon}, transforms {'on' if image_transforms else 'off'}; cpus {os.cpu_count()}", flush=True)
    info = {k: meta.info.get(k) for k in ("codebase_version", "video_path") if k in meta.info}
    enc = {}
    for key in cameras[:1]:
        vinfo = meta.features[key].get("info") or {}
        enc = {k: vinfo.get(k) for k in ("video.codec", "video.pix_fmt", "video.fps", "video.height", "video.width") if k in vinfo}
    print(f"info {info} encoding {enc}", flush=True)

    # ---- single-process split: decode time via the library's decode function, transforms separately
    decode_time = [0.0]
    original_decode = video_utils.decode_video_frames

    def timed_decode(*a, **k):
        t = time.perf_counter()
        out = original_decode(*a, **k)
        decode_time[0] += time.perf_counter() - t
        return out

    # the reader binds the function by name at import: patch where it is looked up
    patched = [m for m in (dataset_reader, video_utils) if hasattr(m, "decode_video_frames")]
    for m in patched:
        m.decode_video_frames = timed_decode
    plain = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta, video_backend=args.video_backend)
    g = torch.Generator().manual_seed(args.seed)
    n_split = min(64, len(plain))
    idx = torch.randperm(len(plain), generator=g)[:n_split].tolist()
    for i in idx[:4]:
        plain[i]  # warm the file handles / caches
    decode_time[0] = 0.0
    t0 = time.perf_counter()
    items = [plain[i] for i in idx]
    item_total = time.perf_counter() - t0
    tf_total = 0.0
    if image_transforms is not None:
        t1 = time.perf_counter()
        for item in items:
            for cam in cameras:
                image_transforms(item[cam])
        tf_total = time.perf_counter() - t1
    for m in patched:
        m.decode_video_frames = original_decode
    per = {"item_ms": 1e3 * item_total / n_split, "decode_ms": 1e3 * decode_time[0] / n_split,
           "other_ms": 1e3 * (item_total - decode_time[0]) / n_split, "transforms_ms": 1e3 * tf_total / n_split}
    frames_per_sample = sum(int(items[0][cam].shape[0]) if items[0][cam].dim() == 4 else 1 for cam in cameras)
    print(f"one sample, single process: {per['item_ms']:.1f} ms = video decode {per['decode_ms']:.1f} ({frames_per_sample} frames, "
          f"{1e3 * decode_time[0] / max(1, n_split * frames_per_sample):.2f} ms/frame) + rest {per['other_ms']:.1f}"
          + (f"; image transforms {per['transforms_ms']:.1f} ms per sample on the CPU" if image_transforms is not None else ""), flush=True)

    # ---- worker sweep
    results = []
    for workers in args.workers:
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=workers,
                                             pin_memory=True, persistent_workers=workers > 0, drop_last=True,
                                             prefetch_factor=4 if workers > 0 else None, generator=torch.Generator().manual_seed(args.seed))
        it = iter(loader)
        next(it)  # warm-up (worker start, first decode)
        batches = max(1, args.samples // args.batch)
        times = []
        t_start = time.perf_counter()
        for _ in range(batches):
            t = time.perf_counter()
            next(it)
            times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - t_start
        samples_per_s = batches * args.batch / elapsed
        row = {"workers": workers, "batch": args.batch, "batches": batches, "samples_per_s": samples_per_s,
               "frames_per_s": samples_per_s * frames_per_sample, "batch_ms_median": 1e3 * statistics.median(times),
               "batch_ms_max": 1e3 * max(times)}
        line = (f"workers {workers:3d}: {samples_per_s:7.1f} samples/s ({row['frames_per_s']:.0f} frames/s), "
                f"batch of {args.batch} median {row['batch_ms_median']:.0f} ms max {row['batch_ms_max']:.0f} ms")
        if args.engine_step_ms:
            needed = args.batch / (args.engine_step_ms / 1e3)
            row["engine_samples_per_s"] = needed
            row["devices_fed"] = samples_per_s / needed
            line += f"; engine needs {needed:.1f} samples/s per device -> feeds {row['devices_fed']:.2f} devices"
        print(line, flush=True)
        results.append(row)
        del it, loader
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"root": args.root, "repo_id": args.repo_id, "encoding": enc, "backend": getattr(dataset, "video_backend", None) or getattr(dataset, "_video_backend", None),
                                "transforms": bool(image_transforms), "horizon": args.horizon, "frames_per_sample": frames_per_sample,
                                "single_process_ms": per, "sweep": results}) + "\n")
    print("BENCH_DATALOADER_DONE")


if __name__ == "__main__":
    main()
