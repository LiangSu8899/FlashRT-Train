"""The frame cache against the dataset it was built from: N random items from `CachedLeRobotDataset` (images as
float32 [0, 1], the dataset's form) and from `LeRobotDataset` with the same delta_timestamps, every key compared
bit for bit. A yes/no check; it prints the first difference it finds.

    python tools/data/check_frame_cache.py --root <dataset dir> --repo-id <id> --cache <cache dir> [--samples 64 --horizon 50]
"""

import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    from flashrt_train.data import CachedLeRobotDataset

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta = {"action": [t / meta.fps for t in range(args.horizon)]}
    reference = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta)
    cached = CachedLeRobotDataset(args.root, args.repo_id, args.cache, delta_timestamps=delta)
    if len(reference) != len(cached):
        print(f"[FAIL] lengths differ: dataset {len(reference)}, cache {len(cached)}")
        return 1
    g = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(cached), generator=g)[: args.samples].tolist()
    failures = 0
    compared = 0
    for idx in indices:
        a, b = reference[idx], cached[idx]
        keys = set(a) | set(b)
        for key in sorted(keys):
            if key not in a or key not in b:
                print(f"[FAIL] item {idx}: key {key!r} only in {'dataset' if key in a else 'cache'}")
                failures += 1
                continue
            va, vb = a[key], b[key]
            compared += 1
            if isinstance(va, torch.Tensor):
                if not isinstance(vb, torch.Tensor) or va.shape != vb.shape or va.dtype != vb.dtype or not torch.equal(va, vb):
                    diff = (va.float() - vb.float()).abs().max().item() if isinstance(vb, torch.Tensor) and va.shape == vb.shape else float("nan")
                    print(f"[FAIL] item {idx} key {key!r}: dataset {tuple(va.shape)} {va.dtype} vs cache {getattr(vb, 'shape', None)} {getattr(vb, 'dtype', None)}, max |diff| {diff}")
                    failures += 1
            elif va != vb:
                print(f"[FAIL] item {idx} key {key!r}: {va!r} vs {vb!r}")
                failures += 1
    print(f"compared {compared} values over {len(indices)} items, {len(meta.video_keys)} cameras, horizon {args.horizon}: "
          f"{'every one bit-identical' if failures == 0 else f'{failures} differences'}")
    print("FRAME_CACHE_CHECK", "PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
