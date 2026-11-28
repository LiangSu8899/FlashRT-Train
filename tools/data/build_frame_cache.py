"""Build the decoded-frame cache of a LeRobot dataset (flashrt_train.data.build_frame_cache).

    python tools/data/build_frame_cache.py --root <dataset dir> --repo-id <id> --cache <cache dir> [--size 224 224] [--workers 16]
"""

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=None, metavar=("HEIGHT", "WIDTH"), help="resize while decoding (bilinear, antialiased)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backend", default=None, help="LeRobot video backend (pyav | torchcodec); default: the library's choice")
    ap.add_argument("--cameras", nargs="*", default=None)
    args = ap.parse_args()
    from flashrt_train.data import build_frame_cache

    index = build_frame_cache(args.root, args.repo_id, args.cache, cameras=args.cameras, size=tuple(args.size) if args.size else None,
                              workers=args.workers, backend=args.backend)
    summary = {k: index.get(k) for k in ("total_frames", "frames_decoded", "build_wall_seconds", "decode_frames_per_second_per_worker", "workers", "decoder", "resize")}
    print("FRAME_CACHE_DONE", json.dumps(summary))


if __name__ == "__main__":
    main()
