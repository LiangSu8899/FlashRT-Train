"""A synthetic LeRobot-format dataset for measuring the data path (video decode, windows, transforms) without anyone's
recordings. The frames carry structure a codec has to work on (gradients, moving shapes, texture), the state and action
columns are smooth random walks, every frame has a task string. Written through LeRobot's own writer, so the layout,
the video encoder defaults (AV1, GOP 2, CRF 30 unless overridden) and the metadata are the library's.

Usage (with a LeRobot checkout on PYTHONPATH):
    python tools/hosts/lerobot/make_lerobot_synthetic.py --root /data/synth_pi05 --episodes 30 --frames 200 --fps 10 \
        --cameras 3 --height 224 --width 224 [--vcodec h264 --gop 2 --crf 23]
"""

import argparse
import math
import time

import numpy as np


def frame_image(rng, t, ep, height, width, texture):
    """A frame with a slow gradient background, two moving boxes, a disc, and fixed texture, uint8 HWC."""
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    phase = 0.05 * t + 0.7 * ep
    shape = (height, width)
    img = np.stack([
        np.broadcast_to(0.5 + 0.4 * np.sin(2 * math.pi * (x + 0.1 * phase)), shape),
        np.broadcast_to(0.5 + 0.4 * np.cos(2 * math.pi * (y - 0.07 * phase)), shape),
        0.5 + 0.3 * np.sin(2 * math.pi * (x + y + 0.03 * phase)),
    ], axis=-1).astype(np.float32)
    img = 0.75 * img + 0.25 * texture
    for k in range(2):  # moving boxes
        cx = int((0.2 + 0.6 * (0.5 + 0.5 * math.sin(0.11 * t + k * 2.1 + ep))) * width)
        cy = int((0.2 + 0.6 * (0.5 + 0.5 * math.cos(0.09 * t + k * 1.3 + ep))) * height)
        s = max(4, int(0.08 * min(height, width)))
        img[max(0, cy - s):cy + s, max(0, cx - s):cx + s] = (0.9, 0.2 + 0.3 * k, 0.1)
    cx = int((0.5 + 0.35 * math.sin(0.05 * t + ep)) * width)
    cy = int((0.5 + 0.35 * math.cos(0.04 * t + ep)) * height)
    yy, xx = np.ogrid[:height, :width]
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= (0.06 * min(height, width)) ** 2
    img[disc] = (0.1, 0.4, 0.9)
    img += rng.normal(0, 0.01, size=img.shape).astype(np.float32)  # sensor noise, small so the bitrate stays realistic
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory the dataset is written to")
    ap.add_argument("--repo-id", default="synthetic/pi05_cams")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--frames", type=int, default=200, help="frames per episode")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=224)
    ap.add_argument("--state-dim", type=int, default=32)
    ap.add_argument("--action-dim", type=int, default=32)
    ap.add_argument("--vcodec", default=None, help="LeRobot's default (libsvtav1) unless given; its names: h264, hevc, libaom-av1, libsvtav1, h264_nvenc ...")
    ap.add_argument("--gop", type=int, default=None, help="keyframe interval; LeRobot's default is 2")
    ap.add_argument("--crf", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-writer-threads", type=int, default=8)
    args = ap.parse_args()

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    encoder_kwargs = {k: v for k, v in (("vcodec", args.vcodec), ("g", args.gop), ("crf", args.crf)) if v is not None}
    encoder = RGBEncoderConfig(**encoder_kwargs)
    cameras = [f"observation.images.cam{c}" for c in range(args.cameras)]
    features = {cam: {"dtype": "video", "shape": (args.height, args.width, 3), "names": ["height", "width", "channels"]} for cam in cameras}
    features["observation.state"] = {"dtype": "float32", "shape": (args.state_dim,), "names": [f"s{i}" for i in range(args.state_dim)]}
    features["action"] = {"dtype": "float32", "shape": (args.action_dim,), "names": [f"a{i}" for i in range(args.action_dim)]}
    dataset = LeRobotDataset.create(args.repo_id, args.fps, features, root=args.root, robot_type="synthetic", use_videos=True,
                                    image_writer_threads=args.image_writer_threads, rgb_encoder=encoder)
    rng = np.random.default_rng(args.seed)
    texture = rng.random((args.height, args.width, 3), dtype=np.float32)
    t0 = time.perf_counter()
    for ep in range(args.episodes):
        state = rng.normal(0, 1, args.state_dim).astype(np.float32)
        action = rng.normal(0, 1, args.action_dim).astype(np.float32)
        for t in range(args.frames):
            state = state + 0.05 * rng.normal(0, 1, args.state_dim).astype(np.float32)
            action = 0.9 * action + 0.1 * rng.normal(0, 1, args.action_dim).astype(np.float32)
            frame = {cam: frame_image(rng, t, ep + 7 * c, args.height, args.width, texture) for c, cam in enumerate(cameras)}
            frame["observation.state"] = state.copy()
            frame["action"] = action.copy()
            frame["task"] = f"pick up object {ep % 5} and place it in the bin"
            dataset.add_frame(frame)
        dataset.save_episode()
        print(f"episode {ep + 1}/{args.episodes} written, {time.perf_counter() - t0:.0f} s", flush=True)
    dataset.finalize()
    print(f"SYNTHETIC_DONE root={args.root} episodes={args.episodes} frames={args.frames} cameras={args.cameras} "
          f"{args.height}x{args.width} fps={args.fps} encoder={encoder.vcodec} g={encoder.g} crf={encoder.crf}")


if __name__ == "__main__":
    main()
