"""Decode a LeRobot dataset's videos once into flat uint8 frame files.

A LeRobot dataset stores each camera as video (AV1 by default, GOP 2). Training samples frames at random across
episodes, so every sample pays a container open, a seek and a decode per camera, on the CPU, in a DataLoader worker.
The cache decodes every video sequentially once (the cheap order) and writes the frames as one flat
`[total_frames, H, W, 3]` uint8 file per camera, indexed by the dataset's own frame index. A 224x224 frame is 150 KB;
a million frames are 150 GB, which a local NVMe holds and serves at any training rate. Frames are written and read with
positional I/O (`pwrite`/`pread`), not memory maps: on a FUSE network share mmap writeback stalls for hours, positional
writes stream. Put the cache on a local disk anyway; that is where the random reads are free. The frames are the library's own
decoded pixels (the same decoder, the same timestamps), so a sample read from the cache is the sample the dataset
would have returned, byte for byte (tools/data/check_frame_cache.py is that check).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

INDEX_NAME = "index.json"


def _episode_rows(meta) -> list[dict[str, Any]]:
    rows = []
    for ep_idx in range(meta.total_episodes):
        ep = meta.episodes[ep_idx]
        rows.append({"episode_index": int(ep["episode_index"]), "from": int(ep["dataset_from_index"]), "to": int(ep["dataset_to_index"]),
                     **{f"videos/{key}/from_timestamp": float(ep[f"videos/{key}/from_timestamp"]) for key in meta.video_keys}})
    return rows


_META_CACHE: dict[tuple[str, str], Any] = {}


def _metadata(root: str, repo_id: str):
    key = (root, repo_id)
    if key not in _META_CACHE:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        _META_CACHE[key] = LeRobotDatasetMetadata(repo_id, root=root)
    return _META_CACHE[key]


def _decode_task(args: tuple) -> tuple[str, int, int, float]:
    """One (camera, episode): decode its frames in order and write them into the camera's cache file."""
    root, repo_id, cache_dir, camera, ep_idx, backend, size = args
    import torch
    from lerobot.datasets.video_utils import decode_video_frames

    torch.set_num_threads(1)  # one decode per process; the pool is the parallelism
    meta = _metadata(root, repo_id)
    ep = meta.episodes[ep_idx]
    start, end = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    offset = float(ep[f"videos/{camera}/from_timestamp"])
    fps = meta.fps
    timestamps = [offset + i / fps for i in range(end - start)]
    video_path = Path(root) / meta.get_video_file_path(ep_idx, camera)
    t0 = time.perf_counter()
    frames = decode_video_frames(video_path, timestamps, 1e-4, backend, return_uint8=True)  # [T, 3, H, W] uint8
    if frames.shape[0] != end - start:
        raise RuntimeError(f"{video_path}: decoded {frames.shape[0]} frames for {end - start} timestamps")
    if size is not None and tuple(frames.shape[-2:]) != tuple(size):
        frames = torch.nn.functional.interpolate(frames.float(), size=tuple(size), mode="bilinear", antialias=True, align_corners=False)
        frames = frames.round().clamp(0, 255).to(torch.uint8)
    hwc = np.ascontiguousarray(frames.permute(0, 2, 3, 1).numpy())
    index = json.loads((Path(cache_dir) / INDEX_NAME).read_text())
    shape = tuple(index["cameras"][camera]["shape"])
    if tuple(hwc.shape[1:]) != shape[1:]:
        raise RuntimeError(f"{video_path}: frames {hwc.shape[1:]} do not match the cache shape {shape[1:]}")
    frame_bytes = int(np.prod(shape[1:]))
    _pwrite_all(Path(cache_dir) / index["cameras"][camera]["file"], hwc, start * frame_bytes)
    return camera, ep_idx, end - start, time.perf_counter() - t0


_WRITE_CHUNK = 64 << 20


def _pwrite_all(path: Path, array: np.ndarray, offset: int) -> None:
    """Write a contiguous uint8 array at a byte offset with positional writes (no mmap, no shared file position)."""
    view = memoryview(array.reshape(-1))
    fd = os.open(path, os.O_WRONLY)
    try:
        pos = 0
        while pos < len(view):
            n = os.pwrite(fd, view[pos:pos + _WRITE_CHUNK], offset + pos)
            if n <= 0:
                raise OSError(f"short write to {path} at {offset + pos}")
            pos += n
    finally:
        os.close(fd)


def build_frame_cache(root: str | os.PathLike, repo_id: str, cache_dir: str | os.PathLike, *, cameras: list[str] | None = None,
                      size: tuple[int, int] | None = None, workers: int = 8, backend: str | None = None, verbose: bool = True) -> dict[str, Any]:
    """Decode every camera of the dataset at `root` into `cache_dir`; returns the index written there.

    `size` (height, width) resizes the frames (bilinear, antialiased) while decoding; None keeps the stored size.
    `backend` is LeRobot's video backend name (None: its default). Re-running on an existing complete cache is a no-op.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.utils.import_utils import get_safe_default_video_backend

    root, cache_dir = Path(root), Path(cache_dir)
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    backend = backend or get_safe_default_video_backend()  # resolved once; a worker must not probe decoders per call
    cameras = list(cameras or meta.video_keys)
    if not cameras:
        raise ValueError("the dataset has no video keys")
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / INDEX_NAME
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index.get("complete") and set(index["cameras"]) >= set(cameras):
            if verbose:
                print(f"frame cache at {cache_dir} is complete ({index['total_frames']} frames); nothing to do")
            return index
    episodes = _episode_rows(meta)
    total = int(meta.total_frames)
    index = {
        "source": {"root": str(root), "repo_id": repo_id, "codebase_version": meta.info.get("codebase_version"), "fps": meta.fps,
                   "total_episodes": meta.total_episodes, "total_frames": total},
        "decoder": backend, "resize": list(size) if size else None, "complete": False,
        "total_frames": total, "episodes": episodes, "cameras": {},
    }
    for camera in cameras:
        src_shape = list(meta.features[camera]["shape"])  # [H, W, 3]
        height, width = (size if size else (src_shape[0], src_shape[1]))
        file = f"{camera}.u8"
        index["cameras"][camera] = {"file": file, "shape": [total, int(height), int(width), 3], "source_shape": src_shape}
        with open(cache_dir / file, "wb") as f:  # sized up front (sparse), filled by the workers with positional writes
            f.truncate(total * int(height) * int(width) * 3)
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    tasks = [(str(root), repo_id, str(cache_dir), camera, ep_idx, backend, size) for camera in cameras for ep_idx in range(meta.total_episodes)]
    t0 = time.perf_counter()
    done_frames, decode_seconds = 0, 0.0
    ctx = mp.get_context("fork")  # the workers inherit the imports; nothing CUDA is initialized here
    with ctx.Pool(max(1, workers)) as pool:
        for i, (_camera, _ep_idx, n, seconds) in enumerate(pool.imap_unordered(_decode_task, tasks), 1):
            done_frames += n
            decode_seconds += seconds
            if verbose and (i % max(1, len(tasks) // 10) == 0 or i == len(tasks)):
                print(f"  {i}/{len(tasks)} videos, {done_frames} frames, {time.perf_counter() - t0:.0f} s wall, "
                      f"{done_frames / max(1e-9, decode_seconds):.0f} frames/s per worker", flush=True)
    index.update({"complete": True, "frames_decoded": done_frames, "build_wall_seconds": time.perf_counter() - t0,
                  "decode_frames_per_second_per_worker": done_frames / max(1e-9, decode_seconds), "workers": workers})
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    if verbose:
        bytes_total = sum(int(np.prod(c["shape"])) for c in index["cameras"].values())
        print(f"frame cache complete: {done_frames} frames of {len(cameras)} cameras in {index['build_wall_seconds']:.0f} s, "
              f"{bytes_total / 2**30:.1f} GiB at {cache_dir}")
    return index


class FrameCache:
    """Read side of the cache: frames by dataset index, per camera, as uint8 [n, H, W, 3] arrays read with `pread`."""

    def __init__(self, cache_dir: str | os.PathLike):
        self.dir = Path(cache_dir)
        self.index = json.loads((self.dir / INDEX_NAME).read_text())
        if not self.index.get("complete"):
            raise RuntimeError(f"frame cache at {self.dir} is incomplete; rebuild it")
        self.cameras = list(self.index["cameras"])
        self._fds: dict[str, int] = {}

    def _fd(self, camera: str) -> int:
        fd = self._fds.get(camera)
        if fd is None:
            fd = os.open(self.dir / self.index["cameras"][camera]["file"], os.O_RDONLY)
            self._fds[camera] = fd
        return fd

    def shape(self, camera: str) -> tuple[int, int, int]:
        return tuple(self.index["cameras"][camera]["shape"][1:])

    def frame(self, camera: str, index: int) -> np.ndarray:
        shape = self.shape(camera)
        nbytes = int(np.prod(shape))
        index = int(index)
        if not 0 <= index < self.total_frames:
            raise IndexError(f"frame {index} outside the cache ({self.total_frames} frames)")
        buf = bytearray(nbytes)  # writable, so torch.from_numpy takes it without a copy
        got = os.preadv(self._fd(camera), [buf], index * nbytes)
        if got != nbytes:
            raise OSError(f"short read of frame {index} from {camera}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(shape)

    def frames(self, camera: str, indices) -> np.ndarray:
        return np.stack([self.frame(camera, i) for i in np.asarray(indices).reshape(-1)])

    @property
    def total_frames(self) -> int:
        return int(self.index["total_frames"])

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self):  # DataLoader workers open their own descriptors
        return {"dir": self.dir, "index": self.index, "cameras": self.cameras, "_fds": {}}

    def __setstate__(self, state):
        self.__dict__.update(state)
