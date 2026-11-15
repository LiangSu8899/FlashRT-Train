"""Collected experience on disk: episodes of frames and of the actions taken at them.

The improvement that learns from stored experience (`recap`) reads the same data several times, from several
processes: a value function is fitted to it, every frame is labeled, a policy is trained on it, and the next
iteration's episodes are added. A set is a directory:

  frames.<camera>.u8   the camera's frames, uint8, back to back in the order the episodes were added
  action.f32           the action taken at every frame, float32
  episodes.json        the frame shape, the action size and, per episode, its task, length, outcome and source

The writer appends an episode at a time with plain sequential writes; a set is complete once `close` has written
episodes.json. `Experience` joins sets and reads frames through read-only maps, so a reader holds the rows it asks
for and nothing else: put the sets on a local disk.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import numpy as np


class Writer:
    def __init__(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.directory, self.episodes, self.files = directory, [], {}
        self.frame_shape, self.action_dim, self.frames = None, None, 0

    def add(self, frames: dict, actions, *, task: int, success: bool, source: str, **extra) -> None:
        """One episode: per camera uint8 [T, H, W, 3], and the actions [T, A] taken at those frames."""
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        length = len(actions)
        if self.frame_shape is None:
            first = next(iter(frames.values()))
            self.frame_shape, self.action_dim = list(first.shape[1:]), int(actions.shape[1])
            self.files = {name: open(os.path.join(self.directory, f"frames.{name}.u8"), "wb") for name in frames}
            self.files[None] = open(os.path.join(self.directory, "action.f32"), "wb")
        if set(frames) != set(self.files) - {None} or actions.shape[1:] != (self.action_dim,):
            raise ValueError("an episode of other cameras or another action size than the set's")
        for name, block in frames.items():
            block = np.ascontiguousarray(block, dtype=np.uint8)
            if list(block.shape) != [length, *self.frame_shape]:
                raise ValueError(f"{name}: frames of shape {block.shape}, the episode has {length} of {self.frame_shape}")
            self.files[name].write(memoryview(block))
        self.files[None].write(memoryview(actions))
        self.episodes.append({"task": int(task), "length": length, "success": bool(success), "source": source, **extra})
        self.frames += length

    def close(self) -> None:
        for f in self.files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        meta = {"frame_shape": self.frame_shape, "action_dim": self.action_dim, "cameras": [n for n in self.files if n is not None],
                "frames": self.frames, "episodes": self.episodes}
        path = os.path.join(self.directory, "episodes.json")
        with open(path + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(path + ".tmp", path)


class Experience:
    """Sets joined in the order given. A frame is addressed by its place in that order; `episodes` lists every
    episode with `first`, the place of its first frame."""

    def __init__(self, directories: Sequence[str]):
        self.sets, self.episodes, offsets = [], [], [0]
        for directory in directories:
            with open(os.path.join(directory, "episodes.json")) as f:
                meta = json.load(f)
            n, shape = meta["frames"], tuple(meta["frame_shape"])
            maps = {name: np.memmap(os.path.join(directory, f"frames.{name}.u8"), dtype=np.uint8, mode="r", shape=(n, *shape))
                    for name in meta["cameras"]} if n else {}
            action = np.fromfile(os.path.join(directory, "action.f32"), dtype=np.float32).reshape(n, meta["action_dim"])
            self.sets.append((maps, action))
            at = offsets[-1]
            for e in meta["episodes"]:
                self.episodes.append({**e, "first": at, "set": len(self.sets) - 1})
                at += e["length"]
            if at - offsets[-1] != n:
                raise ValueError(f"{directory}: {n} frames, its episodes have {at - offsets[-1]}")
            offsets.append(at)
        self.offsets = np.asarray(offsets)
        self.n = int(offsets[-1])
        self.task, self.episode = np.empty(self.n, dtype=np.int64), np.empty(self.n, dtype=np.int64)
        self.step, self.last = np.empty(self.n, dtype=np.int64), np.empty(self.n, dtype=np.int64)
        for i, e in enumerate(self.episodes):
            rows = slice(e["first"], e["first"] + e["length"])
            self.task[rows], self.episode[rows] = e["task"], i
            self.step[rows] = np.arange(e["length"])
            self.last[rows] = e["first"] + e["length"] - 1
        self.cameras = list(self.sets[0][0]) if self.sets and self.sets[0][0] else []

    def _place(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        which = np.searchsorted(self.offsets, rows, side="right") - 1
        return rows, which

    def frames(self, rows) -> dict:
        """Per camera, uint8 [len(rows), H, W, 3] of the frames `rows`, in the order asked."""
        rows, which = self._place(rows)
        out = {}
        for name in self.cameras:
            block = np.empty((len(rows), *self.sets[0][0][name].shape[1:]), dtype=np.uint8)
            for k in np.argsort(rows, kind="stable"):  # in the files' order
                block[k] = self.sets[which[k]][0][name][rows[k] - self.offsets[which[k]]]
            out[name] = block
        return out

    def actions(self, rows) -> np.ndarray:
        rows, which = self._place(rows)
        return np.stack([self.sets[w][1][r - self.offsets[w]] for r, w in zip(rows, which)]) if len(rows) else np.empty((0, 0), np.float32)

    def action_chunks(self, rows, horizon: int) -> np.ndarray:
        """[len(rows), horizon, A]: the actions taken from each frame on. Past its episode's end a chunk repeats the
        episode's last action, as a dataset loader that clamps the index does."""
        rows = np.asarray(rows, dtype=np.int64)
        ahead = np.minimum(rows[:, None] + np.arange(horizon)[None, :], self.last[rows][:, None])
        return self.actions(ahead.reshape(-1)).reshape(len(rows), horizon, -1)
