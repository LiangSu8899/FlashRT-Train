"""A LeRobot dataset read through the frame cache: the same items `LeRobotDataset` returns (frames, windowed columns
with their `_is_pad` masks, the scalar columns, the task string), with the frames taken from the cache instead of
decoded per sample. The non-video columns come straight from the dataset's parquet files; the window and padding
rule is LeRobot's (positions clamped to the episode, a mask where they fell outside).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .frame_cache import FrameCache

_SCALAR_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


class CachedLeRobotDataset(torch.utils.data.Dataset):
    """`__getitem__` returns, like LeRobotDataset: `<camera>` float32 [3, H, W] in [0, 1] (or uint8 [3, H, W] with
    `uint8_images=True`, the form a GPU augmentation wants), `<key>` [len(deltas), D] for every key in
    `delta_timestamps` with `<key>_is_pad` bool, the other columns as 0-d tensors, and `task` as a string.
    """

    def __init__(self, root: str | os.PathLike, repo_id: str, cache_dir: str | os.PathLike, *, delta_timestamps: dict[str, list[float]] | None = None,
                 uint8_images: bool = False, cameras: list[str] | None = None):
        import pyarrow.parquet as pq
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        self.root = Path(root)
        self.repo_id = repo_id
        self.meta = LeRobotDatasetMetadata(repo_id, root=self.root)
        self.cache = FrameCache(cache_dir)
        self.cameras = list(cameras or self.meta.video_keys)
        missing = [c for c in self.cameras if c not in self.cache.cameras]
        if missing:
            raise ValueError(f"frame cache lacks cameras {missing}")
        self.fps = self.meta.fps
        self.uint8_images = uint8_images
        # the frame table: every non-video column of every data file, in dataset-index order
        columns = [k for k in self.meta.features if k not in self.meta.video_keys and self.meta.features[k]["dtype"] not in ("video", "image")]
        files = sorted({str(self.root / self.meta.get_data_file_path(ep)) for ep in range(self.meta.total_episodes)})
        tables = [pq.read_table(f, columns=columns) for f in files]
        import pyarrow as pa

        table = pa.concat_tables(tables)
        order = np.argsort(np.asarray(table.column("index")), kind="stable")
        self.columns: dict[str, np.ndarray] = {}
        for name in columns:
            col = table.column(name)
            if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type) or pa.types.is_large_list(col.type):
                arr = np.stack([np.asarray(v, dtype=np.float32) for v in col.to_pylist()])
            else:
                arr = np.asarray(col)
            self.columns[name] = arr[order]
        self.total = len(self.columns["index"])
        if self.total != self.meta.total_frames or self.total != self.cache.total_frames:
            raise RuntimeError(f"frame count mismatch: parquet {self.total}, metadata {self.meta.total_frames}, cache {self.cache.total_frames}")
        self.episode_bounds = {int(ep["episode_index"]): (int(ep["from"]), int(ep["to"])) for ep in self.cache.index["episodes"]}
        self.delta_indices = {key: np.asarray([round(t * self.fps) for t in deltas], dtype=np.int64)
                              for key, deltas in (delta_timestamps or {}).items()}
        self.tasks = self.meta.tasks  # a DataFrame indexed by task string with a task_index column

    def __len__(self) -> int:
        return self.total

    def task_name(self, task_index: int) -> str:
        return str(self.tasks.iloc[int(task_index)].name)

    def window(self, idx: int, key: str) -> tuple[np.ndarray, np.ndarray]:
        """LeRobot's delta window: positions clamped to the episode's rows, a mask of the padded positions."""
        ep = int(self.columns["episode_index"][idx])
        start, end = self.episode_bounds[ep]
        positions = idx + self.delta_indices[key]
        pad = (positions < start) | (positions >= end)
        return np.clip(positions, start, end - 1), pad

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {}
        for name, arr in self.columns.items():
            if name in self.delta_indices:
                positions, pad = self.window(idx, name)
                item[name] = torch.from_numpy(np.ascontiguousarray(arr[positions]))
                item[f"{name}_is_pad"] = torch.from_numpy(pad)
            else:
                item[name] = torch.as_tensor(arr[idx])
        for camera in self.cameras:
            hwc = self.cache.frame(camera, idx)  # uint8 [H, W, 3]
            chw = torch.from_numpy(np.ascontiguousarray(hwc)).permute(2, 0, 1)
            item[camera] = chw if self.uint8_images else chw.float() / 255.0
        item["task"] = self.task_name(item["task_index"])
        return item
