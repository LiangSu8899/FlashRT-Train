"""The public LIBERO demonstrations (LeRobot format, `physical-intelligence/libero`) as this package's experience.

A dataset episode is one parquet file: per frame the agent view and the wrist view (256 x 256, already rotated as the
policies are trained on them) and the 7-dim action taken. The frames are resized the way the simulator's server
resizes its own (`server.py`), so a demonstration frame and a rollout frame are the same kind of observation.
"""

from __future__ import annotations

import io
import json
import os

import numpy as np

ENV_ACTION_DIM = 7


def index(root: str) -> list[dict]:
    """The dataset's episodes: {"episode", "task" (its text), "length"}, from meta/episodes.jsonl."""
    out = []
    with open(os.path.join(root, "meta", "episodes.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            out.append({"episode": int(e["episode_index"]), "task": e["tasks"][0], "length": int(e["length"])})
    return out


def episode_path(root: str, episode: int) -> str:
    return os.path.join(root, "data", f"chunk-{episode // 1000:03d}", f"episode_{episode:06d}.parquet")


def read_episode(path: str, size: int = 224):
    """(frames, actions): per view uint8 [T, size, size, 3], and float32 [T, 7]."""
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path, columns=["image", "wrist_image", "actions"])

    def view(name):
        frames = []
        for cell in table.column(name).to_pylist():
            img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
            if img.size != (size, size):
                img = img.resize((size, size), resample=Image.BILINEAR)
            frames.append(np.asarray(img))
        return np.stack(frames)

    actions = np.asarray(table.column("actions").to_pylist(), dtype=np.float32)
    return {"image": view("image"), "wrist_image": view("wrist_image")}, actions


def action_statistics(norm_stats: str):
    """(q01, q99) of the 7 action dimensions from an openpi norm_stats.json of this dataset."""
    with open(norm_stats) as f:
        stats = json.load(f)["norm_stats"]["actions"]
    return (np.asarray(stats["q01"], dtype=np.float32)[:ENV_ACTION_DIM], np.asarray(stats["q99"], dtype=np.float32)[:ENV_ACTION_DIM])


def model_actions(actions: np.ndarray, q01: np.ndarray, q99: np.ndarray, action_dim: int) -> np.ndarray:
    """The model's normalized actions [..., action_dim] from the environment's [..., 7]: the quantile normalization
    the policy's `env_actions` inverts, the dimensions past the environment's zero."""
    out = np.zeros((*actions.shape[:-1], action_dim), dtype=np.float32)
    out[..., :ENV_ACTION_DIM] = (actions - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    return out
