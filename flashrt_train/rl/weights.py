"""A policy's parameters handed from one trainer to another through a file.

Where the improvement trains in one process and collects in another (`recap`: a supervised step over the whole model,
then rollouts on the policy schedule), what passes between them is every parameter's stored bytes, by name. The file
is the bytes back to back, with a JSON table of names, sizes, offsets and CRC-32s beside it; it holds no optimizer
state (`flashrt_train.train_state` keeps a run).
"""

from __future__ import annotations

import json
import os
import zlib

import numpy as np

FORMAT = "flashrt_train.weights/1"
CHUNK_BYTES = 64 << 20


def save(trainer, path: str, *, extra: dict | None = None) -> dict:
    """Every parameter of `trainer`, trained or not, into `path` (and `path`.json); returns the table."""
    buffer, table = np.empty(CHUNK_BYTES, dtype=np.uint8), {}
    with open(path + ".tmp", "wb") as f:
        for p in trainer.params():
            offset, crc = f.tell(), 0
            for at in range(0, p.nbytes, CHUNK_BYTES):
                view = buffer[: min(CHUNK_BYTES, p.nbytes - at)]
                trainer.read_param_bytes(p.index, view, at)
                crc = zlib.crc32(view, crc)
                f.write(view)
            table[p.name] = [offset, p.nbytes, crc]
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    meta = {"format": FORMAT, "parameters": table, "extra": extra or {}}
    with open(path + ".json.tmp", "w") as f:
        json.dump(meta, f)
    os.replace(path + ".json.tmp", path + ".json")
    return meta


def load(trainer, path: str) -> dict:
    """The file's parameters into `trainer`, which must have the same parameters of the same sizes (checked before
    anything is written). A trainer with an optimizer starts a new one over them. Returns the file's `extra`."""
    with open(path + ".json") as f:
        meta = json.load(f)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r}, not {FORMAT!r}")
    table, params = meta["parameters"], trainer.params()
    names = {p.name for p in params}
    if names != set(table):
        raise ValueError(f"{path}: its parameters are not the trainer's (missing {sorted(names - set(table))[:3]}, "
                         f"unknown {sorted(set(table) - names)[:3]})")
    for p in params:
        if table[p.name][1] != p.nbytes:
            raise ValueError(f"{p.name}: {table[p.name][1]} bytes in {path}, {p.nbytes} in the trainer")
    buffer = np.empty(CHUNK_BYTES, dtype=np.uint8)
    with open(path, "rb") as f:
        for p in params:
            offset, nbytes, crc = table[p.name]
            f.seek(offset)
            seen = 0
            for at in range(0, nbytes, CHUNK_BYTES):
                view = buffer[: min(CHUNK_BYTES, nbytes - at)]
                if f.readinto(view) != len(view):
                    raise ValueError(f"{path}: truncated in {p.name}")
                seen = zlib.crc32(view, seen)
                trainer.write_param_bytes(p.index, view, at)
            if seen != crc:
                raise ValueError(f"{path}: {p.name} fails its CRC")
    if getattr(trainer, "has_optimizer", False):
        trainer.reset_optimizer_state()
    return meta["extra"]
