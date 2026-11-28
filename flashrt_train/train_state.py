"""A training run's state between two steps, saved to a directory and restored from it.

Between two steps a trainer's state is its trained parameters (those with a gradient), the optimizer's state of each
(AdamW's two moments and, under fp32 master weights, the master copy the stored value is the rounding of) and the
optimizer's step count. A trainer restored from them takes, given the same inputs and learning rates, the steps the
saving run would have taken, bit for bit (`tools/pi05/resume_check.py` checks this on one device and in a group).

The optimizer's state is addressed by parameter and byte, the same for any group. A trainer holds all of a state, or
its rank's slice of it once the optimizer is sharded (`Trainer.state_range`), and every rank of a data-parallel group
saves the bytes it holds into the same directory:

  state.rank<r>.bin    the bytes, back to back: rank r's range of every optimizer state; rank 0's also has the trained
                       parameters, which every rank holds alike
  state.rank<r>.json   the format, the group's size, the step count, what the file holds (kind, parameter, byte range,
                       offset in the file, CRC-32) and whatever the caller passes as `extra`

Because the files say which bytes they hold, the restoring group need not share the state the way the saving one
did: a rank reads the bytes it holds from whichever files have them (a sharded group's files restore a replicated
group or a single device, and the reverse).

The bytes go between the device and the file through one host buffer, so nothing is allocated on the device. Each
file is written under a temporary name and renamed when complete, the .json after the .bin. Committing the directory
as a whole (every rank done, then a marker or a rename) is the caller's, which holds the process group; so are the
learning-rate schedule, the data order and the random streams.
"""

from __future__ import annotations

import glob
import json
import os
import zlib

import numpy as np

FORMAT = "flashrt_train.state/1"
STATES = (("exp_avg", 0), ("exp_avg_sq", 1), ("master", 2))  # a state's name in the files, its number in the engine
CHUNK_BYTES = 64 << 20


def state_file(rank: int) -> str:
    return f"state.rank{rank}.bin"


def state_meta_file(rank: int) -> str:
    return f"state.rank{rank}.json"


def trained(trainer) -> list:
    """The parameters a run changes: those with a gradient."""
    return [p for p in trainer.params() if p.grad is not None]


def _held(trainer, p) -> list[tuple[str, int, int, int]]:
    """(name, engine number, begin, end) of the states of a parameter this trainer holds bytes of."""
    lo, hi = trainer.state_range(p.index)
    return [(kind, which, lo, hi) for kind, which in STATES if hi > lo and trainer.state_bytes(p.index, which)]


def save_training_state(trainer, directory: str, *, rank: int | None = None, extra: dict | None = None) -> dict:
    """Writes what this trainer holds of the run's state into `directory` as rank `rank`'s files (default: its rank in
    the group, 0 on one device) and returns the metadata it wrote. Every rank of a group calls it, between the same two
    steps; rank 0's files carry the parameters."""
    rank = max(0, trainer.comm_rank()) if rank is None else int(rank)
    os.makedirs(directory, exist_ok=True)
    buffer = np.empty(CHUNK_BYTES, dtype=np.uint8)
    pieces, sizes = [], {}
    path = os.path.join(directory, state_file(rank))
    with open(path + ".tmp", "wb") as f:
        def put(kind, name, lo, hi, read):
            offset, crc = f.tell(), 0
            for at in range(lo, hi, CHUNK_BYTES):
                view = buffer[: min(CHUNK_BYTES, hi - at)]
                read(view, at)
                crc = zlib.crc32(view, crc)
                f.write(view)
            pieces.append([kind, name, lo, hi, offset, crc])

        for p in trained(trainer):
            sizes[p.name] = {"value": p.nbytes}
            for kind, which in STATES:
                if trainer.state_bytes(p.index, which):
                    sizes[p.name][kind] = trainer.state_bytes(p.index, which)
            if rank == 0:
                put("value", p.name, 0, p.nbytes, lambda view, at, p=p: trainer.read_param_bytes(p.index, view, at))
            for kind, which, lo, hi in _held(trainer, p):
                put(kind, p.name, lo, hi, lambda view, at, p=p, which=which: trainer.read_state(p.index, which, view, at))
        nbytes = f.tell()
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    meta = {"format": FORMAT, "rank": rank, "world": max(1, trainer.comm_world()), "optimizer_steps": trainer.optimizer_steps,
            "bytes": nbytes, "sizes": sizes, "pieces": pieces, "extra": extra or {}}
    path = os.path.join(directory, state_meta_file(rank))
    with open(path + ".tmp", "w") as f:
        json.dump(meta, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    return meta


def read_training_state_meta(directory: str, rank: int | None = 0):
    """One rank's metadata, or with `rank=None` every rank's, in rank order. Raises where the directory does not hold
    one complete state: no files, another format, a rank missing, or ranks that stopped at different steps."""
    metas = []
    for path in sorted(glob.glob(os.path.join(directory, state_meta_file("*")))):
        with open(path) as f:
            metas.append(json.load(f))
    if not metas:
        raise ValueError(f"{directory}: no training state")
    metas.sort(key=lambda m: m["rank"])
    for m in metas:
        if m.get("format") != FORMAT:
            raise ValueError(f"{directory}: rank {m.get('rank')}'s state has format {m.get('format')!r}, not {FORMAT!r}")
    world = metas[0]["world"]
    if [m["rank"] for m in metas] != list(range(world)) or any(m["world"] != world for m in metas):
        raise ValueError(f"{directory}: the files of ranks {[m['rank'] for m in metas]}, saved by a group of {world}")
    if len({m["optimizer_steps"] for m in metas}) != 1 or any(m["sizes"] != metas[0]["sizes"] for m in metas):
        raise ValueError(f"{directory}: the ranks' files are not of the same step of the same run")
    for m in metas:
        size = os.path.getsize(os.path.join(directory, state_file(m["rank"])))
        if size != m["bytes"]:
            raise ValueError(f"{directory}: rank {m['rank']}'s file has {size} bytes, its metadata says {m['bytes']}")
    return metas if rank is None else metas[rank]


def _uncovered(spans, lo: int, hi: int) -> int:
    """The first byte of [lo, hi) that none of the (begin, end, ...) spans holds, or `hi`."""
    at = lo
    for span in sorted(spans):
        if span[0] > at or at >= hi:
            break
        at = max(at, min(hi, span[1]))
    return at


def load_training_state(trainer, directory: str, *, optimizer: bool = True, verify_crc: bool = True) -> dict:
    """Restores the state in `directory` into a trainer built the way the saving run's were (the same checkpoint and
    options; in a group, after `set_comm`) that has not stepped: the trained parameters, the bytes this trainer holds
    of every optimizer state, and the step count. Returns {"optimizer_steps", "world", "extra"} of the saved state.

    `optimizer=False`: the parameters alone, under a new optimizer (a warm start).
    `verify_crc`: every range read is checked against its CRC-32; a range this trainer needs part of is then read
    whole, which costs more reading only where the restoring group shares the state differently.

    The state must fit the trainer (the same trained parameters and state sizes, every needed byte present); that is
    checked before anything is written. A CRC mismatch is found while writing and leaves the trainer part restored."""
    metas = read_training_state_meta(directory, None)
    sizes, parameters = metas[0]["sizes"], trained(trainer)
    names = {p.name for p in parameters}
    if names != set(sizes):
        missing, unknown = sorted(names - set(sizes))[:3], sorted(set(sizes) - names)[:3]
        raise ValueError(f"{directory}: its parameters are not the trainer's trained ones (missing {missing}, unknown {unknown})")
    pieces = {}
    for m in metas:
        for kind, name, lo, hi, offset, crc in m["pieces"]:
            pieces.setdefault((kind, name), []).append((lo, hi, m["rank"], offset, crc))
    wanted = []  # (kind, parameter name, begin, end, writer)
    for p in parameters:
        if sizes[p.name]["value"] != p.nbytes:
            raise ValueError(f"{p.name}: {sizes[p.name]['value']} bytes in {directory}, {p.nbytes} in the trainer")
        wanted.append(("value", p.name, 0, p.nbytes, lambda view, at, p=p: trainer.write_param_bytes(p.index, view, at)))
    if optimizer:
        for p in parameters:
            have = {kind: trainer.state_bytes(p.index, which) for kind, which in STATES if trainer.state_bytes(p.index, which)}
            if have != {kind: n for kind, n in sizes[p.name].items() if kind != "value"}:
                raise ValueError(f"{p.name}: the optimizer states in {directory} are not this trainer's optimizer's")
            for kind, which, lo, hi in _held(trainer, p):
                wanted.append((kind, p.name, lo, hi, lambda view, at, p=p, which=which: trainer.write_state(p.index, which, view, at)))
    for kind, name, lo, hi, _ in wanted:
        at = _uncovered(pieces.get((kind, name), ()), lo, hi)
        if at < hi:
            raise ValueError(f"{directory}: bytes {at} to {hi} of {name}'s {kind} are in no rank's file")

    buffer = np.empty(CHUNK_BYTES, dtype=np.uint8)
    files = {m["rank"]: open(os.path.join(directory, state_file(m["rank"])), "rb") for m in metas}

    def read(rank, n):
        view = buffer[:n]
        if files[rank].readinto(view) != n:
            raise ValueError(f"{directory}: rank {rank}'s file is truncated")
        return view

    try:
        for kind, name, lo, hi, write in wanted:
            at = lo
            for plo, phi, rank, offset, crc in sorted(pieces[(kind, name)]):
                end = min(hi, phi)
                if end <= at:
                    continue
                if verify_crc:  # the whole range goes through the CRC; the part this trainer holds is written
                    files[rank].seek(offset)
                    seen = 0
                    for c0 in range(plo, phi, CHUNK_BYTES):
                        view = read(rank, min(CHUNK_BYTES, phi - c0))
                        seen = zlib.crc32(view, seen)
                        a, b = max(c0, at), min(c0 + len(view), end)
                        if b > a:
                            write(view[a - c0:b - c0], a)
                    if seen != crc:
                        raise ValueError(f"{directory}: bytes {plo} to {phi} of {name}'s {kind} in rank {rank}'s file fail their CRC")
                else:
                    files[rank].seek(offset + at - plo)
                    for c0 in range(at, end, CHUNK_BYTES):
                        write(read(rank, min(CHUNK_BYTES, end - c0)), c0)
                at = end
        if optimizer:
            trainer.optimizer_steps = metas[0]["optimizer_steps"]
        else:
            trainer.reset_optimizer_state()
    finally:
        for f in files.values():
            f.close()
    return {"optimizer_steps": metas[0]["optimizer_steps"], "world": metas[0]["world"], "extra": metas[0]["extra"]}
