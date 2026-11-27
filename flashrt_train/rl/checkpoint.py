"""A checkpoint the loop resumes from on the same bits.

What a run is, between two iterations: the trained parameters as stored, the optimizer's state of each (AdamW's two
moments and, with fp32 master weights, the master copy the stored value is the rounding of), the optimizer's step
count, the critic and its optimizer, and the number of the next iteration. The rollout's draws are addressed
(`draws.Draws`), so there is no generator state to keep: a run resumed at iteration k collects what the uninterrupted
run collected at iteration k.

The file is a safetensors container: a JSON header, then the tensors' bytes back to back. Every parameter's value is a
tensor of the parameter's dtype and shape under `value/<name>`; its optimizer states are byte tensors under
`exp_avg/<name>`, `exp_avg_sq/<name>` and `master/<name>`; the critic's tensors are `critic/<state>/<index>`; the
counts and the caller's `extra` are in the header's metadata. The bytes go between the device and the file through one
small host buffer (`Trainer.read_param_bytes`, `Trainer.read_state`), a range at a time: nothing is allocated on the
device and the host never holds more than that buffer.

This is one process's whole state. A rank of a data-parallel group with a sharded optimizer holds a slice of every
state (`Trainer.state_range`), and its checkpoint is the group's to assemble; `save` refuses it.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np

FORMAT = "flashrt_train.rl.checkpoint/2"
STATES = (("exp_avg", 0), ("exp_avg_sq", 1), ("master", 2))
CRITIC_STATES = (("values", 0), ("exp_avg", 1), ("exp_avg_sq", 2))
CHUNK_BYTES = 64 << 20
SAFETENSORS_DTYPE = {"bf16": "BF16", "f32": "F32"}


def _pieces(trainer, trained):
    """(entry name, bytes, reader(buffer, offset), writer(buffer, offset), dtype, shape) of everything the trainer holds."""
    out = []
    for p in trained:
        dtype, shape = SAFETENSORS_DTYPE.get(getattr(p, "dtype", None), "U8"), list(getattr(p, "shape", ()) or ())
        if dtype == "U8" or not shape:
            dtype, shape = "U8", [p.nbytes]
        out.append((f"value/{p.name}", p.nbytes, lambda b, at, p=p: trainer.read_param_bytes(p.index, b, at),
                    lambda b, at, p=p: trainer.write_param_bytes(p.index, b, at), dtype, shape))
        for name, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if nbytes:
                if trainer.state_range(p.index) != (0, nbytes):
                    raise ValueError(f"{p.name}: this trainer holds a slice of the optimizer's state (a sharded rank)")
                out.append((f"{name}/{p.name}", nbytes, lambda b, at, p=p, which=which: trainer.read_state(p.index, which, b, at),
                            lambda b, at, p=p, which=which: trainer.write_state(p.index, which, b, at), "U8", [nbytes]))
    return out


def save(path, trainer, trained, value_head, iteration: int, extra: dict | None = None) -> None:
    """Writes the state before iteration `iteration` to `path` (through a temporary file, so an interrupted write
    leaves the previous checkpoint in place)."""
    pieces = _pieces(trainer, trained)
    critic = [(f"critic/{name}/{i}", t) for name, which in CRITIC_STATES for i, t in enumerate(value_head.read(which))]
    header, at = {}, 0
    for name, nbytes, _, _, dtype, shape in pieces:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + nbytes]}
        at += nbytes
    for name, t in critic:
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [at, at + t.nbytes]}
        at += t.nbytes
    header["__metadata__"] = {"format": FORMAT, "iteration": str(int(iteration)), "optimizer_steps": str(int(trainer.optimizer_steps)),
                              "critic_steps": str(int(value_head.steps)), "extra": json.dumps(extra or {})}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    buffer = np.empty(CHUNK_BYTES, dtype=np.uint8)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for _, nbytes, read, _, _, _ in pieces:
            for lo in range(0, nbytes, CHUNK_BYTES):
                view = buffer[: min(CHUNK_BYTES, nbytes - lo)]
                read(view, lo)
                f.write(view)
        for _, t in critic:
            f.write(np.ascontiguousarray(t, dtype=np.float32))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path, trainer, trained, value_head) -> dict:
    """Restores what `save` wrote into a trainer of the same form; returns {"iteration", "extra"}. Every trained
    parameter and every state the trainer holds must be in the file at the trainer's size, and nothing else."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        start = 8 + length
        meta = header.pop("__metadata__", {})
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')!r}, not {FORMAT!r}")
        pieces = _pieces(trainer, trained)  # everything is checked before anything is written
        mine = {name: nbytes for name, nbytes, *_ in pieces}
        theirs = {name: e["data_offsets"][1] - e["data_offsets"][0] for name, e in header.items() if not name.startswith("critic/")}
        if mine != theirs:
            missing, unknown = sorted(set(mine) - set(theirs))[:3], sorted(set(theirs) - set(mine))[:3]
            wrong = sorted(n for n in set(mine) & set(theirs) if mine[n] != theirs[n])[:3]
            raise ValueError(f"the checkpoint does not fit the trainer's parameters and optimizer (missing {missing}, unknown {unknown}, "
                             f"of another size {wrong})")
        critic = []
        for name, which in CRITIC_STATES:
            tensors = []
            for i, shape in enumerate(value_head.shapes):
                entry = header.get(f"critic/{name}/{i}")
                if entry is None or tuple(entry["shape"]) != tuple(shape):
                    raise ValueError(f"the checkpoint's critic is not this run's (tensor {i} of {name})")
                f.seek(start + entry["data_offsets"][0])
                tensors.append(np.frombuffer(f.read(entry["data_offsets"][1] - entry["data_offsets"][0]), dtype=np.float32).reshape(shape))
            critic.append((which, tensors))
        buffer = np.empty(CHUNK_BYTES, dtype=np.uint8)
        for name, nbytes, _, write, _, _ in pieces:
            f.seek(start + header[name]["data_offsets"][0])
            for lo in range(0, nbytes, CHUNK_BYTES):
                view = buffer[: min(CHUNK_BYTES, nbytes - lo)]
                if f.readinto(view) != len(view):
                    raise ValueError(f"{path}: truncated in {name}")
                write(view, lo)
    trainer.optimizer_steps = int(meta["optimizer_steps"])
    for which, tensors in critic:
        value_head.write(which, tensors)
    value_head.steps = int(meta["critic_steps"])
    return {"iteration": int(meta["iteration"]), "extra": json.loads(meta.get("extra", "{}"))}
