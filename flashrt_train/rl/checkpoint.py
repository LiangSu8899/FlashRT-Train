"""A checkpoint the loop resumes from on the same bits.

What a run is, between two iterations: the trained parameters as stored, the optimizer's state of each (AdamW's two
moments and, with fp32 master weights, the master copy the stored value is the rounding of), the optimizer's step
count, the critic and its optimizer, and the number of the next iteration. The rollout's draws are addressed
(`draws.Draws`), so there is no generator state to keep: a run resumed at iteration k collects what the uninterrupted
run collected at iteration k.

The states are kept as raw bytes, whatever their dtype, and go between the device and the file through host memory
(`Trainer.read_param_bytes`, `Trainer.read_state`): nothing is allocated on the device. On the host they are ranges of
one buffer, in the file one storage: a single allocation of that size goes back to the system when it is released,
where thousands of parameter-sized ones would stay with the process's allocator.

This is one process's whole state. A rank of a data-parallel group with a sharded optimizer holds a slice of every
state (`Trainer.state_range`), and its checkpoint is the group's to assemble; `save` refuses it.
"""

from __future__ import annotations

import gc
import os

import torch

STATES = (("exp_avg", 0), ("exp_avg_sq", 1), ("master", 2))


def save(path, trainer, trained, value_head, value_opt, iteration: int, extra: dict | None = None) -> None:
    """Writes the state before iteration `iteration` to `path` (through a temporary file, so an interrupted write
    leaves the previous checkpoint in place)."""
    pieces = []  # (parameter, entry name, reader, bytes)
    for p in trained:
        pieces.append((p.name, "value", lambda t, p=p: trainer.read_param_bytes(p.index, t), p.nbytes))
        for name, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if nbytes:
                if trainer.state_range(p.index) != (0, nbytes):
                    raise ValueError(f"{p.name}: this trainer holds a slice of the optimizer's state (a sharded rank)")
                pieces.append((p.name, name, lambda t, p=p, which=which: trainer.read_state(p.index, which, t), nbytes))
    whole = torch.empty(sum(nbytes for *_, nbytes in pieces), dtype=torch.uint8)
    parameters, at = {p.name: {} for p in trained}, 0
    for parameter, name, read, nbytes in pieces:
        view = whole[at:at + nbytes]
        read(view)
        parameters[parameter][name] = view
        at += nbytes
    blob = {"iteration": int(iteration), "optimizer_steps": trainer.optimizer_steps, "parameters": parameters,
            "value_head": value_head.state_dict(), "value_opt": value_opt.state_dict(), "extra": extra or {}}
    tmp = f"{path}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)
    del blob, parameters, view, whole
    gc.collect()  # some torch versions leave the saved storage in a reference cycle: released now, not at a later collection


def load(path, trainer, trained, value_head, value_opt) -> dict:
    """Restores what `save` wrote into a trainer of the same form; returns {"iteration", "extra"}. Every trained
    parameter and every state the trainer holds must be in the file at the trainer's size, and nothing else."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    parameters = blob["parameters"]
    names = {p.name for p in trained}
    if names != set(parameters):
        missing, extra = sorted(names - set(parameters))[:3], sorted(set(parameters) - names)[:3]
        raise ValueError(f"the checkpoint's parameters are not the trainer's trained ones (missing {missing}, unknown {extra})")
    for p in trained:  # everything is checked before anything is written
        entry = parameters[p.name]
        if entry["value"].numel() != p.nbytes:
            raise ValueError(f"{p.name}: {entry['value'].numel()} bytes in the checkpoint, {p.nbytes} in the trainer")
        for name, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if (name in entry) != bool(nbytes) or (nbytes and entry[name].numel() != nbytes):
                raise ValueError(f"{p.name}: state {name} of the checkpoint does not fit the trainer's optimizer")
            if nbytes and trainer.state_range(p.index) != (0, nbytes):
                raise ValueError(f"{p.name}: this trainer holds a slice of the optimizer's state (a sharded rank)")
    for p in trained:
        entry = parameters[p.name]
        trainer.write_param_bytes(p.index, entry["value"].contiguous())
        for name, which in STATES:
            if name in entry:
                trainer.write_state(p.index, which, entry[name].contiguous())
    trainer.optimizer_steps = blob["optimizer_steps"]
    value_head.load_state_dict(blob["value_head"])
    value_opt.load_state_dict(blob["value_opt"])
    return {"iteration": blob["iteration"], "extra": blob.get("extra", {})}
