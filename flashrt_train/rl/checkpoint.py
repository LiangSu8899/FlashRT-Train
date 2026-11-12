"""A checkpoint the loop resumes from on the same bits.

What a run is, between two iterations: the trained parameters as stored, the optimizer's state of each (AdamW's two
moments and, with fp32 master weights, the master copy the stored value is the rounding of), the optimizer's step
count, the critic and its optimizer, and the number of the next iteration. The rollout's draws are addressed
(`draws.Draws`), so there is no generator state to keep: a run resumed at iteration k collects what the uninterrupted
run collected at iteration k.

The states are kept as raw bytes, whatever their dtype.
"""

from __future__ import annotations

import os

import torch

STATES = (("exp_avg", 0), ("exp_avg_sq", 1), ("master", 2))


def _read(read, nbytes, device):
    out = torch.empty(nbytes, dtype=torch.uint8, device=device)
    read(out)
    return out.cpu()


def save(path, trainer, trained, value_head, value_opt, iteration: int, device, extra: dict | None = None) -> None:
    """Writes the state before iteration `iteration` to `path` (through a temporary file, so an interrupted write
    leaves the previous checkpoint in place)."""
    parameters = {}
    for p in trained:
        entry = {"value": _read(lambda t, p=p: trainer.read_param(p.index, t), p.nbytes, device)}
        for name, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if nbytes:
                entry[name] = _read(lambda t, p=p, which=which: trainer.read_state(p.index, which, t), nbytes, device)
        parameters[p.name] = entry
    blob = {"iteration": int(iteration), "optimizer_steps": trainer.optimizer_steps, "parameters": parameters,
            "value_head": value_head.state_dict(), "value_opt": value_opt.state_dict(), "extra": extra or {}}
    tmp = f"{path}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load(path, trainer, trained, value_head, value_opt, device) -> dict:
    """Restores what `save` wrote into a trainer of the same form; returns {"iteration", "extra"}. Every trained
    parameter and every state the trainer holds must be in the file at the trainer's size, and nothing else."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    parameters = blob["parameters"]
    names = {p.name for p in trained}
    if names != set(parameters):
        missing, extra = sorted(names - set(parameters))[:3], sorted(set(parameters) - names)[:3]
        raise ValueError(f"the checkpoint's parameters are not the trainer's trained ones (missing {missing}, unknown {extra})")
    for p in trained:
        entry = parameters[p.name]
        if entry["value"].numel() != p.nbytes:
            raise ValueError(f"{p.name}: {entry['value'].numel()} bytes in the checkpoint, {p.nbytes} in the trainer")
        value = entry["value"].to(device)
        trainer.write_param(p.index, value)
        for name, which in STATES:
            nbytes = trainer.state_bytes(p.index, which)
            if (name in entry) != bool(nbytes) or (nbytes and entry[name].numel() != nbytes):
                raise ValueError(f"{p.name}: state {name} of the checkpoint does not fit the trainer's optimizer")
            if nbytes:
                state = entry[name].to(device)
                trainer.write_state(p.index, which, state)
        trainer.synchronize()
    trainer.optimizer_steps = blob["optimizer_steps"]
    value_head.load_state_dict(blob["value_head"])
    value_opt.load_state_dict(blob["value_opt"])
    return {"iteration": blob["iteration"], "extra": blob.get("extra", {})}
