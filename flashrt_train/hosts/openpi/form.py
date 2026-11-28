"""The form openpi's PyTorch launcher trains in, read from its configuration.

An integration reproduces the form a host actually trains in (docs/HOSTS.md). For openpi's `scripts/train_pytorch.py`
that form is a function of its `TrainConfig` and of the number of ranks it was started with, and this module reads it:
the precision as it takes effect, the optimizer and its clipping as the launcher builds them (not as the config's own
`create` would for the JAX trainer), the batch per device, the sequence lengths, the learning-rate schedule the
launcher computes itself. `read` returns the engine's side of that form, or refuses a form the engine has no profile
for; `Form.verify` holds a trainer's arguments to it.

Nothing here imports openpi: the configuration is read by attribute. What is mirrored from the host (its schedule,
the order of its draws) carries a fingerprint of the host's source (`check_source`), which fails when the upstream
changes: the mirror is then read again against the new source, not trusted.
"""

from __future__ import annotations

import hashlib
import re
import textwrap
from dataclasses import dataclass

import numpy as np


class FormError(ValueError):
    """The launcher's form is not one the engine reproduces, or a trainer was not built for the form."""


@dataclass(frozen=True)
class Form:
    profile: str             # the engine's precision profile
    adamw: str               # the optimizer's implementation (its rounding)
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    max_grad_norm: float     # the launcher always clips at this norm
    text_tokens: int         # the prompt's padded length
    suffix_len: int          # the action horizon
    action_dim: int
    batch_per_device: int
    world: int               # ranks; with more than one, the engine's group (gradients divided by the world, then summed)
    peak_lr: float
    warmup_steps: int
    decay_steps: int
    decay_lr: float
    notes: tuple = ()        # what the launcher does that has no effect on the numbers, or reads no setting for

    def trainer_kwargs(self) -> dict:
        """The arguments of `flashrt_train.native.Trainer` this form fixes."""
        return {"profile": self.profile, "objective": "flow_matching", "adamw": self.adamw, "text_tokens": self.text_tokens,
                "suffix_len": self.suffix_len, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps, "weight_decay": self.weight_decay,
                "max_grad_norm": self.max_grad_norm}

    def lr(self, step: int) -> float:
        """The learning rate of a 0-based step, as the launcher's own `lr_schedule` computes it (not its config's optax
        schedule): linear from peak / (warmup + 1), then a cosine over the steps after the warmup."""
        if step < self.warmup_steps:
            init_lr = self.peak_lr / (self.warmup_steps + 1)
            return init_lr + (self.peak_lr - init_lr) * step / self.warmup_steps
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.decay_steps - self.warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return float(self.decay_lr + (self.peak_lr - self.decay_lr) * cos)

    def verify(self, **trainer_kwargs) -> None:
        """Raises unless a trainer built with these arguments is this form: every argument the form fixes must be given
        and equal (an argument left to the engine's default is not this form by accident)."""
        want, wrong = self.trainer_kwargs(), []
        for name, value in want.items():
            if name not in trainer_kwargs:
                wrong.append(f"{name} is not given (the form has {value!r})")
            elif trainer_kwargs[name] != value:
                wrong.append(f"{name} is {trainer_kwargs[name]!r}, the form has {value!r}")
        for name in ("frozen", "adapter"):
            if trainer_kwargs.get(name):
                wrong.append(f"{name} is set: the launcher trains every parameter")
        if wrong:
            raise FormError("the trainer is not built for the launcher's form: " + "; ".join(wrong))


def read(config, *, world_size: int = 1) -> Form:
    """The form of a run of openpi's PyTorch launcher with this `TrainConfig` on `world_size` ranks."""
    model, notes = config.model, []
    if not getattr(model, "pi05", False):
        raise FormError("the engine's model is pi0.5; this configuration's is not (model.pi05)")
    for name, variant in (("paligemma_variant", "gemma_2b"), ("action_expert_variant", "gemma_300m")):
        if getattr(model, name, variant) != variant:
            raise FormError(f"model.{name} is {getattr(model, name)!r}: the engine's contract is {variant}")
    precision = config.pytorch_training_precision
    if precision != "bfloat16":
        raise FormError(f"pytorch_training_precision {precision!r}: the engine has a profile for the launcher's bfloat16 form only")
    if world_size >= 8:
        raise FormError("at 8 ranks or more the launcher turns TF32 on for fp32 products: the engine has no such profile")
    if world_size < 1 or config.batch_size % world_size:
        raise FormError(f"a batch of {config.batch_size} does not divide among {world_size} ranks")
    optimizer, schedule = config.optimizer, config.lr_schedule
    if type(optimizer).__name__ != "AdamW":
        raise FormError(f"optimizer {type(optimizer).__name__}: the launcher builds torch.optim.AdamW from an AdamW configuration")
    if type(schedule).__name__ != "CosineDecaySchedule":
        raise FormError(f"lr_schedule {type(schedule).__name__}: the launcher's own schedule reads a CosineDecaySchedule's fields")
    if getattr(config, "ema_decay", None):
        notes.append("ema_decay is set and the PyTorch launcher keeps no EMA")
    if type(getattr(config, "freeze_filter", None)).__name__ not in ("NoneType", "Nothing"):
        notes.append("freeze_filter is set and the PyTorch launcher trains every parameter")
    notes.append("gradient checkpointing is on in the launcher: the same numbers, less memory")
    if world_size > 1:
        notes.append("DistributedDataParallel divides each rank's gradient by the world size and sums: the engine's group does the same")
    return Form(profile="openpi_bf16", adamw="foreach", beta1=float(optimizer.b1), beta2=float(optimizer.b2), eps=float(optimizer.eps),
                weight_decay=float(optimizer.weight_decay), max_grad_norm=float(optimizer.clip_gradient_norm), text_tokens=int(model.max_token_len),
                suffix_len=int(model.action_horizon), action_dim=int(model.action_dim), batch_per_device=config.batch_size // world_size,
                world=int(world_size), peak_lr=float(schedule.peak_lr), warmup_steps=int(schedule.warmup_steps),
                decay_steps=int(schedule.decay_steps), decay_lr=float(schedule.decay_lr), notes=tuple(notes))


# ---- the host's source, as this module and the adapter mirror it ----

# sha256 (first 16 hex digits) of the dedented text of each mirrored function, trailing blanks dropped
FINGERPRINTS = {
    "lr_schedule": "b99b5c22488824c5",   # scripts/train_pytorch.py: Form.lr
    "forward": "a8fb14f131a2819c",       # PI0Pytorch.forward: the preprocessing, then the noise, then the time
    "sample_noise": "60abbdfe9a66e322",  # PI0Pytorch.sample_noise
    "sample_time": "70b8f395b06b3b8d",   # PI0Pytorch.sample_time
}
_STARTS = {
    "lr_schedule": r"\s*def lr_schedule\(step: int\):",
    "forward": r"\s*def forward\(self, observation, actions, noise=None, time=None\)",
    "sample_noise": r"\s*def sample_noise\(self, shape, device\):",
    "sample_time": r"\s*def sample_time\(self, bsize, device\):",
}


def fingerprint(source: str, name: str) -> str:
    """The fingerprint of function `name` in a source file's text."""
    lines = source.split("\n")
    try:
        first = next(k for k, line in enumerate(lines) if re.match(_STARTS[name], line))
    except StopIteration:
        raise FormError(f"the host's source has no {name} as this module knows it") from None
    indent = len(lines[first]) - len(lines[first].lstrip())
    body = [lines[first]]
    for line in lines[first + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
    while body and not body[-1].strip():
        body.pop()
    text = textwrap.dedent("\n".join(line.rstrip() for line in body)) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_source(launcher_source: str | None = None, model_source: str | None = None) -> None:
    """Raises when a mirrored host function is not the one this module was written against. `launcher_source`: the
    text of scripts/train_pytorch.py; `model_source`: of openpi/models_pytorch/pi0_pytorch.py."""
    changed = []
    for source, names in ((launcher_source, ("lr_schedule",)), (model_source, ("forward", "sample_noise", "sample_time"))):
        if source is None:
            continue
        changed += [name for name in names if fingerprint(source, name) != FINGERPRINTS[name]]
    if changed:
        raise FormError(f"the host's {', '.join(changed)} changed upstream: read the mirror in flashrt_train/hosts/openpi against the new source")
