"""The likelihood-ratio update on the rollout's own arithmetic: PPO over the scored flow-SDE transition.

The rollout's prefix records come back through `Trainer.policy_import` and the action expert alone runs forward and
backward (`policy_forward_kept` / `policy_backward`); the host owns the loss. With the engine's invariant GEMM
algorithms the forward returns the rollout's velocity bit for bit, so before a parameter moves every ratio is exactly
1 and the rollout's log-probability is the reference as it stands: nothing is rescored, nothing is reweighted.

An optimizer step is taken per global batch, accumulated over micro-batches (`Trainer.set_gradient_accumulation`).
"""

from __future__ import annotations

import math

import torch

from .flow import Schedule, joint_log_prob, log_prob_elements
from .phases import Phases
from .value import clipped_value_loss


def cosine_scale(iteration: int, length: int, floor: float) -> float:
    """The learning rate's factor: a half cosine from 1 to `floor` over `length` iterations, `floor` afterwards."""
    progress = min(iteration / max(length, 1), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def surrogate(logp, logp_old, advantage, clip: float):
    """PPO's clipped objective as a loss per decision, and its two branches."""
    ratio = torch.exp(logp - logp_old)
    unclipped = -advantage * ratio
    clipped = -advantage * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    return torch.max(unclipped, clipped), unclipped, clipped


class Transitions:
    """An iteration's scored transitions as the update reads them: per-decision coefficients, the rollout's
    log-probabilities, and the forward that evaluates the current policy on any of them."""

    def __init__(self, trainer, buffer, records, ode: Schedule, sde: Schedule, *, horizon: int, dims: int, phases: Phases | None = None):
        self.trainer, self.buffer, self.records, self.horizon, self.dims = trainer, buffer, records, horizon, dims
        self.phases = phases or Phases()
        n, dev = buffer.n, buffer.x.device
        k = buffer.k[:n]
        a, b, s = (torch.from_numpy(c).to(dev) for c in (sde.a, sde.b, sde.sigma))
        self.a, self.b, self.s = a[k], b[k], s[k]
        self.times = ode.times[k.cpu().numpy()]
        self.old_elements = log_prob_elements(buffer.v[:n], buffer.x[:n], buffer.x_next[:n], self.a, self.b, self.s, horizon, dims)
        self.old = joint_log_prob(self.old_elements)

    def forward(self, idx):
        """The kept prefix of transitions idx in, the velocity out, left open for a backward. The returned record and
        input must outlive the backward."""
        phases = self.phases
        phases.start()
        keep = self.records.get(idx)
        phases.lap("record fetch")
        self.trainer.policy_import(keep)
        phases.lap("record import")
        x = self.buffer.x[idx].contiguous()
        v = torch.empty_like(x)
        self.trainer.policy_forward_kept(x, self.times[idx.cpu().numpy()], v)
        phases.lap("forward")
        return v, x, keep

    def elements(self, v, x, idx):
        return log_prob_elements(v, x, self.buffer.x_next[idx], self.a[idx], self.b[idx], self.s[idx], self.horizon, self.dims)

    def log_prob(self, v, x, idx):
        return joint_log_prob(self.elements(v, x, idx))


def update(trainer, value_head, value_opt, transitions: Transitions, advantage, returns, weight, parts, *, lr: float, epochs: int,
           global_batch: int, micro_batch: int, clip: float, value_clip: float, huber_delta: float, value_max_grad_norm: float = 1.0,
           ledger=None, local_of=None, world: int = 1):
    """`epochs` passes over the same global batches `parts` (index tensors). Returns per-step statistics.

    In a data-parallel group (`group`), `parts` index the group's rows and every rank calls this with the same ones.
    `local_of` maps a group row to this rank's row (-1: another rank's); `advantage` and `weight` are this rank's
    rows'. A rank runs the backwards of the rows it holds, its loss scaled by `world` for the engine's reduction, and
    the optimizer step reduces the ranks' sums. The critic is rank 0's alone: there `ledger` holds the group's features
    and values, and `returns` and `ledger.weight` are the group's; on the other ranks `value_head` is None. The
    statistics that are sums over decisions (loss, clipped, kl) are then this rank's part."""
    buffer, phases = transitions.buffer, transitions.phases
    ledger = buffer if ledger is None else ledger
    critic_weight = weight if local_of is None else ledger.weight.to(returns.device) if value_head is not None else None
    stats = {"loss": [], "clipped": [], "kl": [], "vloss": [], "grad_norm": [], "clip_coefficient": [], "value_grad_norm": []}
    for _ in range(epochs):
        for part in parts:
            trainer.zero_gradients()
            if value_head is not None:
                value_opt.zero_grad(set_to_none=True)
            sums = {"loss": 0.0, "clipped": 0.0, "kl": 0.0, "vloss": 0.0}
            for lo in range(0, part.numel(), micro_batch):
                rows = part[lo:lo + micro_batch]
                idx = rows
                if local_of is not None:
                    idx = local_of[rows]
                    idx = idx[idx >= 0]
                if idx.numel():
                    v, x, _keep = transitions.forward(idx)
                    leaf = v.clone().requires_grad_(True)
                    logp = transitions.log_prob(leaf, x, idx)
                    per_decision, unclipped, clipped = surrogate(logp, transitions.old[idx], advantage[idx], clip)
                    loss = (per_decision * weight[idx]).sum() / global_batch
                    (loss if world == 1 else loss * world).backward()
                    phases.lap("host loss")
                    trainer.policy_backward(leaf.grad.contiguous())
                    phases.lap("backward")
                if value_head is not None:
                    value = value_head(ledger.feat[rows])
                    vloss = clipped_value_loss(value, ledger.value[rows], returns[rows], value_clip, huber_delta)
                    vloss = (vloss * critic_weight[rows]).sum() / global_batch
                    vloss.backward()
                    phases.lap("critic")
                with torch.no_grad():
                    if idx.numel():
                        sums["loss"] += float(loss)
                        sums["clipped"] += float((unclipped < clipped).float().sum())
                        sums["kl"] += float((transitions.old[idx] - logp).sum())
                    if value_head is not None:
                        sums["vloss"] += float(vloss)
                phases.lap("statistics")
            result = trainer.optimizer_step(lr)
            phases.lap("optimizer step")
            value_norm = 0.0
            if value_head is not None:
                value_norm = torch.nn.utils.clip_grad_norm_(value_head.parameters(), value_max_grad_norm)  # the norm before clipping
                value_opt.step()
            phases.lap("critic step")
            stats["loss"].append(sums["loss"])
            stats["vloss"].append(sums["vloss"])
            stats["clipped"].append(sums["clipped"] / part.numel())
            stats["kl"].append(sums["kl"] / part.numel())
            stats["grad_norm"].append(result.grad_total_norm)
            stats["clip_coefficient"].append(result.clip_coefficient)
            stats["value_grad_norm"].append(float(value_norm))
    return stats
