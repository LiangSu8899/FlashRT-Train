"""The likelihood-ratio update on the rollout's own arithmetic: PPO over the scored flow-SDE transition.

The rollout's prefix records come back through `Trainer.policy_import` (straight from the store's rows when it is on
the device) and the action expert alone runs forward and backward (`policy_forward_kept` / `policy_backward`). The
loss between them is the engine's own arithmetic too
(`Trainer.flow_ppo_backward`: the transition's log-probability, the clipped surrogate, its gradient at the velocity),
stated operation by operation; `surrogate` below is the same formula on the host, for the tests and for a reader. With
the engine's invariant GEMM algorithms the forward returns the rollout's velocity bit for bit, so before a parameter
moves every ratio is exactly 1 and the rollout's log-probability is the reference as it stands: nothing is rescored,
nothing is reweighted.

An optimizer step is taken per global batch, accumulated over micro-batches (`Trainer.set_gradient_accumulation`).
Nothing of a micro-batch comes back to the host: its rows are picked on the device by an index uploaded once per
update, and its readings (loss, clipped share, KL) are read once per optimizer step.
"""

from __future__ import annotations

import math

import numpy as np

from flashrt_train import device

from .flow import Schedule, coefficients
from .phases import Phases


def cosine_scale(iteration: int, length: int, floor: float) -> float:
    """The learning rate's factor: a half cosine from 1 to `floor` over `length` iterations, `floor` afterwards."""
    progress = min(iteration / max(length, 1), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def surrogate(logp, logp_old, advantage, clip: float):
    """PPO's clipped objective as a loss per decision, and its two branches (fp32 host arrays)."""
    logp, logp_old, advantage = (np.asarray(t, dtype=np.float32) for t in (logp, logp_old, advantage))
    ratio = np.exp(logp - logp_old)
    unclipped = -advantage * ratio
    clipped = -advantage * np.clip(ratio, np.float32(1.0 - clip), np.float32(1.0 + clip))
    return np.maximum(unclipped, clipped), unclipped, clipped


def surrogate_gradient(logp, logp_old, advantage, weight, clip: float, scale: float) -> np.ndarray:
    """The gradient of scale * sum(surrogate * weight) at each decision's log-probability, as the engine forms it
    (`Trainer.flow_ppo_backward`): a tie between the two branches gives each half, the clipped branch passes its
    gradient only inside the clip."""
    logp, logp_old, advantage, weight = (np.asarray(t, dtype=np.float32) for t in (logp, logp_old, advantage, weight))
    lo, hi = np.float32(1.0 - clip), np.float32(1.0 + clip)
    ratio = np.exp(logp - logp_old)
    minus_adv = -advantage
    unclipped, clipped = minus_adv * ratio, minus_adv * np.clip(ratio, lo, hi)
    g = np.float32(scale) * weight
    half, zero = g * np.float32(0.5), np.float32(0.0)
    g_unclipped = np.where(unclipped == clipped, half, np.where(unclipped < clipped, zero, g))
    g_clipped = np.where(unclipped == clipped, half, np.where(unclipped > clipped, zero, g))
    through = np.where((ratio >= lo) & (ratio <= hi), g_clipped * minus_adv, zero)
    return (g_unclipped * minus_adv + through) * ratio


def loss_scale(global_batch: int, world: int = 1) -> float:
    """The factor on the sum of a micro-batch's losses, in fp32 as a framework's backward forms it: the reciprocal of
    the global batch, times the world size in a group (the engine's reduction divides by it)."""
    scale = np.float32(1.0) / np.float32(global_batch)
    return float(scale if world == 1 else np.float32(world) * scale)


class Transitions:
    """An iteration's scored transitions as the update reads them: per-decision coefficients, the rollout's
    log-probabilities, and the forward that evaluates the current policy on any of them. Everything the engine reads
    is on the device; `rows` are device int64 arrays (their host values beside them where the host needs them)."""

    def __init__(self, trainer, buffer, records, ode: Schedule, sde: Schedule, *, horizon: int, dims: int, phases: Phases | None = None):
        self.trainer, self.buffer, self.records, self.horizon, self.dims = trainer, buffer, records, horizon, dims
        self.phases = phases or Phases()
        n = buffer.n
        k = buffer.k[:n]
        self.coef = device.from_numpy(trainer, coefficients(sde, k))
        self.times = ode.times[k]
        self.old = device.Array(trainer, (max(n, 1),))
        if n:
            trainer.flow_log_prob(buffer.v, buffer.x, buffer.x_next, self.coef, n, horizon=horizon, dims=dims, log_prob=self.old)
        self._held = None

    def _arrays(self, m: int):
        """A micro-batch's device arrays, kept and reused: x, the velocity, the gradient at it, the records."""
        if self._held is None or self._held["m"] < m:
            t, chunk = self.trainer, (m, *self.buffer.x.shape[1:])
            # the records' scratch only where a store's rows are not whole records on the device
            scratch = None if self.records.in_place else device.Array(t, (m, self.records.bytes), np.uint8)
            self._held = {"m": m, "x": device.Array(t, chunk), "v": device.Array(t, chunk), "cotangent": device.Array(t, chunk), "records": scratch}
        return self._held

    def forward(self, rows, rows_host):
        """The kept prefix of transitions `rows` in, the velocity out, left open for a backward: (v, x), device arrays
        valid until the next forward."""
        phases, m = self.phases, len(rows)
        held = self._arrays(m)
        phases.start()
        self.records.to_policy(rows, None if held["records"] is None else held["records"][:m])
        phases.lap("record import")
        x = self.buffer.x.take(rows, out=held["x"][:m])
        v = held["v"][:m]
        self.trainer.policy_forward_kept(x, self.times[rows_host], v)
        phases.lap("forward")
        return v, x

    def log_prob(self, v, x, rows, *, elements=None, log_prob=None):
        """The current policy's log-probability of transitions `rows` from its velocity there (device arrays out)."""
        self.trainer.flow_log_prob(v, x, self.buffer.x_next, self.coef, len(rows), horizon=self.horizon, dims=self.dims, rows=rows,
                                   elements=elements, log_prob=log_prob)

    def backward(self, v, x, rows, advantage, weight, *, clip: float, scale: float, stats=None, old=None):
        """The surrogate's gradient at v through the open forward: `Trainer.flow_ppo_backward`, then the model's
        backward. `advantage`, `weight` (and `old`, the reference log-probabilities, the rollout's by default) are
        device arrays over the buffer's rows."""
        cotangent = self._arrays(len(rows))["cotangent"][: len(rows)]
        self.trainer.flow_ppo_backward(v, x, self.buffer.x_next, self.coef, self.old if old is None else old, advantage, weight, len(rows), cotangent,
                                       horizon=self.horizon, dims=self.dims, clip=clip, scale=scale, rows=rows, stats=stats)
        self.phases.lap("loss")
        self.trainer.policy_backward(cotangent)
        self.phases.lap("backward")


def update(trainer, value_head, transitions: Transitions, advantage, returns, weight, parts, *, lr: float, value_lr: float, epochs: int,
           global_batch: int, micro_batch: int, clip: float, value_clip: float, huber_delta: float, ledger=None, local_of=None, world: int = 1):
    """`epochs` passes over the same global batches `parts` (host index arrays). Returns per-step statistics.

    `advantage` and `weight` are host arrays over this process's rows, `returns` over the rows the critic reads.
    In a data-parallel group (`group`), `parts` index the group's rows and every rank calls this with the same ones.
    `local_of` maps a group row to this rank's row (-1: another rank's); `advantage` and `weight` are this rank's
    rows'. Without it this process's rows are taken to be the ledger's rows in the ledger's order, which holds for one
    process that collects one round at a time and for nothing else. A rank runs the backwards of the rows it holds, its
    loss scaled by `world` for the engine's reduction, and the optimizer step reduces the ranks' sums. The critic is
    rank 0's alone: there `ledger` holds the group's features and values, and `returns` and `ledger.weight` are the
    group's; on the other ranks `value_head` is None. The statistics that are sums over decisions (loss, clipped, kl)
    are then this rank's part."""
    buffer, phases = transitions.buffer, transitions.phases
    ledger = buffer if ledger is None else ledger
    # every micro-batch's rows, uploaded once: the policy's (this process's rows) and the critic's (the ledger's)
    policy_rows, critic_rows, plan = [], [], []
    for part in parts:
        part = np.asarray(part, dtype=np.int64)
        batches = []
        for lo in range(0, len(part), micro_batch):
            rows = part[lo:lo + micro_batch]
            idx = rows
            if local_of is not None:
                idx = local_of[rows]
                idx = idx[idx >= 0]
            batches.append((sum(len(r) for r in policy_rows), len(idx), sum(len(r) for r in critic_rows), len(rows)))
            policy_rows.append(idx)
            critic_rows.append(rows)
        plan.append((len(part), batches))
    policy_host = np.concatenate(policy_rows) if policy_rows else np.zeros(0, dtype=np.int64)
    policy_dev = device.from_numpy(trainer, policy_host if len(policy_host) else np.zeros(1, dtype=np.int64))
    adv_dev, weight_dev = device.from_numpy(trainer, advantage), device.from_numpy(trainer, weight)
    widest = max((sum(b[1] for b in batches) for _, batches in plan), default=1)
    stats_dev = device.Array(trainer, (max(widest, 1), 3))
    if value_head is not None:
        n = ledger.n
        critic_dev = device.from_numpy(trainer, np.concatenate(critic_rows))
        value_dev, returns_dev = device.from_numpy(trainer, ledger.value[:n]), device.from_numpy(trainer, np.asarray(returns, dtype=np.float32)[:n])
        critic_weight = device.from_numpy(trainer, (weight if local_of is None else ledger.weight)[:n])
        value_stats = device.Array(trainer, (max(size for size, _ in plan),))
    scale, value_scale = loss_scale(global_batch, world), loss_scale(global_batch)
    stats = {"loss": [], "clipped": [], "kl": [], "vloss": [], "grad_norm": [], "clip_coefficient": [], "value_grad_norm": []}
    for _ in range(epochs):
        for size, batches in plan:
            trainer.zero_gradients()
            if value_head is not None:
                value_head.zero_gradients()
            mine = at = 0
            for p0, m, c0, rows_n in batches:
                if m:
                    rows = policy_dev[p0:p0 + m]
                    v, x = transitions.forward(rows, policy_host[p0:p0 + m])
                    transitions.backward(v, x, rows, adv_dev, weight_dev, clip=clip, scale=scale, stats=stats_dev[mine:mine + m])
                    mine += m
                if value_head is not None:
                    phases.start()
                    value_head.backward(ledger.feat, value_dev, returns_dev, critic_weight, rows_n, clip=value_clip, delta=huber_delta,
                                        scale=value_scale, rows=critic_dev[c0:c0 + rows_n], stats=value_stats[at:at + rows_n])
                    at += rows_n
                    phases.lap("critic")
            phases.start()
            result = trainer.optimizer_step(lr)
            phases.lap("optimizer step")
            value_norm = value_head.step(value_lr) if value_head is not None else 0.0
            phases.lap("critic step")
            read = stats_dev[:mine].numpy().astype(np.float64) if mine else np.zeros((0, 3))
            stats["loss"].append(float(read[:, 0].sum()) / global_batch)
            stats["clipped"].append(float(read[:, 1].sum()) / size)
            stats["kl"].append(float(read[:, 2].sum()) / size)
            stats["vloss"].append(float(value_stats[:at].numpy().astype(np.float64).sum()) / global_batch if value_head is not None else 0.0)
            stats["grad_norm"].append(result.grad_total_norm)
            stats["clip_coefficient"].append(result.clip_coefficient)
            stats["value_grad_norm"].append(float(value_norm))
            phases.lap("statistics")
    return stats
