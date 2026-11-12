"""What an iteration can check about itself before and after it steps.

  * `replay_check`: the update's forward on the fresh rollout, before any parameter moves: velocity elements that
    differ from the rollout's, and the log-ratio as the update forms it. On one arithmetic both are exactly zero, so a
    nonzero reading is a defect, in the engine or in the host's part of the reference.
  * `first_step_gradients`: the first global batch's gradient taken with the rollout's log-probabilities next to the
    one taken with the update forward's own (what a rescoring pass would use).
  * `stored_values` / `moved`: which stored parameter values a set of optimizer steps changed, by dtype.
"""

from __future__ import annotations

import math

import torch

from .flow import joint_log_prob
from .ppo import Transitions, surrogate

TORCH_DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}


def replay_check(transitions: Transitions, order, *, micro_batch: int, limit: int, clip: float) -> dict:
    trainer, buffer = transitions.trainer, transitions.buffer
    differing = total = 0
    gaps, log_ratios = [], []
    for lo in range(0, min(buffer.n, limit), micro_batch):
        idx = order[lo:lo + micro_batch]
        v, x, _keep = transitions.forward(idx)
        trainer.synchronize()
        differing += int((v != buffer.v[idx]).sum())
        total += v.numel()
        new = transitions.elements(v, x, idx)
        gaps.append(new - transitions.old_elements[idx])
        log_ratios.append(joint_log_prob(new) - transitions.old[idx])  # the log-ratio the update forms, by its own sum
    if not gaps:
        return {}
    gap = torch.cat(gaps).double()
    joint = torch.cat(log_ratios).double()
    return {"replay_differing": differing, "replay_elements": total, "logprob_gap": float(gap.abs().mean()),
            "joint_logprob_gap_max": float(joint.abs().max()), "log_ratio_rms": float(joint.pow(2).mean().sqrt()),
            "ratio_min": float(joint.min().exp()), "ratio_max": float(joint.max().exp()),
            "clipped_before_update": float(((joint.exp() - 1.0).abs() > clip).double().mean())}


def read_gradients(trainer, trained, device):
    out = []
    for p in trained:
        g = torch.empty(p.shape, dtype=TORCH_DTYPE[p.dtype], device=device)
        trainer.read_grad(p.index, g)
        out.append(g)
    return out


def first_step_gradients(transitions: Transitions, part, advantage, weight, trained, *, clip: float, global_batch: int,
                         micro_batch: int) -> dict:
    """Leaves the trainer's accumulated gradient as the second pass left it; the caller zeroes before its own step."""
    trainer, device = transitions.trainer, transitions.buffer.x.device

    def gradient(rescored):
        trainer.zero_gradients()
        for lo in range(0, part.numel(), micro_batch):
            idx = part[lo:lo + micro_batch]
            v, x, _keep = transitions.forward(idx)
            leaf = v.clone().requires_grad_(True)
            logp = transitions.log_prob(leaf, x, idx)
            loss, _, _ = surrogate(logp, logp.detach() if rescored else transitions.old[idx], advantage[idx], clip)
            ((loss * weight[idx]).sum() / global_batch).backward()
            trainer.policy_backward(leaf.grad.contiguous())
        return read_gradients(trainer, trained, device)

    g_rollout, g_rescored = gradient(False), gradient(True)
    dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(g_rollout, g_rescored))
    n_rollout = math.sqrt(sum(float((a.double() ** 2).sum()) for a in g_rollout))
    n_rescored = math.sqrt(sum(float((b.double() ** 2).sum()) for b in g_rescored))
    differing = sum(int((a != b).sum()) for a, b in zip(g_rollout, g_rescored))
    return {"gradient_cosine": dot / (n_rollout * n_rescored), "gradient_norm_rollout": n_rollout,
            "gradient_norm_rescored": n_rescored, "gradient_elements_differing": differing}


def stored_values(trainer, trained, device):
    out = []
    for p in trained:
        t = torch.empty(p.shape, dtype=TORCH_DTYPE[p.dtype], device=device)
        trainer.read_param(p.index, t)
        out.append(t)
    return out


def moved(trained, before, after) -> dict:
    """Per dtype: [stored values that changed, stored values]."""
    out = {}
    for p, x0, x1 in zip(trained, before, after):
        m = out.setdefault(p.dtype, [0, 0])
        m[0] += int((x0 != x1).sum())
        m[1] += x0.numel()
    return out
