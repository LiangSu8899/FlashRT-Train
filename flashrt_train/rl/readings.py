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

import numpy as np

from flashrt_train import device

from .ppo import Transitions, loss_scale

NUMPY_DTYPE = {"bf16": np.uint16, "f32": np.float32}  # bf16 values as their bits


def as_float(values: np.ndarray, dtype: str) -> np.ndarray:
    """fp64 values of a parameter's stored ones (bf16 bits widened exactly)."""
    if dtype == "bf16":
        return (values.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return values.astype(np.float64)


def replay_check(transitions: Transitions, order, *, micro_batch: int, limit: int, clip: float) -> dict:
    """`order`: this process's rows as a host index array, in the order to read them."""
    trainer, buffer = transitions.trainer, transitions.buffer
    order = np.asarray(order, dtype=np.int64)[: min(buffer.n, limit)]
    if not len(order):
        return {}
    rows_dev = device.from_numpy(trainer, order)
    width = transitions.horizon * transitions.dims
    differing = total = 0
    gaps, log_ratios = [], []
    old_all = transitions.old.numpy()
    old_elements, new_elements = device.Array(trainer, (micro_batch, width)), device.Array(trainer, (micro_batch, width))
    new_joint, v_then = device.Array(trainer, (micro_batch,)), device.Array(trainer, (micro_batch, *buffer.v.shape[1:]))
    for lo in range(0, len(order), micro_batch):
        idx, rows = order[lo:lo + micro_batch], rows_dev[lo:lo + micro_batch]
        m = len(idx)
        v, x = transitions.forward(rows, idx)
        trainer.synchronize()
        then = buffer.v.take(rows, out=v_then[:m])
        differing += int((v.numpy().view(np.uint32) != then.numpy().view(np.uint32)).sum())
        total += v.numel()
        transitions.log_prob(v, x, rows, elements=new_elements[:m], log_prob=new_joint[:m])
        transitions.log_prob(then, x, rows, elements=old_elements[:m])  # the rollout's own elements, by the same call
        gaps.append(new_elements[:m].numpy().astype(np.float64) - old_elements[:m].numpy().astype(np.float64))
        log_ratios.append(new_joint[:m].numpy() - old_all[idx])  # the log-ratio the update forms, in fp32
    gap = np.concatenate(gaps)
    joint = np.concatenate(log_ratios).astype(np.float64)
    return {"replay_differing": differing, "replay_elements": total, "logprob_gap": float(np.abs(gap).mean()),
            "joint_logprob_gap_max": float(np.abs(joint).max()), "log_ratio_rms": float(np.sqrt((joint ** 2).mean())),
            "ratio_min": float(np.exp(joint.min())), "ratio_max": float(np.exp(joint.max())),
            "clipped_before_update": float((np.abs(np.exp(joint) - 1.0) > clip).mean())}


def read_gradients(trainer, trained):
    """Every trained parameter's gradient on the host (a parameter's dtype; bf16 as bits)."""
    out = []
    for p in trained:
        g = device.Array(trainer, p.shape, NUMPY_DTYPE[p.dtype])
        trainer.read_grad(p.index, g)
        out.append(g.numpy())
    return out


def first_step_gradients(transitions: Transitions, part, advantage, weight, trained, *, clip: float, global_batch: int,
                         micro_batch: int) -> dict:
    """Leaves the trainer's accumulated gradient as the second pass left it; the caller zeroes before its own step.
    `part`: host rows; `advantage`, `weight`: host arrays over the buffer's rows."""
    trainer = transitions.trainer
    part = np.asarray(part, dtype=np.int64)
    rows_dev = device.from_numpy(trainer, part)
    adv_dev, weight_dev = device.from_numpy(trainer, advantage), device.from_numpy(trainer, weight)
    own = device.Array(trainer, (len(transitions.old),))  # a reference store that holds the update forward's own values
    fresh = device.Array(trainer, (micro_batch,))
    scale = loss_scale(global_batch)

    def gradient(rescored):
        trainer.zero_gradients()
        for lo in range(0, len(part), micro_batch):
            idx, rows = part[lo:lo + micro_batch], rows_dev[lo:lo + micro_batch]
            v, x = transitions.forward(rows, idx)
            if rescored:
                transitions.log_prob(v, x, rows, log_prob=fresh[: len(idx)])
                own.put(rows, fresh[: len(idx)])
            transitions.backward(v, x, rows, adv_dev, weight_dev, clip=clip, scale=scale, old=own if rescored else None)
        return read_gradients(trainer, trained)

    g_rollout, g_rescored = gradient(False), gradient(True)
    dot = n_rollout = n_rescored = 0.0
    differing = 0
    for p, a, b in zip(trained, g_rollout, g_rescored):
        fa, fb = as_float(a, p.dtype), as_float(b, p.dtype)
        dot, n_rollout, n_rescored = dot + float((fa * fb).sum()), n_rollout + float((fa * fa).sum()), n_rescored + float((fb * fb).sum())
        differing += int((fa != fb).sum())
    n_rollout, n_rescored = math.sqrt(n_rollout), math.sqrt(n_rescored)
    return {"gradient_cosine": dot / (n_rollout * n_rescored), "gradient_norm_rollout": n_rollout,
            "gradient_norm_rescored": n_rescored, "gradient_elements_differing": differing}


def stored_values(trainer, trained):
    """Every trained parameter's stored values on the host (bf16 as bits)."""
    out = []
    for p in trained:
        t = np.empty(p.shape, dtype=NUMPY_DTYPE[p.dtype])
        trainer.read_param_bytes(p.index, t)
        out.append(t)
    return out


def moved(trained, before, after) -> dict:
    """Per dtype: [stored values that changed, stored values]."""
    out = {}
    for p, x0, x1 in zip(trained, before, after):
        m = out.setdefault(p.dtype, [0, 0])
        m[0] += int((x0 != x1).sum())
        m[1] += x0.size
    return out
