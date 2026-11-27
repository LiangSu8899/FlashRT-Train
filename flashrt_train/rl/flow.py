"""The flow policy as a stochastic policy: the sampler's schedule and a transition's log-probability.

Convention (the checkpoint's own, openpi's): time runs from t = 1, noise, to t = 0, the action; a point on the path is
x_t = (1 - t) x_0 + t eps, the model's velocity is v = eps - x_0, and one deterministic step of size d is the Euler
step x' = x - d v. From a point and its velocity, x_0 = x - t v is the action the model points at and x_1 = x + (1 - t) v
the noise it sees.

Every step is written x' = a x + b v + s eps, which is the form the engine's sampler takes
(`Trainer.policy_sample_schedule`) and the form the log-probability below is evaluated in: the mean is `a * x + b * v`
in the engine and in the host, operation for operation.

The stochastic step is the flow-SDE transition of Flow-GRPO as piRL (arXiv 2510.25889, eq. 8-9) uses it for policy
gradients. The SDE dx = [v + sigma^2 / (2 t) (x + (1 - t) v)] dt + sigma dw has the ODE's marginals for any sigma(t);
with sigma = noise_level * sqrt(t / (1 - t)) and one Euler-Maruyama step of size d towards t = 0,

    mean = x - d v - sigma^2 d / (2 t) x_1          a = 1 - sigma^2 d / (2 t)
    std  = sigma sqrt(d)                            b = -d - (1 - t) sigma^2 d / (2 t)

(piRL's text states the opposite time direction for its preliminaries; its eq. 8-9 are in this one.) sigma is singular
at t = 1, the first step; the reference implementation takes that step's denominator at the second time, and so does
`flow_schedule`.

The Euler-Maruyama step keeps the marginal only to first order in d. In terms of the path's noise coefficient, a step
from t to t' = t - d leaves (t' - sigma^2 d / (2 t)) on x_1 and adds sigma sqrt(d) of fresh noise, a variance of
t'^2 + d^2 (sigma^2 / t + sigma^4 / (4 t^2)) where the path has t'^2: `excess_noise_variance` is that surplus. At five
steps it is not small, and the last step's share lands on the action itself.

The other step offered, "marginal", keeps the path's marginal exactly: with the same fresh noise s = sigma sqrt(d),

    x' = (1 - t') x_0 + sqrt(t'^2 - s^2) x_1 + s eps

so the noise at t' is t'^2 again, part of it kept from x_1 and part of it new. It needs s <= t', which the last step
(t' = 0) meets only with s = 0: that step is deterministic and is not one a policy gradient can score
(`stochastic_steps`), and what the rollout executes then carries no noise the path does not have. Which of the two
explores better is a matter for a run, not for this file.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np


class Schedule(NamedTuple):
    """Per-step times and coefficients of x' = a x + b v + s eps; `sigma` is None for the deterministic schedule."""

    times: np.ndarray
    a: np.ndarray
    b: np.ndarray
    sigma: np.ndarray | None


def _times(steps: int):
    t = np.linspace(1.0, 1.0 / steps, steps, dtype=np.float32)
    t_next = np.concatenate([t[1:], np.zeros(1, dtype=np.float32)])
    return t, (t - t_next).astype(np.float32)


def _sde_sigma(t: np.ndarray, noise_level: float) -> np.ndarray:
    den = np.where(t == 1.0, t[1], t)  # the first step's denominator, taken at the second time
    return (noise_level * np.sqrt(t / (1.0 - den))).astype(np.float32)


SDE_STEPS = ("euler-maruyama", "marginal")


def flow_schedule(steps: int, noise_level: float = 0.0, step: str = "euler-maruyama") -> Schedule:
    """`steps` uniform steps from t = 1 to 0. noise_level 0 is the Euler step (a = 1, b = -1/steps, no noise); otherwise
    every step is the flow-SDE transition at that noise level (two steps at least), discretized as `step` says: the
    Euler-Maruyama step, or the one that keeps the path's marginal (whose last step has no noise)."""
    if step not in SDE_STEPS:
        raise ValueError(f"step {step!r}: one of {SDE_STEPS}")
    t, d = _times(steps)
    if noise_level == 0.0:
        return Schedule(t, np.ones(steps, dtype=np.float32), (-d).astype(np.float32), None)
    sigma = _sde_sigma(t, noise_level)
    w0 = 1.0 - (t - d)  # on x_0
    if step == "marginal":
        s = np.sqrt(d) * sigma
        s[-1] = 0.0  # t' = 0: the action has no noise on the path
        if np.any(s > t - d):
            raise ValueError(f"noise level {noise_level}: a step's noise exceeds the path's at the time it lands on")
        w1 = np.sqrt((t - d) ** 2 - s * s)  # on x_1: with s of fresh noise, t' in all
    else:
        s = np.sqrt(d) * sigma
        w1 = (t - d) - sigma * sigma * d / (2.0 * t)  # on x_1
    a = (w0 + w1).astype(np.float32)
    b = ((1.0 - t) * w1 - t * w0).astype(np.float32)
    return Schedule(t, a, b, s.astype(np.float32))


def stochastic_steps(schedule: Schedule, only=None) -> list[int]:
    """The steps of a stochastic schedule that have noise: the ones a transition's log-probability exists for. With
    `only`, those of them a rollout may draw its stochastic step from (each must be one that has noise)."""
    noisy = [k for k, s in enumerate(schedule.sigma) if s > 0.0]
    if only is None:
        return noisy
    chosen = sorted(set(int(k) for k in only))
    if not chosen or any(k not in noisy for k in chosen):
        raise ValueError(f"steps {list(only)}: a rollout's stochastic step is one of {noisy}")
    return chosen


def one_stochastic_step(ode: Schedule, sde: Schedule, k: int) -> Schedule:
    """The deterministic schedule with step k replaced by the stochastic one: the transition a policy-gradient update
    scores, one per environment step (piRL's hybrid ODE-SDE sampling)."""
    sigma = np.zeros(len(ode.times), dtype=np.float32)
    sigma[k] = sde.sigma[k]
    a, b = ode.a.copy(), ode.b.copy()
    a[k], b[k] = sde.a[k], sde.b[k]
    return Schedule(ode.times, a, b, sigma)


def excess_noise_variance(steps: int, noise_level: float) -> np.ndarray:
    """Per step, the variance the Euler-Maruyama transition carries beyond the path's own at the time it lands on
    (float64; see the module's note)."""
    t, d = _times(steps)
    sigma = _sde_sigma(t, noise_level).astype(np.float64)
    t, d = t.astype(np.float64), d.astype(np.float64)
    return d * d * (sigma**2 / t + sigma**4 / (4.0 * t * t))


LOG_SQRT_2PI = np.float32(0.5 * math.log(2.0 * math.pi))


def log_base(sigma) -> np.ndarray:
    """(-log s) - log(2 pi) / 2 in fp32 for a step's noise: the logarithm taken in double and rounded, the subtraction
    in fp32. A step that has no noise gets 0 (it is never scored)."""
    s = np.asarray(sigma, dtype=np.float32)
    safe = np.where(s > 0.0, s, np.float32(1.0))
    return np.where(s > 0.0, (-np.log(safe.astype(np.float64))).astype(np.float32) - LOG_SQRT_2PI, np.float32(0.0)).astype(np.float32)


def coefficients(sde: Schedule, k) -> np.ndarray:
    """Per transition, (a, b, s, base) of its scored step k: what the engine's log-probability reads
    (`Trainer.flow_log_prob`), fp32 [n, 4]."""
    k = np.asarray(k, dtype=np.int64)
    return np.stack([sde.a[k], sde.b[k], sde.sigma[k], log_base(sde.sigma)[k]], axis=1).astype(np.float32)


def log_prob_elements(v, x, x_next, coef, horizon: int, dims: int) -> np.ndarray:
    """A transition's Gaussian log-probability, element by element, over the first `horizon` actions and `dims`
    dimensions (the ones the environment executes): fp32 [batch, horizon, dims]. `coef` is `coefficients`' rows; the
    mean is formed as the engine forms it.

    This is the host's evaluation of the arithmetic the engine states for `Trainer.flow_log_prob`, every operation
    rounded on its own in fp32: the two give the same bits."""
    v, x, x_next = (np.asarray(t, dtype=np.float32) for t in (v, x, x_next))
    a, b, s, base = (coef[:, j].astype(np.float32)[:, None, None] for j in range(4))
    mean = a * x + b * v
    z = (x_next - mean) / s
    lp = base - np.float32(0.5) * z * z
    return lp[:, :horizon, :dims]


def joint_log_prob(elements) -> np.ndarray:
    """A transition's log-probability: its elements added in a fixed order, pair by pair (neighbours, then the sums'
    neighbours, an odd one carried to the next round).

    A sum whose order depends on the batch (a framework's own reduction over a short batch is not always the bits of
    the same rows reduced inside a long one) would give a rollout summed over its whole store and an update summed
    over a short last micro-batch different last places, and the ratio of an untouched policy would not be exactly 1.
    Here a row's sum is the same bits in any batch; the engine adds in this order (`Trainer.flow_log_prob`)."""
    flat = np.asarray(elements, dtype=np.float32).reshape(len(elements), -1)
    while flat.shape[1] > 1:
        n = flat.shape[1]
        pairs = flat[:, 0 : n - n % 2 : 2] + flat[:, 1::2]
        flat = np.concatenate([pairs, flat[:, n - 1 :]], axis=1) if n % 2 else pairs
    return flat[:, 0]


def log_prob_gradient(v, x, x_next, coef, g_log_prob, horizon: int, dims: int) -> np.ndarray:
    """The gradient at v of a loss whose gradient at each transition's log-probability is `g_log_prob` [batch]: the
    chain back through the elements' sum, the Gaussian's exponent and the mean, operation for operation in fp32 as the
    engine runs it (`Trainer.flow_ppo_backward`). Zero outside the scored part."""
    v, x, x_next = (np.asarray(t, dtype=np.float32) for t in (v, x, x_next))
    a, b, s = (coef[:, j].astype(np.float32)[:, None, None] for j in range(3))
    z = (x_next - (a * x + b * v)) / s
    g = np.zeros_like(v)
    g[:, :horizon, :dims] = (np.asarray(g_log_prob, dtype=np.float32) + np.float32(0.0))[:, None, None]
    g_square = -g
    g_z = g_square * (np.float32(0.5) * z) + (g_square * z) * np.float32(0.5)
    return (-(g_z / s)) * b
