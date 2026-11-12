"""Returns and advantages over an episode's decisions.

A decision is one action chunk (the environment executes it whole and answers with one reward), so discounting and
the GAE recursion run per chunk.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def gae(rewards: Sequence[float], values: Sequence[float], gamma: float, lam: float, bootstrap: float = 0.0):
    """Generalized advantage estimates and returns of one episode, first decision first.

    `bootstrap` is the value after the last decision: 0 where the episode ended (success, or the step limit treated as
    an end), the critic's estimate of the next state where it was only cut off."""
    advantages, returns = [0.0] * len(rewards), [0.0] * len(rewards)
    next_value, running = float(bootstrap), 0.0
    for i in reversed(range(len(rewards))):
        value = float(values[i])
        delta = float(rewards[i]) + gamma * next_value - value
        running = delta + gamma * lam * running
        advantages[i], returns[i] = running, running + value
        next_value = value
    return advantages, returns


def normalize(advantages: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Zero mean and unit deviation over the iteration's decisions."""
    return (advantages - advantages.mean()) / (advantages.std() + eps)
