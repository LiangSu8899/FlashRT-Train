"""The critic of the frozen-prefix forms: a host-side head on the language model's features.

The prefix does not train, so its features are computed once in the rollout (`Trainer.policy_prefix_features`), kept
with the transition, and the head trains on them without the model in the loop.
"""

from __future__ import annotations

import torch


class ValueHead(torch.nn.Module):
    """An MLP from the prefix feature to a scalar value."""

    def __init__(self, dim: int, hidden: tuple[int, ...] = (1024, 512, 256)):
        super().__init__()
        layers, last = [], dim
        for width in hidden:
            layers += [torch.nn.Linear(last, width), torch.nn.ReLU()]
            last = width
        layers.append(torch.nn.Linear(last, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def huber(error, delta: float):
    return torch.where(error.abs() < delta, 0.5 * error * error, delta * (error.abs() - 0.5 * delta))


def clipped_value_loss(value, old_value, returns, clip: float, delta: float):
    """Per decision: the Huber loss of the new value or of the new value held within `clip` of the rollout's,
    whichever is larger."""
    held = old_value + (value - old_value).clamp(-clip, clip)
    return torch.max(huber(returns - value, delta), huber(returns - held, delta))
