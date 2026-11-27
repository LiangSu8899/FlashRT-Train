"""RECAP's value function on the host's model (`flashrt_train.rl.recap`, `examples/recap_value.py`): the head over the
backbone's features and the distributional loss, under the host framework's autograd. The engine has no value
objective; the definitions these follow are `rl.recap`'s (`bin_index`, `expected_value`, `distributional_loss`), and
`tests/rl/test_recap.py` holds the two forms together.
"""

from __future__ import annotations

import torch

from flashrt_train.rl.recap import BINS


def bin_centers(bins: int = BINS, device=None) -> torch.Tensor:
    return torch.linspace(-1.0, 0.0, bins, device=device)


def bin_index(returns: torch.Tensor, bins: int = BINS) -> torch.Tensor:
    """The bin of a return in [-1, 0]: the nearest center."""
    return ((returns + 1.0) * (bins - 1)).round().clamp(0, bins - 1).long()


def expected_value(logits: torch.Tensor) -> torch.Tensor:
    """The mean of the predicted distribution over the bins' centers."""
    return torch.softmax(logits.float(), dim=-1) @ bin_centers(logits.shape[-1], logits.device)


def distributional_loss(logits: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """Per sample: the cross-entropy between the predicted distribution and the return's bin (eq. 1)."""
    return torch.nn.functional.cross_entropy(logits.float(), bin_index(returns, logits.shape[-1]), reduction="none")


class DistributionalValueHead(torch.nn.Module):
    """An MLP from a feature to the logits of the return's bins."""

    def __init__(self, dim: int, hidden: tuple[int, ...] = (1024, 512, 256), bins: int = BINS):
        super().__init__()
        layers, last = [], dim
        for width in hidden:
            layers += [torch.nn.Linear(last, width), torch.nn.ReLU()]
            last = width
        layers.append(torch.nn.Linear(last, bins))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
