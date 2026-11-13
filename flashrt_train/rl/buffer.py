"""An iteration's transitions: what the rollout hands the update.

One row per decision (an action chunk): the scored denoising step's input x, the velocity the rollout computed there,
the point it moved to, which step it was, the prefix feature, the reward; the critic's value of the feature is set
after the collection. Advantages, returns and loss weights are filled in when an episode closes. An episode the step
limit cut may leave, under its last row, the feature of the observation after it (`after`): the critic's value of
that is what the episode's returns are bootstrapped from; without it the limit is an end.
"""

from __future__ import annotations

import torch

from .returns import gae


class RolloutBuffer:
    def __init__(self, slots: int, horizon: int, action_dim: int, feature_dim: int, device):
        shape = (slots, horizon, action_dim)
        self.n = 0
        self.x = torch.empty(shape, device=device)
        self.v = torch.empty(shape, device=device)
        self.x_next = torch.empty(shape, device=device)
        self.k = torch.zeros(slots, dtype=torch.long, device=device)
        self.feat = torch.empty(slots, feature_dim, device=device)
        self.value = torch.zeros(slots, device=device)
        self.reward = torch.zeros(slots, device=device)
        self.advantage, self.returns, self.weight = torch.zeros(slots), torch.zeros(slots), torch.zeros(slots)
        self.after, self.after_value = {}, {}  # by an episode's last row: the feature past the step limit, its value

    def append(self, x, v, x_next, k: int, feat) -> int:
        """Stores a batch of decisions that share the scored step k; returns its first row."""
        row0, n = self.n, x.shape[0]
        rows = slice(row0, row0 + n)
        self.x[rows], self.v[rows], self.x_next[rows] = x, v, x_next
        self.k[rows] = k
        self.feat[rows] = feat
        self.n = row0 + n
        return row0

    def append_features(self, feat, reward) -> int:
        """Rows that carry only what the critic reads, their features and rewards (a group's rows on rank 0, where the
        transitions themselves stay with the ranks that collected them); returns the first row."""
        row0, n = self.n, feat.shape[0]
        self.feat[row0:row0 + n], self.reward[row0:row0 + n] = feat, reward
        self.n = row0 + n
        return row0

    @torch.no_grad()
    def set_values(self, value_head, first: int = 0, chunk: int = 1024) -> None:
        """The critic's values of rows `first` on, from the stored features in chunks of a fixed size counted from
        `first`: a value then does not depend on the batch its decision was served in, only on where its row is. The
        features past the step limit are valued one at a time."""
        for lo in range(first, self.n, chunk):
            hi = min(lo + chunk, self.n)
            self.value[lo:hi] = value_head(self.feat[lo:hi])
        for row, feat in self.after.items():
            if row >= first:
                self.after_value[row] = float(value_head(feat[None])[0])

    def close_episodes(self, rows_of: dict, steps_of: dict, *, gamma: float, lam: float, max_steps: int) -> None:
        """GAE over each finished episode's rows (after `set_values`), bootstrapped past its end only where the step
        limit cut it and left a feature (`after`), and its loss weight: every episode weighs the same whatever its
        length, so a decision's loss is divided by its episode's share of the step limit."""
        values, rewards = self.value.cpu(), self.reward.cpu()
        for i, rows in rows_of.items():
            adv, ret = gae([float(rewards[r]) for r in rows], [float(values[r]) for r in rows], gamma, lam,
                           bootstrap=self.after_value.get(rows[-1], 0.0))
            for r, a, g in zip(rows, adv, ret):
                self.advantage[r], self.returns[r] = a, g
                self.weight[r] = max_steps / steps_of[i]
