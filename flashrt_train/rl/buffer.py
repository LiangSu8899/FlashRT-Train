"""An iteration's transitions: what the rollout hands the update.

One row per decision (an action chunk): the scored denoising step's input x, the velocity the rollout computed there,
the point it moved to, which step it was, the prefix feature, the reward; the critic's value of the feature is set
after the collection. Advantages, returns and loss weights are filled in when an episode closes. An episode the step
limit cut may leave, under its last row, the feature of the observation after it (`after`): the critic's value of
that is what the episode's returns are bootstrapped from; without it the limit is an end.

What the engine reads stays on the device (`flashrt_train.device.Array`: x, v, x_next, the features); what the host
computes with is numpy (the step's index, values, rewards, advantages, returns, weights).
"""

from __future__ import annotations

import numpy as np

from flashrt_train import device

from .returns import gae


class RolloutBuffer:
    def __init__(self, slots: int, horizon: int, action_dim: int, feature_dim: int, trainer):
        shape = (slots, horizon, action_dim)
        self.trainer, self.n = trainer, 0
        self.x, self.v, self.x_next = (device.Array(trainer, shape) for _ in range(3))
        self.feat = device.Array(trainer, (slots, feature_dim))
        self.k = np.zeros(slots, dtype=np.int64)
        self.value, self.reward, self.advantage, self.returns, self.weight = (np.zeros(slots, dtype=np.float32) for _ in range(5))
        self.after, self.after_value = {}, {}  # by an episode's last row: the feature past the step limit (host), its value

    def next_rows(self, n: int) -> slice:
        """The rows the next `append` of n decisions fills: what the engine can write a batch's features into directly."""
        return slice(self.n, self.n + n)

    def append(self, x, v, x_next, k: int, feat=None) -> int:
        """Stores a batch of decisions that share the scored step k (device arrays [n, horizon, action_dim]); returns its
        first row. `feat` (device [n, feature_dim]) is copied in, or None when the features were written in place
        (`next_rows`)."""
        row0, n = self.n, x.shape[0]
        rows = slice(row0, row0 + n)
        self.x[rows].copy_(x)
        self.v[rows].copy_(v)
        self.x_next[rows].copy_(x_next)
        self.k[rows] = k
        if feat is not None:
            self.feat[rows].copy_(feat)
        self.n = row0 + n
        return row0

    def append_features(self, feat, reward) -> int:
        """Rows that carry only what the critic reads, their features and rewards as host arrays (a group's rows on
        rank 0, where the transitions themselves stay with the ranks that collected them); returns the first row."""
        row0, n = self.n, len(feat)
        self.feat[row0:row0 + n].set(feat)
        self.reward[row0:row0 + n] = reward
        self.n = row0 + n
        return row0

    def set_values(self, values_of, first: int = 0, chunk: int = 1024) -> None:
        """The critic's values of rows `first` on, from the stored features in chunks of a fixed size counted from
        `first`. `values_of(features)` takes a device array [m, feature_dim] and returns the m values on the host. The
        features past the step limit are valued one at a time."""
        for lo in range(first, self.n, chunk):
            hi = min(lo + chunk, self.n)
            self.value[lo:hi] = values_of(self.feat[lo:hi])
        for row, feat in self.after.items():
            if row >= first:
                self.after_value[row] = float(values_of(device.from_numpy(self.trainer, np.asarray(feat, dtype=np.float32)[None]))[0])

    def close_episodes(self, rows_of: dict, steps_of: dict, *, gamma: float, lam: float, max_steps: int) -> None:
        """GAE over each finished episode's rows (after `set_values`), bootstrapped past its end only where the step
        limit cut it and left a feature (`after`), and its loss weight: every episode weighs the same whatever its
        length, so a decision's loss is divided by its episode's share of the step limit."""
        for i, rows in rows_of.items():
            adv, ret = gae([float(self.reward[r]) for r in rows], [float(self.value[r]) for r in rows], gamma, lam,
                           bootstrap=self.after_value.get(rows[-1], 0.0))
            for r, a, g in zip(rows, adv, ret):
                self.advantage[r], self.returns[r] = a, g
                self.weight[r] = max_steps / steps_of[i]
