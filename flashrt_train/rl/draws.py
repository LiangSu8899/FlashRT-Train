"""A rollout's random draws as functions of what they are for.

A sampler fed from one stream gives a decision the noise that happens to be next: change how many environments run,
which of them are still active, or the order batches are formed in, and every trajectory after that point changes. Here
a draw is addressed instead: by the run's seed, by a stream (what the draw is), by the episode's key and by the
decision's index within the episode. With a width-invariant engine a trajectory is then a function of the weights and
of its key alone, and a collection that is batched, split or interleaved differently can be compared with the plain
one bit for bit.

The generator is Philox (counter based): the seed and the stream are its key, the address its counter.
"""

from __future__ import annotations

import numpy as np

NOISE, STEP_NOISE, STEP_INDEX, VALUE_INIT, ORDER = 0, 1, 2, 3, 4  # streams: what a draw is


class Draws:
    def __init__(self, seed: int):
        self.seed = int(seed)

    def _generator(self, stream: int, a: int, b: int, c: int) -> np.random.Generator:
        return np.random.Generator(np.random.Philox(key=[self.seed, stream], counter=[int(a), int(b), int(c), 0]))

    def normal(self, stream: int, episode: tuple[int, int], decision: int, shape) -> np.ndarray:
        """Standard normals (float32) for one decision of one episode; `episode` is (space, id), the space keeping
        apart kinds of episodes that count their ids separately (training, evaluation)."""
        return self._generator(stream, episode[0], episode[1], decision).standard_normal(shape, dtype=np.float32)

    def normals(self, stream: int, episodes, decisions, shape) -> np.ndarray:
        """One block per episode, stacked: what a batch of decisions needs, whatever the batch is."""
        return np.stack([self.normal(stream, e, d, shape) for e, d in zip(episodes, decisions)])

    def uniform(self, stream: int, key: tuple[int, int], index: int) -> float:
        """A uniform draw in [0, 1) for one use of one item (`key`, counted by `index`: a training sample at an epoch)."""
        return float(self._generator(stream, key[0], key[1], index).random())

    def index(self, round_key: tuple[int, int], decision: int, n: int) -> int:
        """An integer in [0, n) shared by every episode of a collection round at the same decision index (the
        sampler takes one schedule per batch)."""
        return int(self._generator(STEP_INDEX, round_key[0], round_key[1], decision).integers(0, n))

    def permutation(self, key: tuple[int, int], index: int, n: int) -> np.ndarray:
        """A permutation of [0, n) for one use (`key`, counted by `index`): the order an update reads an iteration's
        rows in."""
        return self._generator(ORDER, key[0], key[1], index).permutation(n).astype(np.int64)
