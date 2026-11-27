"""An environment without a simulator: episodes of addressed length, views of addressed pixels.

For the loop's own checks and timings, where what matters is the policy's and the update's arithmetic on a realistic
schedule of decisions and not what the actions do. An episode's length and every view are functions of the pool's
seed, the environment, the episode's initial state and the decision: the same episode is the same episode, whatever
runs beside it. The actions are received and not read.

`Pool` has the interface `collect.Collector` takes (`flashrt_train.rl.envs.libero.EnvPool`'s); `Policy` is the model
behind the policy schedule with token ids as prompts and the model's first dimensions as the environment's actions.
"""

import numpy as np

from ..views import ViewPolicy

ACTION_DIM, ENV_ACTION_DIM = 32, 7
VIEWS, LENGTH = 0, 1  # streams of the pool's draws


class Pool:
    """`n` environments. An episode runs `chunks(initial state)` decisions and then succeeds, unless that is more than
    `max_chunks`: then it runs until the collector's step limit cuts it."""

    def __init__(self, n, *, seed=0, min_chunks=2, max_chunks=6, cut_share=0.25, size=224, first=0):
        self.n, self.seed, self.first, self.size = n, int(seed), first, size
        self.min_chunks, self.max_chunks, self.cut_share = min_chunks, max_chunks, cut_share
        self.procs = []
        self._start, self._decision, self._pending = [0] * n, [0] * n, [0] * n

    def _generator(self, stream, a, b, c):
        return np.random.Generator(np.random.Philox(key=[self.seed, 100 + stream], counter=[int(a), int(b), int(c), 0]))

    def chunks(self, env, start):
        """Decisions until the episode succeeds; None: it never does."""
        g = self._generator(LENGTH, self.first + env, start, 0)
        if g.random() < self.cut_share:
            return None
        return int(g.integers(self.min_chunks, self.max_chunks + 1))

    def _observation(self, env):
        g = self._generator(VIEWS, self.first + env, self._start[env], self._decision[env])
        views = np.frombuffer(g.bytes(2 * self.size * self.size * 3), dtype=np.uint8).reshape(2, self.size, self.size, 3)
        return {"image": views[0], "wrist_image": views[1]}

    def reset(self, ids, init_states, scene_seeds=None):
        for i, state in zip(ids, init_states):
            self._start[i], self._decision[i] = int(np.asarray(state).reshape(-1)[0]), 0
        return [({"cmd": "reset"}, self._observation(i)) for i in ids]

    def send_step(self, ids, actions, record=False) -> None:
        for i, a in zip(ids, actions):
            self._pending[i] = len(a)
            self._decision[i] += 1

    def receive(self, ids):
        out = []
        for i in ids:
            planned = self.chunks(i, self._start[i])
            out.append(({"steps": self._pending[i], "success": planned is not None and self._decision[i] >= planned}, self._observation(i)))
        return out

    def step(self, ids, actions, record=False):
        self.send_step(ids, actions, record)
        return self.receive(ids)

    def close(self):
        pass


class Policy(ViewPolicy):
    """A checkpoint behind the policy schedule for the synthetic pool. A prompt is a sequence of token ids."""

    def tokens(self, prompts):
        rows, masks = np.zeros((len(prompts), self.text_tokens), dtype=np.int64), np.zeros((len(prompts), self.text_tokens), dtype=np.uint8)
        for r, ids in enumerate(prompts):
            if len(ids) > self.text_tokens:
                raise ValueError(f"prompt of {len(ids)} tokens does not fit {self.text_tokens} text columns")
            rows[r, : len(ids)], masks[r, : len(ids)] = ids, 1
        return rows, masks

    def env_actions(self, raw):
        return (raw if isinstance(raw, np.ndarray) else raw.numpy())[..., :ENV_ACTION_DIM].astype(np.float32)


def prompt(env, *, seed=0, vocabulary=2000, low=8, high=24):
    """An environment's prompt: token ids of an addressed length, the same at every decision."""
    g = np.random.Generator(np.random.Philox(key=[int(seed), 102], counter=[int(env), 0, 0, 0]))
    return tuple(int(t) for t in g.integers(10, vocabulary, size=int(g.integers(low, high + 1))))
