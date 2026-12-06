"""The loop on several devices: what the ranks of a data-parallel group tell each other outside the engine.

Every rank is a process with the whole policy on its own device, its own share of the environments and the prefix
records of the transitions it collected; the records are what does not fit on one device, and they never move. An
episode is addressed (`draws.Draws`) and the engine's result for it does not depend on its batch, so the ranks
together collect the episodes one process would have collected, bit for bit.

What is small goes to rank 0, which keeps the group's rows in the order one process would have written them (by
round, then by decision, then by environment): the prefix features, the rewards, the critic and everything computed
from them. The critic's values, the advantages and the critic's own update are then one process's, operation for
operation. What comes back to a rank is, for each of its rows, the row's place in that order, its advantage and its
loss weight.

The policy's update is the engine's: the global batches are drawn over the group's rows, every rank runs the backwards
of the rows it holds (`ppo.update`, any number per batch, none included) and the optimizer step reduces the ranks'
accumulated gradients. Against one process, the policy's gradient is the same sum in another order.

`Link` carries the messages (one rank: nothing leaves the process); `spawn` starts a rank per device.
"""

from __future__ import annotations

import multiprocessing
import queue

import numpy as np

from flashrt_train import device


class Link:
    """Messages between the ranks, through rank 0. Every rank makes the same calls in the same order."""

    def __init__(self, rank: int = 0, world: int = 1, up=None, down=None, timeout: float = 3600.0):
        self.rank, self.world, self.root = rank, world, rank == 0
        self._up, self._down, self._timeout = up, down, timeout

    def gather(self, item):
        """Every rank's item, by rank, on rank 0; None on the others."""
        if not self.root:
            self._up.put((self.rank, item))
            return None
        items = [item] + [None] * (self.world - 1)
        for _ in range(self.world - 1):
            rank, other = self._up.get(timeout=self._timeout)
            items[rank] = other
        return items

    def scatter(self, items=None):
        """Rank 0 hands every rank its item (`items`, by rank); each rank gets its own."""
        if not self.root:
            return self._down[self.rank].get(timeout=self._timeout)
        for rank in range(1, self.world):
            self._down[rank].put(items[rank])
        return items[0]

    def broadcast(self, item=None):
        """Rank 0's item, on every rank."""
        return self.scatter([item] * self.world if self.root else None)


def _rank_main(target, rank, world, up, down, args):
    target(*args, Link(rank, world, up, down))


def spawn(target, world: int, args: tuple = ()) -> None:
    """`target(*args, link)` in one new process per rank, until all have returned. A rank that fails must not leave
    the others waiting for it in a reduction: they are stopped, and the failure is raised here."""
    ctx = multiprocessing.get_context("spawn")
    up, down = ctx.Queue(), [ctx.Queue() for _ in range(world)]
    procs = [ctx.Process(target=_rank_main, args=(target, rank, world, up, down, args)) for rank in range(world)]
    for p in procs:
        p.start()
    failed = None
    while failed is None and any(p.is_alive() for p in procs):
        for rank, p in enumerate(procs):
            p.join(timeout=0.5)
            if p.exitcode not in (None, 0):
                failed = rank
                break
    if failed is None:
        failed = next((rank for rank, p in enumerate(procs) if p.exitcode != 0), None)
    if failed is not None:
        for p in procs:
            if p.is_alive():
                p.kill()
        raise RuntimeError(f"rank {failed} exited with code {procs[failed].exitcode}")


def share(count: int, rank: int, world: int) -> list[int]:
    """The environments (of `count`) that are this rank's: equal contiguous shares."""
    if count % world:
        raise ValueError(f"{count} environments do not divide among {world} ranks")
    each = count // world
    return list(range(rank * each, (rank + 1) * each))


def round_report(buffer, first_row, rows_of: dict, steps: dict, success: dict, env_ids) -> dict:
    """What rank 0 needs of the round this rank just collected (rows `first_row` on of its buffer): where each row
    stands in its episode, what the critic reads of it, and how each episode ended. `env_ids` are the group's names
    of this rank's environments. With `first_row` None the round's rows are the ones `rows_of` names, wherever they
    stand (rounds collected at the same time leave theirs interleaved). `rows` lists the buffer's rows the report is
    of, in its order: what `merge_round` returns for the rank is the ledger's row of each."""
    if first_row is None:
        rows = np.sort(np.asarray([row for of in rows_of.values() for row in of], dtype=np.int64))
    else:
        rows = np.arange(first_row, buffer.n, dtype=np.int64)
    n = len(rows)
    at = {int(row): j for j, row in enumerate(rows)}
    decision, env = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    after = {}
    for i, of in rows_of.items():
        for d, row in enumerate(of):
            decision[at[row]], env[at[row]] = d, env_ids[i]
        if of and of[-1] in buffer.after:
            after[env_ids[i]] = np.asarray(buffer.after[of[-1]], dtype=np.float32)
    if n == 0 or int(rows[-1] - rows[0]) + 1 == n:  # one stretch of the buffer
        start = int(rows[0]) if n else buffer.n
        feat = buffer.feat[start:start + n].numpy()
    else:
        feat = buffer.feat.take(device.from_numpy(buffer.trainer, rows)).numpy()
    return {"decision": decision, "env": env, "feat": feat, "reward": buffer.reward[rows].copy(), "after": after, "rows": rows,
            "steps": {env_ids[i]: steps[i] for i in rows_of}, "success": {env_ids[i]: bool(success[i]) for i in rows_of}}


def merge_round(ledger, reports: list, values_of, *, gamma: float, lam: float, max_steps: int) -> list:
    """Rank 0: the ranks' rows of one round into the ledger, in the order one process would have written them (by
    decision, then by environment), their values (`values_of`, as `RolloutBuffer.set_values` takes it) and their
    episodes' returns. Returns, per rank, the ledger's row of each of the rank's rows."""
    decision = np.concatenate([r["decision"] for r in reports])
    env = np.concatenate([r["env"] for r in reports])
    order = np.lexsort((env, decision))
    first = ledger.append_features(np.concatenate([r["feat"] for r in reports])[order], np.concatenate([r["reward"] for r in reports])[order])
    place = np.empty(len(order), dtype=np.int64)
    place[order] = first + np.arange(len(order))
    rows_of = {}
    for k in order:  # an episode's rows in the order of its decisions
        rows_of.setdefault(int(env[k]), []).append(int(place[k]))
    steps = {}
    for r in reports:
        steps.update(r["steps"])
        for e, feat in r["after"].items():
            ledger.after[rows_of[e][-1]] = feat
    ledger.set_values(values_of, first=first)
    ledger.close_episodes(rows_of, steps, gamma=gamma, lam=lam, max_steps=max_steps)
    bounds = np.cumsum([0] + [len(r["decision"]) for r in reports])
    return [place[bounds[k]:bounds[k + 1]] for k in range(len(reports))]


def local_rows(count: int, places) -> np.ndarray:
    """For a rank whose rows stand at `places` in the ledger: the map from a ledger row to the rank's row (-1 where
    the row is another rank's)."""
    local_of = np.full(count, -1, dtype=np.int64)
    local_of[np.asarray(places, dtype=np.int64)] = np.arange(len(places))
    return local_of
