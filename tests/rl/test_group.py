"""A group's rows on rank 0 against one process's buffer, and the messages between ranks (CPU)."""

import numpy as np
import pytest
import torch

from flashrt_train.rl import group
from flashrt_train.rl.buffer import RolloutBuffer

LENGTHS = {0: 3, 1: 5, 2: 1, 3: 4, 4: 5, 5: 2}  # decisions per episode, by environment
CUT = (1, 4)  # the episodes the step limit cut: they leave a feature past their last row


def collect(envs, generator_of, capacity=32):
    """What a collector leaves for these environments' round: rows by decision, then by environment; an episode's
    features and rewards depend on the episode alone."""
    buf = RolloutBuffer(capacity, 2, 3, 4, "cpu")
    rows_of, drawn = {j: [] for j in range(len(envs))}, {e: generator_of(e) for e in envs}
    for d in range(max(LENGTHS[e] for e in envs)):
        active = [j for j, e in enumerate(envs) if d < LENGTHS[e]]
        feat = torch.stack([torch.randn(4, generator=drawn[envs[j]]) for j in active])
        row0 = buf.append(torch.zeros(len(active), 2, 3), torch.zeros(len(active), 2, 3), torch.zeros(len(active), 2, 3), 1, feat)
        for k, j in enumerate(active):
            rows_of[j].append(row0 + k)
            buf.reward[row0 + k] = 5.0 if d == LENGTHS[envs[j]] - 1 and envs[j] not in CUT else 0.0
    for j, e in enumerate(envs):
        if e in CUT:
            buf.after[rows_of[j][-1]] = torch.randn(4, generator=drawn[e])
    steps = {j: 10 * LENGTHS[e] for j, e in enumerate(envs)}
    return buf, rows_of, steps, {j: envs[j] not in CUT for j in range(len(envs))}


@pytest.mark.parametrize("world", [1, 2, 3])
def test_the_ledger_is_one_process_buffer(world):
    torch.manual_seed(0)
    head = torch.nn.Linear(4, 1)
    value = lambda feat: head(feat)[:, 0]  # noqa: E731
    generator_of = lambda e: torch.Generator().manual_seed(100 + e)  # noqa: E731
    everyone = sorted(LENGTHS)
    one, rows_of, steps, _ = collect(everyone, generator_of)
    one.set_values(value)
    one.close_episodes(rows_of, steps, gamma=0.99, lam=0.95, max_steps=50)

    ledger = RolloutBuffer(32, 0, 0, 4, "cpu")
    reports, buffers = [], []
    for rank in range(world):
        mine = group.share(len(everyone), rank, world)
        buf, rows, stp, success = collect(mine, generator_of)
        buffers.append(buf)
        reports.append(group.round_report(buf, 0, rows, stp, success, mine))
    places = group.merge_round(ledger, reports, value, gamma=0.99, lam=0.95, max_steps=50)
    assert ledger.n == one.n == sum(LENGTHS.values())
    for name in ("feat", "reward", "value", "advantage", "returns", "weight"):
        assert torch.equal(getattr(ledger, name)[:one.n], getattr(one, name)[:one.n]), name
    assert sorted(ledger.after) == sorted(one.after) and ledger.after_value == one.after_value
    seen = np.concatenate(places)
    assert sorted(seen.tolist()) == list(range(one.n))
    for rank, buf in enumerate(buffers):  # a rank's row and its place hold the same feature
        assert torch.equal(buf.feat[:buf.n], ledger.feat[torch.from_numpy(places[rank])])
        local_of = group.local_rows(one.n, places[rank], "cpu")
        assert int((local_of >= 0).sum()) == buf.n and torch.equal(local_of[torch.from_numpy(places[rank])], torch.arange(buf.n))
    if world == 1:
        assert places[0].tolist() == list(range(one.n))


def test_share():
    assert [group.share(8, r, 2) for r in range(2)] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    with pytest.raises(ValueError, match="divide"):
        group.share(9, 0, 2)


def test_one_rank_keeps_its_messages():
    link = group.Link()
    assert link.root and link.gather("a") == ["a"] and link.scatter(["b"]) == "b" and link.broadcast("c") == "c"


def _echo(path, link):
    total = link.gather(link.rank + 1)
    mine = link.scatter([f"for {k}" for k in range(link.world)] if link.root else None)
    word = link.broadcast("all" if link.root else None)
    with open(f"{path}.{link.rank}", "w") as f:
        f.write(f"{total} {mine} {word}")


def _fail(link):
    if link.rank == 1:
        raise SystemExit(3)
    link.gather(None)  # rank 0 waits for a rank that is gone


def test_ranks_exchange_messages_and_a_failure_stops_the_group(tmp_path):
    group.spawn(_echo, 3, (str(tmp_path / "out"),))
    assert (tmp_path / "out.0").read_text() == "[1, 2, 3] for 0 all"
    assert [(tmp_path / f"out.{k}").read_text() for k in (1, 2)] == ["None for 1 all", "None for 2 all"]
    with pytest.raises(RuntimeError, match="rank 1 exited with code 3"):
        group.spawn(_fail, 2)
