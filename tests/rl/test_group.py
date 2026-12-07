"""A group's rows on rank 0 against one process's buffer, and the messages between ranks (CPU)."""

import numpy as np
import pytest

from flashrt_train import device
from flashrt_train.rl import group
from flashrt_train.rl.buffer import RolloutBuffer

LENGTHS = {0: 3, 1: 5, 2: 1, 3: 4, 4: 5, 5: 2}  # decisions per episode, by environment
CUT = (1, 4)  # the episodes the step limit cut: they leave a feature past their last row


def collect(envs, generator_of, capacity=32):
    """What a collector leaves for these environments' round: rows by decision, then by environment; an episode's
    features and rewards depend on the episode alone."""
    buf = RolloutBuffer(capacity, 2, 3, 4, None)
    rows_of, drawn = {j: [] for j in range(len(envs))}, {e: generator_of(e) for e in envs}
    for d in range(max(LENGTHS[e] for e in envs)):
        active = [j for j, e in enumerate(envs) if d < LENGTHS[e]]
        feat = np.stack([drawn[envs[j]].standard_normal(4, dtype=np.float32) for j in active])
        zeros = device.from_numpy(None, np.zeros((len(active), 2, 3), dtype=np.float32))
        row0 = buf.append(zeros, zeros, zeros, 1, device.from_numpy(None, feat))
        for k, j in enumerate(active):
            rows_of[j].append(row0 + k)
            buf.reward[row0 + k] = 5.0 if d == LENGTHS[envs[j]] - 1 and envs[j] not in CUT else 0.0
    for j, e in enumerate(envs):
        if e in CUT:
            buf.after[rows_of[j][-1]] = drawn[e].standard_normal(4, dtype=np.float32)
    steps = {j: 10 * LENGTHS[e] for j, e in enumerate(envs)}
    return buf, rows_of, steps, {j: envs[j] not in CUT for j in range(len(envs))}


@pytest.mark.parametrize("world", [1, 2, 3])
def test_the_ledger_is_one_process_buffer(world):
    w = np.random.default_rng(0).standard_normal(4).astype(np.float32)
    value = lambda feat: feat.numpy() @ w + np.float32(0.1)  # noqa: E731
    generator_of = lambda e: np.random.default_rng(100 + e)  # noqa: E731
    everyone = sorted(LENGTHS)
    one, rows_of, steps, _ = collect(everyone, generator_of)
    one.set_values(value)
    one.close_episodes(rows_of, steps, gamma=0.99, lam=0.95, max_steps=50)

    ledger = RolloutBuffer(32, 0, 0, 4, None)
    reports, buffers = [], []
    for rank in range(world):
        mine = group.share(len(everyone), rank, world)
        buf, rows, stp, success = collect(mine, generator_of)
        buffers.append(buf)
        reports.append(group.round_report(buf, 0, rows, stp, success, mine))
    places = group.merge_round(ledger, reports, value, gamma=0.99, lam=0.95, max_steps=50)
    assert ledger.n == one.n == sum(LENGTHS.values())
    assert np.array_equal(ledger.feat.numpy()[:one.n], one.feat.numpy()[:one.n])
    for name in ("reward", "value", "advantage", "returns", "weight"):
        assert np.array_equal(getattr(ledger, name)[:one.n], getattr(one, name)[:one.n]), name
    assert sorted(ledger.after) == sorted(one.after) and ledger.after_value == one.after_value
    seen = np.concatenate(places)
    assert sorted(seen.tolist()) == list(range(one.n))
    for rank, buf in enumerate(buffers):  # a rank's row and its place hold the same feature
        assert np.array_equal(buf.feat.numpy()[:buf.n], ledger.feat.numpy()[places[rank]])
        local_of = group.local_rows(one.n, places[rank])
        assert int((local_of >= 0).sum()) == buf.n and np.array_equal(local_of[places[rank]], np.arange(buf.n))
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


def test_rounds_collected_together_report_as_rounds_collected_in_turn():
    """Two rounds' rows interleaved in one buffer, reported by the rows each round names: the ledger, and each row's
    place in it, are those of the rounds collected one after the other."""
    w = np.random.default_rng(1).standard_normal(4).astype(np.float32)
    value = lambda feat: feat.numpy() @ w + np.float32(0.2)  # noqa: E731
    rounds = [[0, 1, 2], [3, 4, 5]]
    parts = [collect(envs, lambda e: np.random.default_rng(200 + e)) for envs in rounds]  # each round alone: rows by decision, then environment

    def ledger_of(reports_of):
        ledger = RolloutBuffer(32, 0, 0, 4, None)
        return ledger, [group.merge_round(ledger, [rep], value, gamma=0.99, lam=0.95, max_steps=50)[0] for rep in reports_of]

    in_turn, places_in_turn = ledger_of([group.round_report(buf, 0, rows, steps, success, envs)
                                         for (buf, rows, steps, success), envs in zip(parts, rounds)])
    # the same rows in one buffer, the two rounds' taking turns row by row
    total = sum(p[0].n for p in parts)
    both, where, at = RolloutBuffer(32, 2, 3, 4, None), [{}, {}], 0
    cursors = [0, 0]
    while at < total:
        for r, (buf, _, _, _) in enumerate(parts):
            if cursors[r] < buf.n:
                both.feat[at:at + 1].set(buf.feat.numpy()[cursors[r]:cursors[r] + 1])
                both.reward[at] = buf.reward[cursors[r]]
                if cursors[r] in buf.after:
                    both.after[at] = buf.after[cursors[r]]
                where[r][cursors[r]] = at
                cursors[r], at = cursors[r] + 1, at + 1
    both.n = total
    reports = [group.round_report(both, None, {i: [where[r][row] for row in of] for i, of in rows.items()}, steps, success, envs)
               for r, ((_, rows, steps, success), envs) in enumerate(zip(parts, rounds))]
    together, places = ledger_of(reports)
    assert together.n == in_turn.n == total
    assert np.array_equal(together.feat.numpy()[:total], in_turn.feat.numpy()[:total])
    for name in ("reward", "value", "advantage", "returns", "weight"):
        assert np.array_equal(getattr(together, name)[:total], getattr(in_turn, name)[:total]), name
    assert sorted(together.after) == sorted(in_turn.after) and together.after_value == in_turn.after_value
    for rep, place, before in zip(reports, places, places_in_turn):
        assert np.array_equal(place, before)  # a row's place does not depend on where it stood in the buffer
        assert np.array_equal(both.feat.numpy()[rep["rows"]], together.feat.numpy()[place])
    # what an update needs of this buffer: its rows are not the ledger's in order, and `local_rows` says which is which
    held = np.full(total, -1, dtype=np.int64)
    for rep, place in zip(reports, places):
        held[rep["rows"]] = place
    local_of = group.local_rows(total, held)
    assert not np.array_equal(local_of, np.arange(total))
    assert np.array_equal(both.feat.numpy()[local_of], together.feat.numpy()[:total])
