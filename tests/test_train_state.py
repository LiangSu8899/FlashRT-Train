"""The training state's round trip through stand-in trainers (CPU): every byte back on one device and across groups
that share the optimizer's state differently, and a directory that does not fit refused before anything is written."""

import json
import os

import numpy as np
import pytest

from flashrt_train import train_state
from flashrt_train.train_state import load_training_state, read_training_state_meta, save_training_state

SIZES = [64, 6, 130]


class Param:
    def __init__(self, index, name, nbytes, grad=1):
        self.index, self.name, self.nbytes, self.grad = index, name, nbytes, grad


class Trainer:
    """Parameters and optimizer states as byte arrays. `world`/`rank`/`sharded` say which bytes of every state this
    trainer holds: all of them, or the rank's share of an even split. A frozen parameter comes first."""

    def __init__(self, seed, master=False, world=1, rank=0, sharded=False, sizes=SIZES):
        g = np.random.default_rng(seed)
        rand = lambda n: g.integers(0, 256, n, dtype=np.uint8)
        self.frozen = rand(10)
        self.values = [rand(n) for n in sizes]
        self.states = [{0: rand(2 * n), 1: rand(2 * n), **({2: rand(2 * n)} if master else {})} for n in sizes]
        self.optimizer_steps, self.world, self.rank, self.sharded = 7 * seed, world, rank, sharded
        self.writes, self.reset = [], False

    def params(self):
        return [Param(0, "frozen", 10, None)] + [Param(i + 1, f"layer{i}.weight", v.size) for i, v in enumerate(self.values)]

    def comm_world(self): return self.world if self.world > 1 else 0
    def comm_rank(self): return self.rank
    def state_bytes(self, i, which): return self.states[i - 1][which].size if which in self.states[i - 1] else 0

    def state_range(self, i):
        n = self.states[i - 1][0].size
        return (n * self.rank // self.world, n * (self.rank + 1) // self.world) if self.sharded else (0, n)

    def _inside(self, i, at, n):
        lo, hi = self.state_range(i)
        assert lo <= at and at + n <= hi, "a byte this trainer does not hold"

    def read_param_bytes(self, i, dst, offset=0): dst[:] = self.values[i - 1][offset:offset + dst.size]

    def write_param_bytes(self, i, src, offset=0):
        self.writes.append(("value", i))
        self.values[i - 1][offset:offset + src.size] = src

    def read_state(self, i, which, dst, offset=0):
        self._inside(i, offset, dst.size)
        dst[:] = self.states[i - 1][which][offset:offset + dst.size]

    def write_state(self, i, which, src, offset=0):
        self._inside(i, offset, src.size)
        self.writes.append((which, i))
        self.states[i - 1][which][offset:offset + src.size] = src

    def reset_optimizer_state(self): self.reset = True


def group(seed, world, sharded, master=False):
    """A group's ranks: the same run (the same bytes), each holding its share."""
    return [Trainer(seed, master, world, rank, sharded) for rank in range(world)]


def held_equal(a, b):
    """Whether trainer `b` holds, of everything it holds, the bytes of run `a`."""
    if any((x != y).any() for x, y in zip(a.values, b.values)):
        return False
    for i, states in enumerate(a.states):
        lo, hi = b.state_range(i + 1)
        if set(states) != set(b.states[i]) or any((states[w][lo:hi] != b.states[i][w][lo:hi]).any() for w in states):
            return False
    return True


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(train_state, "CHUNK_BYTES", 48)  # the larger states go through the buffer in several pieces


@pytest.mark.parametrize("master", [False, True])
@pytest.mark.parametrize("verify_crc", [False, True])
def test_one_device_gets_every_byte_and_the_step_count_back(tmp_path, master, verify_crc):
    a, b = Trainer(1, master), Trainer(2, master)
    meta = save_training_state(a, str(tmp_path), extra={"iteration": 12})
    assert meta["rank"] == 0 and meta["world"] == 1 and read_training_state_meta(str(tmp_path)) == meta
    assert sorted(os.listdir(tmp_path)) == ["state.rank0.bin", "state.rank0.json"]
    frozen = b.frozen.copy()
    out = load_training_state(b, str(tmp_path), verify_crc=verify_crc)
    assert out == {"optimizer_steps": 7, "world": 1, "extra": {"iteration": 12}}
    assert held_equal(a, b) and b.optimizer_steps == 7 and not b.reset and (b.frozen == frozen).all()


@pytest.mark.parametrize("saved, restored", [((2, True), (2, True)), ((2, True), (2, False)), ((2, True), (1, False)),
                                             ((2, False), (2, True)), ((1, False), (3, True)), ((3, True), (2, True))])
@pytest.mark.parametrize("verify_crc", [False, True])
def test_a_group_restores_what_a_group_sharing_the_state_differently_saved(tmp_path, saved, restored, verify_crc):
    for t in group(1, *saved, master=True):
        save_training_state(t, str(tmp_path))
    assert len(read_training_state_meta(str(tmp_path), None)) == saved[0]
    reference = Trainer(1, True)
    for t in group(5, *restored, master=True):
        load_training_state(t, str(tmp_path), verify_crc=verify_crc)
        assert held_equal(reference, t) and t.optimizer_steps == 7


def test_parameters_alone_start_a_new_optimizer(tmp_path):
    a, b = Trainer(1), Trainer(2)
    save_training_state(a, str(tmp_path))
    states = [{w: s.copy() for w, s in st.items()} for st in b.states]
    load_training_state(b, str(tmp_path), optimizer=False)
    assert all((x == y).all() for x, y in zip(a.values, b.values)) and b.reset and b.optimizer_steps == 14
    assert all((states[i][w] == b.states[i][w]).all() for i in range(len(states)) for w in states[i])


def refused(tmp_path, trainer, match):
    with pytest.raises(ValueError, match=match):
        load_training_state(trainer, str(tmp_path))
    assert not trainer.writes  # refused before anything was written


def test_a_state_that_does_not_fit_is_refused_before_anything_is_written(tmp_path):
    for t in group(1, 2, True):
        save_training_state(t, str(tmp_path))
    refused(tmp_path, Trainer(2, sizes=[64, 6]), "not the trainer's trained ones")
    refused(tmp_path, Trainer(2, sizes=[64, 6, 128]), "bytes in")
    refused(tmp_path, Trainer(2, master=True), "not this trainer's optimizer's")
    os.remove(tmp_path / "state.rank1.json")
    refused(tmp_path, Trainer(2), "saved by a group of 2")


def test_ranks_of_different_steps_and_a_short_file_are_refused(tmp_path):
    ranks = group(1, 2, True)
    save_training_state(ranks[0], str(tmp_path))
    ranks[1].optimizer_steps += 1
    save_training_state(ranks[1], str(tmp_path))
    refused(tmp_path, Trainer(2), "not of the same step")
    ranks[1].optimizer_steps -= 1
    save_training_state(ranks[1], str(tmp_path))
    with open(tmp_path / "state.rank1.bin", "r+b") as f:
        f.truncate(os.path.getsize(tmp_path / "state.rank1.bin") - 1)
    refused(tmp_path, Trainer(2), "its metadata says")


def test_a_missing_range_is_named_and_a_changed_byte_fails_its_crc(tmp_path):
    for t in group(1, 2, True):
        save_training_state(t, str(tmp_path))
    with open(tmp_path / "state.rank1.bin", "r+b") as f:
        f.seek(3)
        byte = f.read(1)
        f.seek(3)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="fail their CRC"):
        load_training_state(Trainer(2), str(tmp_path))
    load_training_state(Trainer(2), str(tmp_path), verify_crc=False)  # unchecked: the caller's choice
    path = tmp_path / "state.rank1.json"
    meta = json.loads(path.read_text())
    meta["pieces"] = meta["pieces"][1:]
    path.write_text(json.dumps(meta))
    refused(tmp_path, Trainer(2), "are in no rank's file")


def test_another_format_is_refused(tmp_path):
    save_training_state(Trainer(1), str(tmp_path))
    path = tmp_path / "state.rank0.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "format": "something/0"}))
    refused(tmp_path, Trainer(2), "has format")
