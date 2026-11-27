"""The checkpoint's round trip through a stand-in trainer (CPU): every byte back, and a file that does not fit refused."""

import json
import struct

import numpy as np
import pytest

from flashrt_train.rl import checkpoint


class Param:
    def __init__(self, index, name, nbytes, dtype=None, shape=None):
        self.index, self.name, self.nbytes, self.dtype, self.shape = index, name, nbytes, dtype, shape


class Trainer:
    """Parameters and optimizer states as byte arrays; `master` says whether the fp32 master copies exist."""

    def __init__(self, sizes, master, seed):
        g = np.random.default_rng(seed)
        rand = lambda n: g.integers(0, 256, size=n, dtype=np.uint8)  # noqa: E731
        self.values = [rand(n) for n in sizes]
        self.states = [{0: rand(2 * n), 1: rand(2 * n), **({2: rand(2 * n)} if master else {})} for n in sizes]
        self.optimizer_steps = 0
        self.held = None  # a sharded rank's slice of every state, when set

    def read_param_bytes(self, i, dst, offset=0): dst[:] = self.values[i][offset:offset + len(dst)]
    def write_param_bytes(self, i, src, offset=0): self.values[i][offset:offset + len(src)] = src
    def state_bytes(self, i, which): return len(self.states[i][which]) if which in self.states[i] else 0
    def state_range(self, i): return (0, len(self.states[i][0])) if self.held is None else self.held
    def read_state(self, i, which, dst, offset=0): dst[:] = self.states[i][which][offset:offset + len(dst)]
    def write_state(self, i, which, src, offset=0): self.states[i][which][offset:offset + len(src)] = src


class Critic:
    """A head's state as the engine's hands it out: per tensor its values and AdamW's two moments, and a step count."""

    shapes = [(8, 16), (8,), (1, 8), (1,)]

    def __init__(self, seed):
        g = np.random.default_rng(seed)
        self.state = {which: [g.standard_normal(s, dtype=np.float32) for s in self.shapes] for which in (0, 1, 2)}
        self.steps = seed

    def read(self, which): return [a.copy() for a in self.state[which]]
    def write(self, which, tensors): self.state[which] = [np.array(a, dtype=np.float32) for a in tensors]


def same(a, b):
    return all(np.array_equal(a.values[i], b.values[i]) and a.states[i].keys() == b.states[i].keys()
               and all(np.array_equal(a.states[i][k], b.states[i][k]) for k in a.states[i]) for i in range(len(a.values)))


@pytest.mark.parametrize("master", [True, False])
def test_round_trip(tmp_path, master, monkeypatch):
    monkeypatch.setattr(checkpoint, "CHUNK_BYTES", 48)  # a parameter then goes through the buffer in several ranges
    sizes = [64, 6, 128]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    a, head_a = Trainer(sizes, master, 1), Critic(1)
    a.optimizer_steps = 48
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, a, trained, head_a, 7, extra={"note": "x"})
    b, head_b = Trainer(sizes, master, 2), Critic(2)
    info = checkpoint.load(path, b, trained, head_b)
    assert info == {"iteration": 7, "extra": {"note": "x"}} and b.optimizer_steps == 48
    assert same(a, b)
    assert head_b.steps == head_a.steps and all(np.array_equal(x, y) for k in (0, 1, 2) for x, y in zip(head_a.state[k], head_b.state[k]))


def test_the_file_is_a_safetensors_container_with_the_parameters_typed(tmp_path):
    sizes = [64, 6]
    trained = [Param(0, "layer0.weight", 64, "f32", (4, 4)), Param(1, "layer1.bias", 6, "bf16", (3,))]
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, Trainer(sizes, True, 1), trained, Critic(1), 3)
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        data = f.read()
    assert length % 8 == 0 and header["__metadata__"]["format"] == checkpoint.FORMAT and header["__metadata__"]["iteration"] == "3"
    assert header["value/layer0.weight"] == {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}
    assert header["value/layer1.bias"]["dtype"] == "BF16" and header["master/layer1.bias"]["dtype"] == "U8"
    assert header["critic/values/0"]["shape"] == [8, 16]
    ends = sorted(e["data_offsets"] for name, e in header.items() if name != "__metadata__")
    assert ends[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ends, ends[1:])) and ends[-1][1] == len(data)  # back to back, nothing else


def test_a_checkpoint_of_another_form_is_refused(tmp_path):
    sizes = [64, 6]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    a, head = Trainer(sizes, True, 1), Critic(1)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, a, trained, head, 1)
    with pytest.raises(ValueError):  # another optimizer: no master copies to restore into
        checkpoint.load(path, Trainer(sizes, False, 2), trained, head)
    with pytest.raises(ValueError):  # another set of trained parameters
        checkpoint.load(path, Trainer(sizes + [8], True, 2), trained + [Param(2, "extra.weight", 8)], head)
    with pytest.raises(ValueError):  # another size
        checkpoint.load(path, Trainer([64, 8], True, 2), [Param(0, "layer0.weight", 64), Param(1, "layer1.weight", 8)], head)
    other = Critic(1)
    other.shapes = [(4, 16), (4,), (1, 4), (1,)]
    with pytest.raises(ValueError):  # another critic
        checkpoint.load(path, Trainer(sizes, True, 2), trained, other)


def test_a_sharded_rank_is_refused(tmp_path):
    sizes = [64, 6]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    whole, head = Trainer(sizes, True, 1), Critic(1)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, whole, trained, head, 1)
    slice_ = Trainer(sizes, True, 2)
    slice_.held = (0, 64)
    before = [v.copy() for v in slice_.values]
    with pytest.raises(ValueError):
        checkpoint.save(str(tmp_path / "slice.ckpt"), slice_, trained, head, 1)
    with pytest.raises(ValueError):
        checkpoint.load(path, slice_, trained, head)
    assert all(np.array_equal(x, y) for x, y in zip(before, slice_.values))  # refused before anything was written
