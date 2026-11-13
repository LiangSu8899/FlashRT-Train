"""The checkpoint's round trip through a stand-in trainer (CPU): every byte back, and a file that does not fit refused."""

import pytest
import torch

from flashrt_train.rl import checkpoint
from flashrt_train.rl.value import ValueHead


class Param:
    def __init__(self, index, name, nbytes):
        self.index, self.name, self.nbytes = index, name, nbytes


class Trainer:
    """Parameters and optimizer states as byte tensors; `master` says whether the fp32 master copies exist."""

    def __init__(self, sizes, master, seed):
        g = torch.Generator().manual_seed(seed)
        rand = lambda n: torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
        self.values = [rand(n) for n in sizes]
        self.states = [{0: rand(2 * n), 1: rand(2 * n), **({2: rand(2 * n)} if master else {})} for n in sizes]
        self.optimizer_steps = 0
        self.held = None  # a sharded rank's slice of every state, when set

    def read_param_bytes(self, i, dst): dst.copy_(self.values[i])
    def write_param_bytes(self, i, src): self.values[i] = src.clone()
    def state_bytes(self, i, which): return self.states[i][which].numel() if which in self.states[i] else 0
    def state_range(self, i): return (0, self.states[i][0].numel()) if self.held is None else self.held
    def read_state(self, i, which, dst): dst.copy_(self.states[i][which])
    def write_state(self, i, which, src): self.states[i][which] = src.clone()


def critic(seed):
    torch.manual_seed(seed)
    head = ValueHead(16, hidden=(8,))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    head(torch.randn(4, 16)).sum().backward()
    opt.step()
    return head, opt


def test_the_states_are_one_storage_and_a_file_of_separate_ones_still_loads(tmp_path):
    sizes = [64, 6, 128]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    a, (head, opt) = Trainer(sizes, True, 1), critic(1)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, a, trained, head, opt, 3)
    blob = torch.load(path, weights_only=False)
    entries = [t for entry in blob["parameters"].values() for t in entry.values()]
    assert len(entries) == 4 * len(sizes) and len({t.untyped_storage().data_ptr() for t in entries}) == 1
    assert entries[0].untyped_storage().nbytes() == sum(t.numel() for t in entries) == 7 * sum(sizes)
    blob["parameters"] = {name: {k: t.clone() for k, t in entry.items()} for name, entry in blob["parameters"].items()}
    torch.save(blob, path)  # the form an earlier version wrote
    b = Trainer(sizes, True, 2)
    assert checkpoint.load(path, b, trained, *critic(2))["iteration"] == 3
    assert all(torch.equal(a.values[i], b.values[i]) and all(torch.equal(a.states[i][k], b.states[i][k]) for k in a.states[i])
               for i in range(len(sizes)))


@pytest.mark.parametrize("master", [True, False])
def test_round_trip(tmp_path, master):
    sizes = [64, 6, 128]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    a, (head_a, opt_a) = Trainer(sizes, master, 1), critic(1)
    a.optimizer_steps = 48
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, a, trained, head_a, opt_a, 7, extra={"note": "x"})
    b, (head_b, opt_b) = Trainer(sizes, master, 2), critic(2)
    info = checkpoint.load(path, b, trained, head_b, opt_b)
    assert info == {"iteration": 7, "extra": {"note": "x"}} and b.optimizer_steps == 48
    for i in range(len(sizes)):
        assert torch.equal(a.values[i], b.values[i])
        assert a.states[i].keys() == b.states[i].keys() and all(torch.equal(a.states[i][k], b.states[i][k]) for k in a.states[i])
    assert all(torch.equal(x, y) for x, y in zip(head_a.state_dict().values(), head_b.state_dict().values()))
    assert opt_a.state_dict()["state"].keys() == opt_b.state_dict()["state"].keys()


def test_a_checkpoint_of_another_form_is_refused(tmp_path):
    sizes = [64, 6]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    a, (head, opt) = Trainer(sizes, True, 1), critic(1)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, a, trained, head, opt, 1)
    with pytest.raises(ValueError):  # another optimizer: no master copies to restore into
        checkpoint.load(path, Trainer(sizes, False, 2), trained, head, opt)
    with pytest.raises(ValueError):  # another set of trained parameters
        checkpoint.load(path, Trainer(sizes + [8], True, 2), trained + [Param(2, "extra.weight", 8)], head, opt)
    with pytest.raises(ValueError):  # another size
        checkpoint.load(path, Trainer([64, 8], True, 2), [Param(0, "layer0.weight", 64), Param(1, "layer1.weight", 8)], head, opt)


def test_a_sharded_rank_is_refused(tmp_path):
    sizes = [64, 6]
    trained = [Param(i, f"layer{i}.weight", n) for i, n in enumerate(sizes)]
    whole, (head, opt) = Trainer(sizes, True, 1), critic(1)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(path, whole, trained, head, opt, 1)
    slice_ = Trainer(sizes, True, 2)
    slice_.held = (0, 64)
    before = [v.clone() for v in slice_.values]
    with pytest.raises(ValueError):
        checkpoint.save(str(tmp_path / "slice.ckpt"), slice_, trained, head, opt, 1)
    with pytest.raises(ValueError):
        checkpoint.load(path, slice_, trained, head, opt)
    assert all(torch.equal(x, y) for x, y in zip(before, slice_.values))  # refused before anything was written
