"""Experience sets on disk and a policy's parameters through a file (CPU)."""

import json
import os

import numpy as np
import pytest

from flashrt_train.rl import weights
from flashrt_train.rl.experience import Experience, Writer


def episode(g, length, shape=(6, 5, 3), action_dim=7):
    frames = {name: g.integers(0, 256, (length, *shape), dtype=np.uint8) for name in ("image", "wrist_image")}
    return frames, g.standard_normal((length, action_dim)).astype(np.float32)


def write(directory, g, lengths, task=0, source="demo"):
    w, kept = Writer(str(directory)), []
    for i, length in enumerate(lengths):
        frames, actions = episode(g, length)
        w.add(frames, actions, task=task + i % 2, success=i % 3 != 0, source=source)
        kept.append((frames, actions))
    w.close()
    return kept


def test_sets_join_in_order_and_a_frame_is_found_by_its_place(tmp_path):
    g = np.random.default_rng(0)
    a, b = write(tmp_path / "a", g, [4, 7, 3]), write(tmp_path / "b", g, [5, 2], task=5, source="rollout")
    data = Experience([str(tmp_path / "a"), str(tmp_path / "b")])
    assert data.n == 21 and [e["first"] for e in data.episodes] == [0, 4, 11, 14, 19]
    assert [e["source"] for e in data.episodes] == ["demo"] * 3 + ["rollout"] * 2
    every = np.concatenate([f["image"] for f, _ in a + b])
    actions = np.concatenate([x for _, x in a + b])
    rows = [20, 0, 13, 14, 5, 5, 19]
    got = data.frames(rows)
    assert (got["image"] == every[rows]).all() and got["wrist_image"].shape == (7, 6, 5, 3)
    assert (data.actions(rows) == actions[rows]).all()
    assert data.task[:11].tolist() == [0] * 4 + [1] * 7 and data.task[14:].tolist() == [5] * 5 + [6] * 2
    assert data.step[4:11].tolist() == list(range(7)) and data.episode[13] == 2 and data.last[4] == 10 and data.last[20] == 20


def test_a_chunk_repeats_the_last_action_past_its_episodes_end(tmp_path):
    g = np.random.default_rng(1)
    kept = write(tmp_path / "a", g, [4, 6])
    data = Experience([str(tmp_path / "a")])
    chunks = data.action_chunks([0, 2, 3, 4, 8], 3)
    first, second = kept[0][1], kept[1][1]
    assert (chunks[0] == first[0:3]).all() and (chunks[1] == np.stack([first[2], first[3], first[3]])).all()
    assert (chunks[2] == np.stack([first[3]] * 3)).all()  # never the next episode's
    assert (chunks[3] == second[0:3]).all() and (chunks[4] == np.stack([second[4], second[5], second[5]])).all()


def test_an_episode_of_another_shape_is_refused_and_an_open_set_is_not_a_set(tmp_path):
    g = np.random.default_rng(2)
    w = Writer(str(tmp_path / "a"))
    w.add(*episode(g, 3), task=0, success=True, source="demo")
    frames, actions = episode(g, 3)
    with pytest.raises(ValueError, match="frames of shape"):
        w.add({k: v[:2] for k, v in frames.items()}, actions, task=0, success=True, source="demo")
    with pytest.raises(ValueError, match="other cameras"):
        w.add({"image": frames["image"]}, actions, task=0, success=True, source="demo")
    assert not os.path.exists(tmp_path / "a" / "episodes.json")  # written by close


class Param:
    def __init__(self, index, name, nbytes):
        self.index, self.name, self.nbytes = index, name, nbytes


class Trainer:
    def __init__(self, seed, sizes=(64, 6, 130), has_optimizer=False):
        g = np.random.default_rng(seed)
        self.values = [g.integers(0, 256, n, dtype=np.uint8) for n in sizes]
        self.has_optimizer, self.reset, self.writes = has_optimizer, False, 0

    def params(self): return [Param(i, f"layer{i}.weight", v.size) for i, v in enumerate(self.values)]
    def read_param_bytes(self, i, dst, offset=0): dst[:] = self.values[i][offset:offset + dst.size]

    def write_param_bytes(self, i, src, offset=0):
        self.writes += 1
        self.values[i][offset:offset + src.size] = src

    def reset_optimizer_state(self): self.reset = True


def test_parameters_go_through_a_file_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "CHUNK_BYTES", 48)
    a, b, c = Trainer(1), Trainer(2), Trainer(3, has_optimizer=True)
    path = str(tmp_path / "policy.bin")
    weights.save(a, path, extra={"stage": "pre"})
    assert weights.load(b, path) == {"stage": "pre"} and not b.reset
    assert all((x == y).all() for x, y in zip(a.values, b.values))
    weights.load(c, path)
    assert c.reset and all((x == y).all() for x, y in zip(a.values, c.values))


def test_a_file_that_does_not_fit_or_was_changed_is_refused(tmp_path):
    a = Trainer(1)
    path = str(tmp_path / "policy.bin")
    weights.save(a, path)
    other = Trainer(2, sizes=(64, 6))
    with pytest.raises(ValueError, match="not the trainer's"):
        weights.load(other, path)
    assert not other.writes
    wrong = Trainer(2, sizes=(64, 6, 128))
    with pytest.raises(ValueError, match="bytes in"):
        weights.load(wrong, path)
    assert not wrong.writes
    with open(path, "r+b") as f:
        f.seek(70)
        byte = f.read(1)
        f.seek(70)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="fails its CRC"):
        weights.load(Trainer(2), path)
    meta = json.loads(open(path + ".json").read())
    open(path + ".json", "w").write(json.dumps({**meta, "format": "other/0"}))
    with pytest.raises(ValueError, match="format"):
        weights.load(Trainer(2), path)


def test_model_actions_are_what_the_policy_unnormalizes():
    from flashrt_train.rl.envs.libero.demos import model_actions

    g = np.random.default_rng(5)
    q01, q99 = -np.abs(g.standard_normal(7)).astype(np.float32), np.abs(g.standard_normal(7)).astype(np.float32)
    env = g.standard_normal((4, 10, 7)).astype(np.float32)
    model = model_actions(env, q01, q99, 32)
    assert model.shape == (4, 10, 32) and (model[..., 7:] == 0).all()
    back = (model[..., :7] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01  # Policy.env_actions
    assert np.allclose(back, env, atol=1e-5)
