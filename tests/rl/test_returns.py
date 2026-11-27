"""GAE and advantage normalization against their definitions (CPU)."""

import numpy as np
import pytest

from flashrt_train import device
from flashrt_train.rl.buffer import RolloutBuffer
from flashrt_train.rl.returns import gae, normalize


def brute(rewards, values, gamma, lam, bootstrap):
    n = len(rewards)
    v = list(values) + [bootstrap]
    delta = [rewards[i] + gamma * v[i + 1] - v[i] for i in range(n)]
    return [sum((gamma * lam) ** k * delta[i + k] for k in range(n - i)) for i in range(n)]


@pytest.mark.parametrize("bootstrap", [0.0, 0.37])
def test_gae_is_the_discounted_sum_of_td_errors(bootstrap):
    g = np.random.default_rng(0)
    rewards, values = g.random(17).tolist(), g.standard_normal(17).tolist()
    adv, ret = gae(rewards, values, 0.99, 0.95, bootstrap)
    assert adv == pytest.approx(brute(rewards, values, 0.99, 0.95, bootstrap), rel=1e-12, abs=1e-12)
    assert ret == pytest.approx([a + v for a, v in zip(adv, values)], rel=1e-12)


def test_lambda_one_gives_the_monte_carlo_return():
    rewards, values, gamma = [0.0, 0.0, 0.0, 5.0], [0.3, -0.2, 0.9, 0.1], 0.99
    _, ret = gae(rewards, values, gamma, 1.0)
    assert ret == pytest.approx([5.0 * gamma**3, 5.0 * gamma**2, 5.0 * gamma, 5.0], rel=1e-12)


def test_an_episode_that_ends_is_not_bootstrapped():
    adv, ret = gae([0.0], [0.4], 0.99, 0.95)
    assert adv == [-0.4] and ret == [0.0]


def test_only_an_episode_the_step_limit_cut_is_bootstrapped():
    """Two episodes of three decisions: the first ends, the second left the feature past the step limit under its
    last row. Their returns are GAE with 0 and with the critic's value of that feature after the last decision."""
    g = np.random.default_rng(2)
    w, b = g.standard_normal(4).astype(np.float32), np.float32(0.3)
    value = lambda feat: feat.numpy() @ w + b  # noqa: E731
    buf = RolloutBuffer(6, 2, 3, 4, None)
    for _ in range(3):
        buf.append(*(device.from_numpy(None, g.standard_normal((2, 2, 3), dtype=np.float32)) for _ in range(3)), 1,
                   device.from_numpy(None, g.standard_normal((2, 4), dtype=np.float32)))
    rows_of, past = {0: [0, 2, 4], 1: [1, 3, 5]}, g.standard_normal(4).astype(np.float32)
    buf.reward[4] = 5.0
    buf.after[5] = past
    buf.set_values(value)
    buf.close_episodes(rows_of, {0: 30, 1: 30}, gamma=0.99, lam=0.95, max_steps=30)
    beyond = float(past @ w + b)
    assert buf.after_value == {5: pytest.approx(beyond)} and beyond != 0.0
    for rows, bootstrap in ((rows_of[0], 0.0), (rows_of[1], buf.after_value[5])):
        adv, ret = gae([float(buf.reward[r]) for r in rows], [float(buf.value[r]) for r in rows], 0.99, 0.95, bootstrap)
        assert [float(buf.advantage[r]) for r in rows] == pytest.approx(adv, rel=1e-6)
        assert [float(buf.returns[r]) for r in rows] == pytest.approx(ret, rel=1e-6)


def test_features_written_in_place_are_the_rows_the_next_append_fills():
    g = np.random.default_rng(4)
    buf = RolloutBuffer(5, 2, 3, 4, None)
    chunk = lambda n: device.from_numpy(None, g.standard_normal((n, 2, 3), dtype=np.float32))  # noqa: E731
    buf.append(chunk(2), chunk(2), chunk(2), 0, device.from_numpy(None, np.zeros((2, 4), dtype=np.float32)))
    feat = g.standard_normal((3, 4), dtype=np.float32)
    buf.feat[buf.next_rows(3)].set(feat)
    assert buf.append(chunk(3), chunk(3), chunk(3), 2) == 2 and buf.n == 5
    assert np.array_equal(buf.feat.numpy()[2:5], feat) and buf.k.tolist() == [0, 0, 2, 2, 2]


def test_normalize():
    g = np.random.default_rng(1)
    a = (g.standard_normal(1000) * 7 + 3).astype(np.float32)
    n = normalize(a)
    assert n.dtype == np.float32 and abs(float(n.mean())) < 1e-5 and float(n.std(ddof=1)) == pytest.approx(1.0, abs=1e-4)
    d = a.astype(np.float64)
    assert np.array_equal(n, ((d - d.mean()) / (d.std(ddof=1) + 1e-5)).astype(np.float32))
