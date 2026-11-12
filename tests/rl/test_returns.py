"""GAE and advantage normalization against their definitions (CPU)."""

import pytest
import torch

from flashrt_train.rl.returns import gae, normalize


def brute(rewards, values, gamma, lam, bootstrap):
    n = len(rewards)
    v = list(values) + [bootstrap]
    delta = [rewards[i] + gamma * v[i + 1] - v[i] for i in range(n)]
    return [sum((gamma * lam) ** k * delta[i + k] for k in range(n - i)) for i in range(n)]


@pytest.mark.parametrize("bootstrap", [0.0, 0.37])
def test_gae_is_the_discounted_sum_of_td_errors(bootstrap):
    g = torch.Generator().manual_seed(0)
    rewards, values = torch.rand(17, generator=g).tolist(), torch.randn(17, generator=g).tolist()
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


def test_normalize():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(1000, generator=g) * 7 + 3
    n = normalize(a)
    assert abs(float(n.mean())) < 1e-5 and float(n.std()) == pytest.approx(1.0, abs=1e-4)
    assert torch.equal(n, (a - a.mean()) / (a.std() + 1e-5))
