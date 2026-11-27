"""Advantage-conditioned improvement: the labels and the supervised sample against their definitions (CPU)."""

import pytest
import numpy as np

from flashrt_train.rl import recap
from flashrt_train.rl.draws import Draws


def test_rewards_count_time_and_a_failed_end():
    r = recap.rewards([1, 1, 1, 1], True, max_steps=480, fail_cost=480)  # eq. 5, a step per decision
    assert r == pytest.approx([-1 / 960, -1 / 960, -1 / 960, 0.0])
    f = recap.rewards([1, 1, 1, 1], False, max_steps=480, fail_cost=480)
    assert f == pytest.approx([-1 / 960, -1 / 960, -1 / 960, -480 / 960])
    chunks = recap.rewards([10, 10, 7], True, max_steps=480, fail_cost=480)  # a chunk carries its steps' sum
    assert chunks == pytest.approx([-10 / 960, -10 / 960, -6 / 960])
    assert sum(chunks) == pytest.approx(sum(recap.rewards([1] * 27, True, max_steps=480, fail_cost=480)))
    assert recap.rewards([10, 10, 7], False, max_steps=480, fail_cost=480)[2] == pytest.approx(-(6 + 480) / 960)


def test_returns_lie_in_the_bins_range_and_end_on_the_last_reward():
    longest = recap.rewards([1] * 480, False, max_steps=480, fail_cost=480)  # the longest and worst episode
    assert -1.0 <= recap.returns_to_go(longest)[0] == pytest.approx(-959 / 960)
    r = recap.rewards([1] * 23, True, max_steps=480, fail_cost=480)
    g = recap.returns_to_go(r)
    assert g[0] == pytest.approx(-22 / 960) and g[-2] == pytest.approx(-1 / 960) and g[-1] == 0.0  # minus the steps left
    assert all(-1.0 <= x <= 0.0 for x in g)


def test_a_return_goes_to_its_nearest_bin_and_back():
    centers = recap.bin_centers()
    assert centers[0] == -1.0 and centers[-1] == 0.0 and len(centers) == recap.BINS
    assert (recap.bin_index(centers) == np.arange(recap.BINS)).all()
    returns = np.asarray([-1.0, -0.5024, -0.5026, -0.0001, 0.0, 0.3, -1.7], dtype=np.float32)
    assert recap.bin_index(returns).tolist() == [0, 100, 99, 200, 200, 200, 0]
    assert np.abs(centers[recap.bin_index(returns[:5])] - returns[:5]).max() <= 0.5 / (recap.BINS - 1) + 1e-7


def test_the_value_is_the_distributions_mean():
    logits = np.full((3, recap.BINS), -1e9, dtype=np.float32)
    logits[0, 0], logits[1, 200], logits[2, 50] = 0.0, 0.0, 0.0
    logits[2, 150] = 0.0  # two bins, half each
    assert recap.expected_value(logits).tolist() == pytest.approx([-1.0, 0.0, -0.5], abs=1e-6)


def test_the_loss_is_the_cross_entropy_of_the_returns_bin():
    g = np.random.default_rng(0)
    logits, returns = g.standard_normal((9, recap.BINS), dtype=np.float32), -g.random(9, dtype=np.float32)
    z = logits.astype(np.float64)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    want = [-float(logp[i, recap.bin_index(returns)[i]]) for i in range(9)]
    assert recap.distributional_loss(logits, returns).tolist() == pytest.approx(want, rel=1e-5)
    exact = np.full((1, recap.BINS), -1e9, dtype=np.float32)
    exact[0, recap.bin_index(returns[:1])[0]] = 0.0
    assert float(recap.distributional_loss(exact, returns[:1])[0]) == pytest.approx(0.0, abs=1e-6)


def test_the_hosts_form_of_the_value_function_is_the_same_definitions():
    """The value function trains in the host's framework: its bins, expectation and loss are this module's."""
    torch = pytest.importorskip("torch")
    from flashrt_train.hosts.openpi import value as host

    g = np.random.default_rng(5)
    logits, returns = g.standard_normal((16, recap.BINS), dtype=np.float32) * 3, -g.random(16, dtype=np.float32)
    returns[:3] = [-1.0, 0.0, -0.5]
    t_logits, t_returns = torch.from_numpy(logits), torch.from_numpy(returns)
    assert host.bin_index(t_returns).tolist() == recap.bin_index(returns).tolist()
    np.testing.assert_allclose(host.expected_value(t_logits).numpy(), recap.expected_value(logits), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(host.distributional_loss(t_logits, t_returns).numpy(), recap.distributional_loss(logits, returns), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(host.bin_centers().numpy(), recap.bin_centers(), rtol=1e-6, atol=1e-7)
    head = host.DistributionalValueHead(32, hidden=(16,), bins=11)
    assert head(torch.zeros(5, 32)).shape == (5, 11)


def test_n_steps_between_the_td_error_and_the_monte_carlo_advantage():
    g = np.random.default_rng(1)
    r, v = (-g.random(12)).tolist(), (-g.random(12)).tolist()
    returns = recap.returns_to_go(r)
    assert recap.n_step_advantages(r, v, 12) == pytest.approx([x - y for x, y in zip(returns, v)])
    assert recap.n_step_advantages(r, v, 100) == pytest.approx([x - y for x, y in zip(returns, v)])
    td = [r[i] + (v[i + 1] if i + 1 < 12 else 0.0) - v[i] for i in range(12)]
    assert recap.n_step_advantages(r, v, 1) == pytest.approx(td)
    five = recap.n_step_advantages(r, v, 5)
    assert five[2] == pytest.approx(sum(r[2:7]) + v[7] - v[2]) and five[9] == pytest.approx(sum(r[9:]) - v[9])


def test_a_value_that_is_the_return_has_no_advantage():
    r = recap.rewards([10, 10, 10, 4], True, max_steps=480, fail_cost=480)
    assert recap.n_step_advantages(r, recap.returns_to_go(r), 2) == pytest.approx([0.0] * 4, abs=1e-12)


@pytest.mark.parametrize("share", [0.1, 0.3, 0.4])
def test_the_threshold_marks_its_share_of_every_task(share):
    g = np.random.default_rng(2)
    advantages = np.concatenate([g.standard_normal(1000), 50.0 + 7.0 * g.standard_normal(500)]).tolist()
    tasks = [0] * 1000 + [7] * 500
    threshold = recap.thresholds(advantages, tasks, share)
    marks = recap.indicators(advantages, tasks, threshold)
    assert sum(marks[:1000]) == pytest.approx(1000 * share, abs=1) and sum(marks[1000:]) == pytest.approx(500 * share, abs=1)


def test_the_mark_follows_the_text():
    text = "put the bowl on the plate"
    assert recap.marked_prompt(text, None) == text
    assert recap.marked_prompt(text + " ", True) == text + ". Advantage: positive"
    assert recap.marked_prompt(text, False) == text + ". Advantage: negative"


def test_the_marks_dropout_and_the_flow_time_from_addressed_draws():
    draws = Draws(0)
    u = [draws.uniform(recap.DROP, (3, i), 0) for i in range(4000)]
    assert draws.uniform(recap.DROP, (3, 5), 0) == u[5] and draws.uniform(recap.DROP, (3, 5), 1) != u[5]
    assert sum(recap.keep_mark(x, 0.3) for x in u) / 4000 == pytest.approx(0.7, abs=0.03)
    times = [recap.flow_time(draws.uniform(recap.TIME, (3, i), 0)) for i in range(4000)]
    assert 0.001 <= min(times) and max(times) <= 1.0
    assert sum(times) / 4000 == pytest.approx(0.6 * 0.999 + 0.001, abs=0.02)  # the mean of Beta(1.5, 1) is 0.6
    assert recap.flow_time(0.0) == 0.001 and recap.flow_time(1.0) == pytest.approx(1.0)


def test_the_supervised_sample_is_on_the_path_between_the_action_and_the_noise():
    g = np.random.default_rng(3)
    a, eps = g.standard_normal((4, 10, 32), dtype=np.float32), g.standard_normal((4, 10, 32), dtype=np.float32)
    t = np.asarray([0.001, 0.25, 0.5, 1.0], dtype=np.float32)
    x, v = recap.flow_matching_point(a, eps, t)
    assert np.array_equal(v, eps - a) and np.allclose(x[3], eps[3]) and np.allclose(x[0], a[0], atol=1e-2)
    assert np.allclose(x - t.reshape(4, 1, 1) * v, a, atol=1e-6)  # x_0 = x - t v, the convention of `flow`
    assert recap.flow_matching_loss(v, v).tolist() == [0.0] * 4
    assert recap.flow_matching_loss(v + 2.0, v).tolist() == pytest.approx([4.0] * 4)


def test_guidance_between_the_unmarked_and_the_marked_velocity():
    g = np.random.default_rng(4)
    plain, marked = g.standard_normal((2, 10, 32), dtype=np.float32), g.standard_normal((2, 10, 32), dtype=np.float32)
    assert np.array_equal(recap.guided(plain, marked, 0.0), plain)
    assert np.allclose(recap.guided(plain, marked, 1.0), marked, atol=1e-6)
    assert np.allclose(recap.guided(plain, marked, 2.0) - marked, marked - plain, atol=1e-6)
