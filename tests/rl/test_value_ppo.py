"""The value loss, the critic's start and the clipped surrogate against their definitions (CPU)."""

import numpy as np
import pytest

from flashrt_train.rl.ppo import cosine_scale, loss_scale, surrogate, surrogate_gradient
from flashrt_train.rl.value import clipped_value_loss, huber, initial_values


def test_huber():
    e = np.asarray([-25.0, -10.0, -1.0, 0.0, 0.5, 10.0, 30.0], dtype=np.float32)
    want = [10 * (25 - 5.0), 10 * (10 - 5.0), 0.5, 0.0, 0.125, 10 * (10 - 5.0), 10 * (30 - 5.0)]
    np.testing.assert_allclose(huber(e, 10.0), want, rtol=1e-6)


def test_clipped_value_loss_takes_the_larger_of_the_two():
    old, ret = np.asarray([1.0, 1.0, 1.0], dtype=np.float32), np.asarray([2.0, 2.0, 0.0], dtype=np.float32)
    new = np.asarray([1.1, 1.9, 1.9], dtype=np.float32)  # within the clip; beyond it towards the return; beyond it away from the return
    loss = clipped_value_loss(new, old, ret, 0.2, 10.0)
    held = old + np.clip(new - old, -0.2, 0.2)
    np.testing.assert_allclose(loss, np.maximum(0.5 * (ret - new) ** 2, 0.5 * (ret - held) ** 2), rtol=1e-6)
    assert loss[0] == pytest.approx(0.5 * 0.9**2, rel=1e-5)  # inside the clip the two agree
    assert loss[1] == pytest.approx(0.5 * 0.8**2, rel=1e-5)  # a move towards the return is credited only up to the clip


def test_the_critic_starts_from_addressed_draws_in_a_linear_layers_usual_range():
    init = initial_values(2048)
    assert [a.shape for a in init] == [(1024, 2048), (1024,), (512, 1024), (512,), (256, 512), (256,), (1, 256), (1,)]
    assert all(a.dtype == np.float32 for a in init)
    for layer, fan_in in enumerate((2048, 1024, 512, 256)):
        bound = 1.0 / np.sqrt(fan_in)
        for a in init[2 * layer: 2 * layer + 2]:
            assert float(np.abs(a).max()) <= bound
        w = init[2 * layer]
        assert abs(float(w.mean())) < 4 * bound / np.sqrt(3 * w.size) and float(w.std()) == pytest.approx(bound / np.sqrt(3), rel=0.05)
    again, other = initial_values(2048), initial_values(2048, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(init, again)) and not np.array_equal(init[0], other[0])
    # a layer's start does not depend on the layers around it
    assert np.array_equal(initial_values(2048, hidden=(1024,))[0], init[0])


def test_surrogate_at_ratio_one_is_the_policy_gradient():
    logp = np.asarray([-3.0, 2.0, 0.5], dtype=np.float32)
    adv = np.asarray([1.5, -0.7, 0.0], dtype=np.float32)
    loss, unclipped, clipped = surrogate(logp, logp.copy(), adv, 0.2)
    np.testing.assert_array_equal(loss, -adv)
    assert np.array_equal(unclipped, clipped)
    # the clip is not active at ratio 1, on either sign of the advantage: the two halves add up to the whole
    np.testing.assert_array_equal(surrogate_gradient(logp, logp.copy(), adv, np.ones(3, dtype=np.float32), 0.2, 1.0), -adv)


def test_surrogate_clips_only_the_optimistic_side():
    old = np.zeros(4, dtype=np.float32)
    logp = np.log(np.asarray([1.5, 1.5, 0.5, 0.5], dtype=np.float32))
    adv = np.asarray([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    loss, _, _ = surrogate(logp, old, adv, 0.2)
    np.testing.assert_allclose(loss, [-1.2, 1.5, -0.5, 0.8], rtol=1e-6)
    np.testing.assert_allclose(surrogate_gradient(logp, old, adv, np.ones(4, dtype=np.float32), 0.2, 1.0), [0.0, 1.5, -0.5, 0.0], rtol=1e-6)


def test_surrogate_gradient_carries_the_weight_and_the_scale():
    logp, old = np.asarray([0.1, -0.2], dtype=np.float32), np.asarray([0.0, 0.0], dtype=np.float32)
    adv, weight = np.asarray([-2.0, -1.0], dtype=np.float32), np.asarray([3.0, 0.5], dtype=np.float32)
    one = surrogate_gradient(logp, old, adv, np.ones(2, dtype=np.float32), 0.5, 1.0)
    np.testing.assert_allclose(surrogate_gradient(logp, old, adv, weight, 0.5, 0.25), one * weight * 0.25, rtol=1e-6)


def test_loss_scale_is_the_reciprocal_of_the_batch_times_the_world():
    assert loss_scale(256) == 1.0 / 256 and loss_scale(256, 2) == 2.0 / 256
    assert loss_scale(96) == float(np.float32(1.0) / np.float32(96))


def test_cosine_scale():
    assert cosine_scale(0, 1000, 0.1) == 1.0
    assert cosine_scale(500, 1000, 0.1) == pytest.approx(0.55)
    assert cosine_scale(1000, 1000, 0.1) == pytest.approx(0.1)
    assert cosine_scale(5000, 1000, 0.1) == pytest.approx(0.1)
