"""The value loss and the clipped surrogate against their definitions (CPU)."""

import pytest
import torch

from flashrt_train.rl.ppo import cosine_scale, surrogate
from flashrt_train.rl.value import ValueHead, clipped_value_loss, huber


def test_huber():
    e = torch.tensor([-25.0, -10.0, -1.0, 0.0, 0.5, 10.0, 30.0])
    want = torch.tensor([10 * (25 - 5.0), 10 * (10 - 5.0), 0.5, 0.0, 0.125, 10 * (10 - 5.0), 10 * (30 - 5.0)])
    torch.testing.assert_close(huber(e, 10.0), want)


def test_clipped_value_loss_takes_the_larger_of_the_two():
    old, ret = torch.tensor([1.0, 1.0, 1.0]), torch.tensor([2.0, 2.0, 0.0])
    new = torch.tensor([1.1, 1.9, 1.9])  # within the clip; beyond it towards the return; beyond it away from the return
    loss = clipped_value_loss(new, old, ret, 0.2, 10.0)
    held = old + (new - old).clamp(-0.2, 0.2)
    torch.testing.assert_close(loss, torch.max(0.5 * (ret - new) ** 2, 0.5 * (ret - held) ** 2))
    assert loss[0] == pytest.approx(0.5 * 0.9**2)  # inside the clip the two agree
    assert loss[1] == pytest.approx(0.5 * 0.8**2)  # a move towards the return is credited only up to the clip


def test_value_head_shape_and_parameter_order():
    head = ValueHead(2048)
    assert [tuple(p.shape) for p in head.parameters()] == [(1024, 2048), (1024,), (512, 1024), (512,), (256, 512), (256,), (1, 256), (1,)]
    assert head(torch.zeros(5, 2048)).shape == (5,)


def test_surrogate_at_ratio_one_is_the_policy_gradient():
    logp = torch.tensor([-3.0, 2.0, 0.5], requires_grad=True)
    adv = torch.tensor([1.5, -0.7, 0.0])
    loss, unclipped, clipped = surrogate(logp, logp.detach().clone(), adv, 0.2)
    torch.testing.assert_close(loss, -adv)
    loss.sum().backward()
    torch.testing.assert_close(logp.grad, -adv)  # the clip is not active at ratio 1, on either sign of the advantage
    assert torch.equal(unclipped, clipped)


def test_surrogate_clips_only_the_optimistic_side():
    old = torch.zeros(4)
    logp = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5])).requires_grad_(True)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss, _, _ = surrogate(logp, old, adv, 0.2)
    torch.testing.assert_close(loss, torch.tensor([-1.2, 1.5, -0.5, 0.8]))
    loss.sum().backward()
    torch.testing.assert_close(logp.grad, torch.tensor([0.0, 1.5, -0.5, 0.0]))


def test_cosine_scale():
    assert cosine_scale(0, 1000, 0.1) == 1.0
    assert cosine_scale(500, 1000, 0.1) == pytest.approx(0.55)
    assert cosine_scale(1000, 1000, 0.1) == pytest.approx(0.1)
    assert cosine_scale(5000, 1000, 0.1) == pytest.approx(0.1)
