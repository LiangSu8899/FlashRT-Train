"""The sampler's schedule and the transition's log-probability, against their closed forms (CPU)."""

import math

import numpy as np
import pytest
import torch

from flashrt_train.rl.flow import excess_noise_variance, flow_schedule, joint_log_prob, log_prob_elements, one_stochastic_step, stochastic_steps


@pytest.mark.parametrize("steps", [1, 3, 5, 10])
def test_deterministic_schedule_is_the_euler_step(steps):
    s = flow_schedule(steps)
    assert s.sigma is None
    np.testing.assert_allclose(s.times, np.linspace(1.0, 1.0 / steps, steps), rtol=1e-6)
    np.testing.assert_array_equal(s.a, np.ones(steps, dtype=np.float32))
    np.testing.assert_allclose(s.b, -np.full(steps, 1.0 / steps), rtol=1e-6)


@pytest.mark.parametrize("steps,level", [(3, 0.5), (4, 0.5), (5, 0.3), (5, 0.5), (10, 0.8)])
def test_stochastic_step_is_the_euler_maruyama_step_of_the_flow_sde(steps, level):
    """mean = x - d v - sigma^2 d / (2 t) (x + (1 - t) v), std = sigma sqrt(d) (piRL eq. 9 in the checkpoint's time)."""
    s = flow_schedule(steps, level)
    t = np.linspace(1.0, 1.0 / steps, steps)
    d = 1.0 / steps
    den = np.where(t == 1.0, t[1], t)  # the first step's denominator at the second time
    sigma2 = level * level * t / (1.0 - den)
    np.testing.assert_allclose(s.a, 1.0 - sigma2 * d / (2.0 * t), rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(s.b, -d - (1.0 - t) * sigma2 * d / (2.0 * t), rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(s.sigma, np.sqrt(sigma2 * d), rtol=2e-6)


@pytest.mark.parametrize("steps,level", [(5, 0.5), (4, 0.5), (10, 0.3)])
def test_one_step_from_the_path_carries_the_documented_excess_noise(steps, level):
    """For a point-mass action m the model's velocity is exact, v = (x - m) / t, and the path's marginal at t is
    N((1 - t) m, t^2). One stochastic step from it must land on mean (1 - t') m with variance t'^2 plus the surplus
    `excess_noise_variance` states, computed here from the schedule's own coefficients."""
    s = flow_schedule(steps, level)
    excess = excess_noise_variance(steps, level)
    m = 0.7
    for k in range(steps):
        t, t_next = float(s.times[k]), float(s.times[k]) - 1.0 / steps
        a, b, sd = float(s.a[k]), float(s.b[k]), float(s.sigma[k])
        gain, offset = a + b / t, -b * m / t  # x' = gain x + offset + sd eps
        mean = gain * (1.0 - t) * m + offset
        var = gain * gain * t * t + sd * sd
        assert mean == pytest.approx((1.0 - t_next) * m, abs=2e-6)
        assert var - t_next * t_next == pytest.approx(excess[k], rel=1e-4, abs=1e-7)
    assert excess[-1] > 0.0  # the last step lands on the action itself, where the path has no noise left


@pytest.mark.parametrize("steps,level", [(5, 0.5), (5, 0.2), (4, 0.5), (10, 0.3)])
def test_the_marginal_step_lands_on_the_paths_marginal(steps, level):
    """The same point-mass action: one "marginal" step from N((1 - t) m, t^2) lands on N((1 - t') m, t'^2), with the
    Euler-Maruyama step's fresh noise on every step but the last, which has none."""
    s, em = flow_schedule(steps, level, "marginal"), flow_schedule(steps, level)
    m = 0.7
    for k in range(steps):
        t, t_next = float(s.times[k]), float(s.times[k]) - 1.0 / steps
        a, b, sd = float(s.a[k]), float(s.b[k]), float(s.sigma[k])
        gain, offset = a + b / t, -b * m / t
        assert gain * (1.0 - t) * m + offset == pytest.approx((1.0 - t_next) * m, abs=2e-6)
        assert gain * gain * t * t + sd * sd == pytest.approx(t_next * t_next, abs=2e-6)
    np.testing.assert_array_equal(s.sigma[:-1], em.sigma[:-1])
    assert s.sigma[-1] == 0.0 and s.a[-1] + s.b[-1] / float(s.times[-1]) == pytest.approx(0.0, abs=2e-6)  # lands on x_0
    assert stochastic_steps(s) == list(range(steps - 1)) and stochastic_steps(em) == list(range(steps))


def test_a_rollout_may_draw_its_step_among_some_of_the_noisy_ones():
    em, s = flow_schedule(5, 0.5), flow_schedule(5, 0.5, "marginal")
    assert stochastic_steps(em, [4]) == [4] and stochastic_steps(em, [3, 1, 3]) == [1, 3]
    for schedule, only in ((s, [4]), (em, [5]), (em, [])):  # a step without noise, a step that is not there, none
        with pytest.raises(ValueError):
            stochastic_steps(schedule, only)


@pytest.mark.parametrize("step", ["euler-maruyama", "marginal"])
def test_under_the_exact_velocity_of_one_action_only_the_last_steps_noise_reaches_it(step):
    """Where the data is one action m, the velocity is (x - m) / t and the last deterministic step lands on m from
    anywhere: noise a stochastic step put in before it is gone from what is executed. What a real policy keeps of it
    is what its velocity departs from that one, and is a matter of measurement."""
    steps, m = 5, 0.3
    ode, sde = flow_schedule(steps), flow_schedule(steps, 0.5, step)
    rng = np.random.default_rng(0)
    for k in stochastic_steps(sde):
        h = one_stochastic_step(ode, sde, k)
        x = rng.standard_normal(4096)
        for j, t in enumerate(h.times.astype(np.float64)):
            x = h.a[j] * x + h.b[j] * (x - m) / t + h.sigma[j] * rng.standard_normal(4096)
        if k < steps - 1:
            np.testing.assert_allclose(x, m, atol=1e-5)
        else:
            assert x.std() == pytest.approx(float(sde.sigma[k]), rel=0.1)


def test_the_marginal_step_refuses_noise_the_path_has_no_room_for():
    with pytest.raises(ValueError, match="exceeds"):
        flow_schedule(5, 1.5, "marginal")
    with pytest.raises(ValueError, match="one of"):
        flow_schedule(5, 0.5, "heun")


def test_one_stochastic_step_replaces_one_step_only():
    ode, sde = flow_schedule(5), flow_schedule(5, 0.5)
    for k in range(5):
        h = one_stochastic_step(ode, sde, k)
        others = [j for j in range(5) if j != k]
        np.testing.assert_array_equal(h.times, ode.times)
        assert h.a[k] == sde.a[k] and h.b[k] == sde.b[k] and h.sigma[k] == sde.sigma[k]
        np.testing.assert_array_equal(h.a[others], ode.a[others])
        np.testing.assert_array_equal(h.b[others], ode.b[others])
        assert not h.sigma[others].any()
    np.testing.assert_array_equal(ode.a, np.ones(5, dtype=np.float32))  # the inputs are not written to


def test_log_probability_is_the_gaussian_density_of_the_transition():
    g = torch.Generator().manual_seed(0)
    n, horizon, dim = 6, 10, 32
    x, v, eps = (torch.randn(n, horizon, dim, generator=g) for _ in range(3))
    sde = flow_schedule(5, 0.5)
    k = torch.tensor([0, 1, 2, 3, 4, 2])
    a, b, s = (torch.from_numpy(c)[k] for c in (sde.a, sde.b, sde.sigma))
    mean = a[:, None, None] * x + b[:, None, None] * v
    x_next = mean + s[:, None, None] * eps
    got = log_prob_elements(v, x, x_next, a, b, s, 10, 7)
    assert got.shape == (n, 10, 7)
    want = torch.distributions.Normal(mean, s[:, None, None].expand_as(mean)).log_prob(x_next)[:, :10, :7]
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert joint_log_prob(got).shape == (n,)
    torch.testing.assert_close(joint_log_prob(got), want.reshape(n, -1).double().sum(1).float(), rtol=1e-5, atol=1e-4)


def test_log_probability_gradient_is_the_score_of_the_velocity():
    """d log p / d v = b (x_next - mean) / s^2 on the scored elements and zero elsewhere."""
    g = torch.Generator().manual_seed(1)
    x, eps = torch.randn(3, 10, 32, generator=g), torch.randn(3, 10, 32, generator=g)
    v = torch.randn(3, 10, 32, generator=g, dtype=torch.float64).requires_grad_(True)
    a, b, s = torch.tensor([0.9, 0.8, 0.95]).double(), torch.tensor([-0.3, -0.25, -0.2]).double(), torch.tensor([0.2, 0.3, 0.1]).double()
    x, eps = x.double(), eps.double()
    x_next = (a[:, None, None] * x + b[:, None, None] * v + s[:, None, None] * eps).detach()
    joint_log_prob(log_prob_elements(v, x, x_next, a, b, s, 10, 7)).sum().backward()
    want = torch.zeros_like(v)
    want[:, :10, :7] = (b[:, None, None] * eps / s[:, None, None])[:, :10, :7]
    torch.testing.assert_close(v.grad, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_joint_log_probability_of_a_row_does_not_depend_on_the_batch(device):
    g = torch.Generator().manual_seed(2)
    x = (torch.randn(513, 10, 7, generator=g) * 3 + 2).to(device)
    whole = joint_log_prob(x)
    for width in [1, 2, 3, 7, 9, 11, 15, 16, 64]:
        idx = torch.randperm(513, generator=g)[:width].to(device)
        assert torch.equal(joint_log_prob(x[idx]), whole[idx])
    row = [np.float32(v) for v in x.reshape(513, -1)[0].tolist()]  # the definition, one row in float32 by hand
    while len(row) > 1:
        carry = [row[-1]] if len(row) % 2 else []
        row = [np.float32(row[i] + row[i + 1]) for i in range(0, len(row) - len(carry), 2)] + carry
    assert float(whole[0]) == float(row[0]) and math.isfinite(float(row[0]))


def test_joint_log_probability_is_the_sum():
    g = torch.Generator().manual_seed(3)
    for width in (1, 2, 3, 7, 64, 69, 70, 71):
        x = torch.randn(5, width, generator=g, dtype=torch.float64)
        torch.testing.assert_close(joint_log_prob(x), x.sum(1), rtol=1e-13, atol=1e-13)
    y = torch.randn(4, 10, 7, generator=g, dtype=torch.float64, requires_grad=True)
    joint_log_prob(y).sum().backward()
    assert torch.equal(y.grad, torch.ones_like(y))
