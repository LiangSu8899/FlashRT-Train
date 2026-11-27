"""Advantage-conditioned improvement from collected experience (after RECAP, pi*0.6, arXiv 2511.14759).

The other family of improvement next to the likelihood-ratio update (`ppo`): no log-probability of what the rollout
did, no importance weight, no trust region. Experience is labeled and the policy is trained on it by supervision:

  * a value function is fitted to the Monte-Carlo return of the experience (eq. 1): distributional, a cross-entropy
    over the return's bin;
  * the reward counts time (eq. 5): -1 per environment step, 0 at a successful end, -`fail_cost` at a failed one, so a
    state's value is minus the time left to success; returns are scaled into [-1, 0] by the longest and worst episode;
  * a decision's advantage is the n-step one (app. of the paper): the rewards of its next n decisions, plus the value
    there, minus the value here;
  * a decision is marked improved where its advantage is above a per-task threshold set by the share of decisions to
    mark (the paper marks about 30 to 40 %);
  * the policy is trained by its own supervised objective (flow matching on the executed action) with the mark written
    into the prompt, and with the mark left out of a share of the samples (30 % in the paper) so that the policy keeps
    its unmarked form too (eq. 3);
  * the improved policy is the one prompted with the positive mark, optionally sharpened by guidance between the
    marked and the unmarked velocity (eq. 12-13; beta = 1 is the marked policy itself).

What this module holds is the arithmetic, checked on a CPU (`tests/rl/test_recap.py`). The stages of the paper's
algorithm 1 that use it are programs of their own (`examples/recap_value.py`, `recap_policy.py`, `recap_collect.py`;
docs/RL.md, "Advantage-conditioned improvement"): the value function there is the policy's own vision-language
backbone trained whole, and the policy is trained whole by the engine's supervised step. The value function trains in
the host's framework (`flashrt_train.hosts.openpi.value`: the distributional loss under autograd and a head on
features); this module imports none. The paper's pi0.6 has no public weights and also trains discrete actions; on
pi0.5 the algorithm is reproduced, its numbers are not.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BINS = 201
POSITIVE, NEGATIVE = "Advantage: positive", "Advantage: negative"
TIME, DROP, TARGET_NOISE = 3, 4, 5  # `draws` streams of the supervised update: the flow time, the mark's dropout, the noise


def rewards(steps: Sequence[int], success: bool, *, max_steps: int, fail_cost: float) -> list[float]:
    """One episode's reward per decision (eq. 5), scaled. A step costs 1, except the episode's last: 0 where the
    episode succeeded, `fail_cost` where it did not. A decision that took several environment steps (an action chunk)
    carries their sum; with one step per decision this is the paper's reward itself. Divided by `max_steps + fail_cost`,
    so that a return lies in [-1, 0]."""
    scale = float(max_steps + fail_cost)
    out = [-float(n) for n in steps]
    if out:
        out[-1] += 1.0 - (0.0 if success else float(fail_cost))
    return [r / scale for r in out]


def returns_to_go(episode_rewards: Sequence[float]) -> list[float]:
    """The undiscounted return from each decision on, itself included: the value function's target."""
    out, running = [0.0] * len(episode_rewards), 0.0
    for i in reversed(range(len(episode_rewards))):
        running += float(episode_rewards[i])
        out[i] = running
    return out


def bin_centers(bins: int = BINS) -> np.ndarray:
    return np.linspace(-1.0, 0.0, bins, dtype=np.float32)


def bin_index(returns, bins: int = BINS) -> np.ndarray:
    """The bin of a return in [-1, 0]: the nearest center (a tie to the even one)."""
    return np.clip(np.rint((np.asarray(returns, dtype=np.float32) + np.float32(1.0)) * np.float32(bins - 1)), 0, bins - 1).astype(np.int64)


def _log_softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def expected_value(logits) -> np.ndarray:
    """The mean of the predicted distribution over the bins' centers."""
    logits = np.asarray(logits)
    return (np.exp(_log_softmax(logits)) @ bin_centers(logits.shape[-1]).astype(np.float64)).astype(np.float32)


def distributional_loss(logits, returns) -> np.ndarray:
    """Per sample: the cross-entropy between the predicted distribution and the return's bin (eq. 1).

    These four are the definitions on the host, for the labels and the tests. The value function itself trains on
    the host's model in the host's framework; its head and the same loss under autograd are
    `flashrt_train.hosts.openpi.value`."""
    logits = np.asarray(logits)
    index = bin_index(returns, logits.shape[-1])
    return (-np.take_along_axis(_log_softmax(logits), index[:, None], axis=-1)[:, 0]).astype(np.float32)


def n_step_advantages(episode_rewards: Sequence[float], values: Sequence[float], n: int) -> list[float]:
    """Per decision of one episode: the rewards of the next `n` decisions (this one included), plus the value `n`
    decisions on, minus the value here. Past the episode's end the value is 0: the rewards already say how it ended.
    With n at least the episode's length this is the Monte-Carlo return minus the value; with n = 1, the TD error."""
    length, out = len(episode_rewards), []
    for i in range(length):
        end = min(i + n, length)
        ahead = float(values[end]) if end < length else 0.0
        out.append(sum(float(r) for r in episode_rewards[i:end]) + ahead - float(values[i]))
    return out


def thresholds(advantages: Sequence[float], tasks: Sequence, positive_share: float) -> dict:
    """Per task, the advantage above which a decision is marked improved: the (1 - positive_share) quantile of the
    task's own advantages, so that about that share of every task's decisions is marked whatever the task's scale."""
    by_task: dict = {}
    for a, task in zip(advantages, tasks):
        by_task.setdefault(task, []).append(float(a))
    return {task: float(np.quantile(np.asarray(v, dtype=np.float64), 1.0 - positive_share)) for task, v in by_task.items()}


def indicators(advantages: Sequence[float], tasks: Sequence, threshold: dict) -> list[bool]:
    """The improvement mark of every decision: its advantage above its task's threshold."""
    return [float(a) > threshold[task] for a, task in zip(advantages, tasks)]


def marked_prompt(text: str, indicator: bool | None) -> str:
    """The task's text with the mark after it (the paper puts it after the text, before the actions); None leaves the
    text as it is: the unmarked policy."""
    if indicator is None:
        return text
    return f"{text.strip()}. {POSITIVE if indicator else NEGATIVE}"


def keep_mark(uniform: float, drop_share: float) -> bool:
    """Whether a training sample keeps its mark, from a uniform draw in [0, 1)."""
    return uniform >= drop_share


def flow_time(uniform: float) -> float:
    """The flow time of a supervised sample from a uniform draw: Beta(1.5, 1) scaled into (0.001, 1], as the
    checkpoints were trained (pi0, app. B; time 1 is noise, so the noisy end is sampled more)."""
    return float(uniform) ** (2.0 / 3.0) * 0.999 + 0.001


def flow_matching_point(action, noise, time):
    """The supervised sample of an action at a time (per sample): the point `(1 - t) a + t eps` and the velocity the
    policy should return there, `eps - a` (the conventions of `flow`). Host arrays."""
    action, noise = np.asarray(action), np.asarray(noise)
    t = np.asarray(time, dtype=action.dtype).reshape(-1, *([1] * (action.ndim - 1)))
    return (1.0 - t) * action + t * noise, noise - action


def flow_matching_loss(velocity, target) -> np.ndarray:
    """Per sample: the mean squared error over the chunk's elements."""
    d = np.asarray(velocity, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    return (d * d).reshape(len(d), -1).mean(axis=1)


def guided(v_plain, v_marked, beta: float):
    """The velocity of the policy sharpened towards the mark (eq. 12-13): the density `p(a|o) (p(a|I,o) / p(a|o))^beta`
    has the score, and so the velocity, `v + beta (v_I - v)`. beta = 1 is the marked policy, 0 the unmarked one."""
    return v_plain + beta * (v_marked - v_plain)
