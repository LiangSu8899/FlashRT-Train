"""The update's loss, on the host in numpy: what the loop computes between a trajectory's scored forward and the
decoder's backward.

The recipe is PEAR's (its configs/training.yaml over verl's core_algos / score_centering, credited there): GRPO
advantages within a group of trajectories of one episode, DAPO's filter of the groups whose rewards have no
variance, REINFORCE on the tokens the sampler drew with score centering over the sampler's top-k head, every
generated token of the batch the same weight. No importance weights, no rejection.

Per generated token, with p the scored (the update's forward) and q the sampler's recorded probabilities at the
head's tokens:
    rho      = max(1 - sum q, eps) / max(1 - sum p, eps)          the tails' ratio
    residual = q - rho p                                           no gradient through it
    loss     = A (-log p(token) + sum_h residual_h log p_h) / N    N: the batch's generated tokens
and its gradient at the token's logits is  A / N ((1 - sum residual) p - onehot(token) + sum_h residual_h onehot(h)):
a multiple of the distribution plus 1 + k places, the form the decoder's head takes (Update::head).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-6


def advantages(rewards: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """A trajectory's advantage within its group: (r - mean) / (std + 1e-6), std with n - 1 below; a group of one: r."""
    rewards = np.asarray(rewards, dtype=np.float64)
    out = np.empty_like(rewards)
    for g in np.unique(groups):
        at = np.flatnonzero(groups == g)
        r = rewards[at]
        out[at] = r if at.size == 1 else (r - r.mean()) / (r.std(ddof=1) + EPS)
    return out


def groups_with_variance(rewards: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The groups an update keeps: those whose rewards are not all the same."""
    rewards = np.asarray(rewards, dtype=np.float64)
    return np.asarray([g for g in np.unique(groups) if np.ptp(rewards[groups == g]) > 0], dtype=np.asarray(groups).dtype)


@dataclass
class HeadTerms:
    loss: float               # the rows' part of the batch's loss (already over N)
    dense: np.ndarray         # [rows] fp32: the multiple of a row's distribution in the gradient at its logits
    rows: np.ndarray          # the places whose gradient is not the dense value alone ...
    tokens: np.ndarray
    values: np.ndarray        # ... and the gradient there, fp32
    centering: np.ndarray     # [rows] the centering term sum_h residual_h log p_h
    sampler_mass: np.ndarray  # [rows] sum q
    scored_mass: np.ndarray   # [rows] sum p
    kl: float                 # mean of (sampler's - scored) log-probability of the drawn tokens
    scale: np.ndarray         # [rows] A / N
    residual: np.ndarray      # [rows, k] q - rho p, the gradient's constant


def head_terms(log_probs: np.ndarray, head_log_probs: np.ndarray, sampler_log_probs: np.ndarray, sampler_head_log_probs: np.ndarray, tokens: np.ndarray,
               head_ids: np.ndarray, advantage: np.ndarray, batch_tokens: int) -> HeadTerms:
    """The generated rows of a call. log_probs [rows] and head_log_probs [rows, k]: the scored forward's at the drawn
    tokens and at the head's tokens; sampler_*: what the rollout recorded; advantage [rows] (a trajectory's, repeated);
    batch_tokens: N."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lph = np.asarray(head_log_probs, dtype=np.float64)
    lqh = np.asarray(sampler_head_log_probs, dtype=np.float64)
    scale = np.asarray(advantage, dtype=np.float64) / float(batch_tokens)
    p, q = np.exp(lph), np.exp(lqh)
    p_mass, q_mass = p.sum(-1), q.sum(-1)
    rho = np.maximum(1.0 - q_mass, EPS) / np.maximum(1.0 - p_mass, EPS)
    residual = q - rho[:, None] * p
    centering = (residual * lph).sum(-1)
    dense = scale * (1.0 - residual.sum(-1))
    n, k = lph.shape
    tokens = np.asarray(tokens, dtype=np.int64)
    head_ids = np.asarray(head_ids, dtype=np.int64)
    # the places: a row's head tokens, and its drawn token (merged into its head entry when it is among them)
    inside = head_ids == tokens[:, None]
    add = scale[:, None] * residual - np.where(inside, scale[:, None], 0.0)
    head_values = dense[:, None] * p + add
    alone = ~inside.any(axis=1)
    rows = np.concatenate([np.repeat(np.arange(n), k), np.flatnonzero(alone)])
    places = np.concatenate([head_ids.reshape(-1), tokens[alone]])
    values = np.concatenate([head_values.reshape(-1), dense[alone] * np.exp(lp[alone]) - scale[alone]])
    keep = places >= 0  # a head shorter than k is padded with -1
    return HeadTerms(loss=float((scale * (-lp + centering)).sum()), dense=dense.astype(np.float32), rows=rows[keep].astype(np.int32), tokens=places[keep],
                     values=values[keep].astype(np.float32), centering=centering, sampler_mass=q_mass, scored_mass=p_mass,
                     kl=float((np.asarray(sampler_log_probs, dtype=np.float64) - lp).mean()) if n else 0.0, scale=scale, residual=residual)


def frozen_loss(terms: HeadTerms, log_probs: np.ndarray, head_log_probs: np.ndarray) -> float:
    """The rows' part of the loss the terms are the gradient of, at other log-probabilities of the same tokens (a
    forward after a step): the residuals and the advantages as they were, so that its change is the one the gradient
    predicts to first order."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lph = np.where(terms.residual != 0.0, np.asarray(head_log_probs, dtype=np.float64), 0.0)  # a padded place's -inf times 0
    return float((terms.scale * (-lp + (terms.residual * lph).sum(-1))).sum())


def logits_gradient(terms: HeadTerms, probabilities: np.ndarray) -> np.ndarray:
    """The gradient at the logits the terms stand for, written out dense ([rows, vocab] probabilities of the scored
    forward): for checks."""
    g = terms.dense.astype(np.float64)[:, None] * np.asarray(probabilities, dtype=np.float64)
    g[terms.rows, terms.tokens] = terms.values
    return g
