"""The critic of the frozen-prefix forms: a head on the language model's features, held by the engine.

The prefix does not train, so its features are computed once in the rollout (`Trainer.policy_prefix_features`), kept
with the transition, and the head trains on them without the model in the loop. The head itself is the engine's
(`flashrt_train.native.ValueHead`): an fp32 MLP whose value of a row does not depend on the rows beside it. This file
holds what the host decides: how the head starts, and the loss as a formula the tests read.
"""

from __future__ import annotations

import math

import numpy as np

from flashrt_train import native

from .draws import VALUE_INIT

HIDDEN = (1024, 512, 256)


def initial_values(dim: int, hidden=HIDDEN, seed: int = 0) -> list[np.ndarray]:
    """A head's starting weights and biases, layer by layer: uniform in +-1 / sqrt(fan in), the usual start of a linear
    layer. Addressed like every other draw of a run: by the seed and the layer, not by a stream's position."""
    widths, out = [int(dim), *[int(w) for w in hidden], 1], []
    for layer in range(len(widths) - 1):
        fan_in, fan_out = widths[layer], widths[layer + 1]
        bound = np.float32(1.0 / math.sqrt(fan_in))
        g = np.random.Generator(np.random.Philox(key=[int(seed), VALUE_INIT], counter=[layer, 0, 0, 0]))
        out.append((g.random((fan_out, fan_in), dtype=np.float32) * np.float32(2.0) - np.float32(1.0)) * bound)
        out.append((g.random((fan_out,), dtype=np.float32) * np.float32(2.0) - np.float32(1.0)) * bound)
    return out


def value_head(trainer, dim: int, *, hidden=HIDDEN, seed: int = 0, init=None, beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8,
               weight_decay: float = 0.01, max_grad_norm: float = 1.0) -> native.ValueHead:
    """The critic on the trainer's device, started from `init` or from `initial_values(dim, hidden, seed)`."""
    return native.ValueHead(trainer, dim, hidden, init if init is not None else initial_values(dim, hidden, seed), beta1=beta1, beta2=beta2,
                            eps=eps, weight_decay=weight_decay, max_grad_norm=max_grad_norm)


def huber(error, delta: float) -> np.ndarray:
    e, d = np.asarray(error, dtype=np.float32), np.float32(delta)
    return np.where(np.abs(e) < d, np.float32(0.5) * e * e, d * (np.abs(e) - np.float32(0.5 * delta)))


def clipped_value_loss(value, old_value, returns, clip: float, delta: float) -> np.ndarray:
    """Per decision: the Huber loss of the new value or of the new value held within `clip` of the rollout's,
    whichever is larger. The host's evaluation of what the engine computes (`ValueHead.backward`), operation for
    operation in fp32."""
    value, old_value, returns = (np.asarray(t, dtype=np.float32) for t in (value, old_value, returns))
    held = old_value + np.clip(value - old_value, np.float32(-clip), np.float32(clip))
    return np.maximum(huber(returns - value, delta), huber(returns - held, delta))


def values_of(head, trainer):
    """`head`'s values as `RolloutBuffer.set_values` takes them: features on the device in, the values on the host out."""
    from flashrt_train import device

    held = {}

    def values(features):
        n = len(features)
        if held.get("n", 0) < n:
            held["n"], held["out"] = n, device.Array(trainer, (n,))
        return head.values(features, n, held["out"][:n]).numpy()

    return values
