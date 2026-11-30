"""A decision's prefix and chunks from FlashRT's Pi0.5 pipeline, in the arithmetic the trainer computes.

FlashRT (https://github.com/flashrt-project/FlashRT) serves Pi0.5 with an arithmetic option. In
``arithmetic="train_isomorphic"`` it computes the arithmetic of FlashRT-Train's aligned settings, and its batched pass
(``infer_isomorphic_batch``) computes a decision's observations in the trainer's prefix layout: the chunk it samples
from an observation, a prompt, a noise and a schedule is the chunk the trainer's policy schedule samples from them,
bit for bit, and so is its trace (every step's state and velocity) and its prefix (every layer's keys and values, the
last layer's input). The prefix is handed to the trainer (``Trainer.policy_prefix_given``), which builds the masks'
tables and the critic's features from it as from its own: the trainer does not compute the prefix during a rollout,
and what it keeps (the records the update reads, the features) is what its own prefix would have left.

The trainer has to compute FlashRT's arithmetic: FlashRT-Train's ``cuda_sm90`` target does by default; on other
targets the aligned settings are switched on (``ALIGNED_SETTINGS``, set in the environment before the trainer is
made). tools/pi05/flashrt_sampler_check.py confirms it on a device.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Mapping

import numpy as np

# FlashRT runs on PyTorch: imported before the trainer's library loads (which links the system's NCCL), so that torch's
# own NCCL is the one its symbols resolve against.
import torch  # noqa: F401

# The trainer's settings that make its arithmetic FlashRT's train_isomorphic (cuda_sm90 sets them by default).
ALIGNED_SETTINGS = {
    "FRT_TRAIN_ROPE_TABLES": "f64", "FRT_TRAIN_GEGLU": "logistic", "FRT_TRAIN_GATED_RESIDUAL": "one",
    "FRT_TRAIN_LINEAR_BIAS": "rounded", "FRT_TRAIN_ACTION_IN": "rounded", "FRT_TRAIN_LAYER_NORM": "tree",
    "FRT_TRAIN_RMS_NORM": "tree", "FRT_TRAIN_ADA_NORM": "tree", "FRT_TRAIN_PATCH_EMBED": "bf16",
    "FRT_TRAIN_TIME_PATH": "ordered", "FRT_TRAIN_ACTION_TAIL": "ordered", "FRT_TRAIN_JOINT_ATTENTION": "stated",
}


def use_aligned_settings(environ=None) -> None:
    """Sets the aligned settings in the environment (before the trainer is made); an explicit other value is an error."""
    env = os.environ if environ is None else environ
    for key, value in ALIGNED_SETTINGS.items():
        if env.get(key, value) != value:
            raise ValueError(f"{key}={env[key]!r}: FlashRT's train_isomorphic arithmetic needs {value!r}")
        env[key] = value


class _Weights(Mapping):
    """The checkpoint's tensors, read when asked, with the trainer's current values in place of the ones it trains."""

    def __init__(self, path, current):
        from safetensors import safe_open

        self._file = safe_open(str(path), framework="pt")
        self._keys = list(self._file.keys())
        self._current = current

    def __getitem__(self, key):
        return self._current[key] if key in self._current else self._file.get_tensor(key)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)


class FlashRTSampler:
    """A decision's chunks, traces and prefix from FlashRT's routed Pi0.5 binding, batched, in its train_isomorphic
    arithmetic.

    `checkpoint_dir`: the checkpoint the trainer was made from (FlashRT reads it the same way). `cameras` views,
    `horizon` actions a chunk, `steps` denoising steps, `text_tokens` text slots, as the trainer's policy (a camera
    slot for each view). `prefix_rows`: the trainer's prefix rows a sample (Trainer.prefix_len()). `batch`: the most
    observations a decision serves (FlashRT's graph is built for it; a decision of fewer fills it). `view_keys`: an
    observation's images.
    """

    def __init__(self, checkpoint_dir, *, horizon: int, steps: int, prefix_rows: int, text_tokens: int, batch: int,
                 cameras: int = 2, action_dim: int = 32, view_keys=("image", "wrist_image")):
        from flash_rt.hardware import detect_arch, resolve_pipeline_class

        if len(tuple(view_keys)) != cameras:
            raise ValueError(f"{cameras} camera slots for {len(tuple(view_keys))} views: FlashRT's batched prefix takes a view "
                             "in every slot")
        if prefix_rows != cameras * 256 + text_tokens:
            raise ValueError(f"prefix_rows {prefix_rows}: the trainer's layout is {cameras} cameras of 256 rows and {text_tokens} "
                             "text slots")
        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.horizon, self.steps, self.cameras, self.action_dim = horizon, steps, cameras, action_dim
        self.prefix_rows, self.text_tokens, self.batch = int(prefix_rows), int(text_tokens), int(batch)
        self.view_keys = tuple(view_keys)
        self._cls = resolve_pipeline_class("pi05", "torch", detect_arch())
        # FlashRT's schedule sampler: every schedule is the trainer's (times, a, b, sigma), a deterministic one with sigma
        # and the step noise zero. Made here, so its weights are on the device before the caller sizes what else it
        # keeps there.
        self._fe = self._cls(self.checkpoint_dir, num_views=self.cameras, chunk_size=self.horizon, num_steps=self.steps,
                             arithmetic="train_isomorphic", sde=True, denoise_trace=True,
                             isomorphic_prefix_rows=self.prefix_rows)
        self._fe.set_isomorphic_batch_size(self.batch)
        torch.cuda.empty_cache()  # the load's freed temporaries (about as much again as the weights) back to the device
        self._schedule = None  # the (times, a, b, sigma) the frontend holds
        self._served = 0       # observations of the last call
        self.weight_version = 0

    def sample(self, observations, prompts, noise, schedule, step_noise=None):
        """One chunk per observation: (actions [n, horizon, action_dim], trace x [steps, n, horizon, action_dim],
        trace v, same shape), FP32 host arrays valid until the next call. `noise` [n, horizon, action_dim]; `schedule`
        (times, a, b, sigma), sigma None for the deterministic sampler; `step_noise` [steps, n, horizon, action_dim]
        where sigma is given. The call's prefix is then `hand_over`'s."""
        n = len(observations)
        if n > self.batch:
            raise ValueError(f"{n} observations: the sampler was made for at most {self.batch}")
        times, a, b, sigma = schedule
        if sigma is None:
            sigma = np.zeros(len(times), np.float32)
            step_noise = None
        key = tuple(np.asarray(v, np.float32).tobytes() for v in (times, a, b, sigma))
        if self._schedule != key:
            self._fe.set_sampler_schedule(np.asarray(times, np.float32), np.asarray(a, np.float32), np.asarray(b, np.float32),
                                          np.asarray(sigma, np.float32))
            self._schedule = key
        eps = (np.zeros((self.steps, n, self.horizon, self.action_dim), np.float32) if step_noise is None
               else np.ascontiguousarray(step_noise, dtype=np.float32))
        images = [[np.ascontiguousarray(o[k], dtype=np.uint8) for k in self.view_keys] for o in observations]
        actions, tx, tv = self._fe.infer_isomorphic_batch(images, list(prompts), np.ascontiguousarray(noise, dtype=np.float32), eps,
                                                          text_tokens=self.text_tokens)
        self._served = n
        return actions, tx, tv

    def hand_over(self, trainer, lang_masks) -> None:
        """The last call's prefix as the trainer's kept prefix (Trainer.policy_prefix_given): its records and the
        critic's features are then what the trainer's own prefix of the same observations would have left.
        `lang_masks`: host [n, text_tokens], the trainer's (Policy.tokens)."""
        n = self._served
        masks = np.asarray(lang_masks, dtype=np.uint8)
        if n == 0 or masks.shape != (n, self.text_tokens):
            raise ValueError(f"lang_masks [{n}, {self.text_tokens}] of the last call's observations")
        pre = self._fe.isomorphic_batch_prefix()
        trainer.policy_prefix_given(n, pre["keys"], pre["values"], pre["layer_stride"], pre["hidden"], masks,
                                    np.ones((n, self.cameras), np.uint8), hidden_rows=pre["hidden_rows"])

    def load_weights(self, trainer) -> float:
        """The trainer's parameters as its forward reads them, into the frontend (FlashRT's in-place reload, which
        refuses to run on a failure part way). Frozen parameters are the checkpoint's; the trained ones are read from
        the trainer. When they are all the action expert's, only the expert is reloaded (the rest is the checkpoint's
        already). Returns the seconds the reloads took."""
        import torch

        current = {}
        for p in trainer.params():
            if p.grad is None:          # frozen: the checkpoint's value
                continue
            dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[p.dtype]
            value = torch.empty(p.shape, dtype=dtype, device=f"cuda:{torch.cuda.current_device()}")
            trainer.read_param(p.index, value)
            current[p.name] = value
        trainer.synchronize()
        weights = _Weights(self.checkpoint_dir / "model.safetensors", current)
        foreign = sorted(name for name in current if name not in set(weights))
        if foreign:
            raise NotImplementedError(f"FlashRT serves the checkpoint's parameters; the trainer trains {len(foreign)} that are not "
                                      f"in it (an adapter's: {foreign[:3]} ...)")
        # A policy training the action expert only (vision tower and language model frozen) hands FlashRT that
        # expert, the frozen rest kept where it is; anything else takes the whole model.
        expert = getattr(self._fe, "ACTION_EXPERT_NAMES", None)
        wrap = "model." if any(k.startswith("model.paligemma_with_expert.") for k in weights) else ""
        names = {wrap + name for name in expert} if expert is not None else None
        if names is not None and set(current) <= names and names <= set(weights):
            seconds = self._fe.reload_action_expert({name: weights[name] for name in names})
        else:
            seconds = self._fe.reload_weights(weights)
        self.weight_version += 1
        return seconds
