"""The rollout's chunks from FlashRT's Pi0.5 pipeline, in the arithmetic the trainer computes.

FlashRT (https://github.com/flashrt-project/FlashRT) serves Pi0.5 with an arithmetic option. In
``arithmetic="train_isomorphic"`` it computes the arithmetic of FlashRT-Train's aligned settings, so a chunk it
samples from an observation, a prompt, a noise and a schedule is the chunk the trainer's policy schedule samples from
them, bit for bit, and so is its trace: every step's state and velocity. The collector takes the chunk and the trace
from here and everything else from the trainer: the prefix the update reads (its records, the critic's features) is
the trainer's own, computed from the same observation.

The trainer has to compute FlashRT's arithmetic: FlashRT-Train's ``cuda_sm90`` target does by default; on other
targets the aligned settings are switched on (``ALIGNED_SETTINGS``, set in the environment before the trainer is
made). ``flashrt_train.rl.flashrt_sampler.check`` (tools/pi05/flashrt_sampler_check.py) confirms it on a device.

FlashRT's train_isomorphic mode serves one observation a call, so a decision of n environments is n calls.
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
    """Chunks and traces from FlashRT's routed Pi0.5 binding in its train_isomorphic arithmetic.

    `checkpoint_dir`: the checkpoint the trainer was made from (FlashRT reads it the same way). `cameras` views,
    `horizon` actions a chunk, `steps` denoising steps, as the trainer's policy. `prefix_rows`: the trainer's prefix
    rows a sample (Trainer.prefix_len(): its image rows and text token slots), where FlashRT picks the prefix GEMMs'
    algorithms at the trainer's row counts. `view_keys`: an observation's images.
    """

    def __init__(self, checkpoint_dir, *, horizon: int, steps: int, prefix_rows: int, cameras: int = 2,
                 action_dim: int = 32, view_keys=("image", "wrist_image")):
        from flash_rt.hardware import detect_arch, resolve_pipeline_class

        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.horizon, self.steps, self.cameras, self.action_dim = horizon, steps, cameras, action_dim
        self.prefix_rows = int(prefix_rows)
        self.view_keys = tuple(view_keys)[:cameras]
        self._cls = resolve_pipeline_class("pi05", "torch", detect_arch())
        # One frontend, FlashRT's schedule sampler: every schedule is the trainer's (times, a, b, sigma), a deterministic
        # one with sigma and the step noise zero, so the times are the schedule's own and not FlashRT's. Made here, so
        # its weights are on the device before the caller sizes what else it keeps there.
        self._fe = self._cls(self.checkpoint_dir, num_views=self.cameras, chunk_size=self.horizon, num_steps=self.steps,
                             arithmetic="train_isomorphic", sde=True, denoise_trace=True,
                             isomorphic_prefix_rows=self.prefix_rows)
        torch.cuda.empty_cache()  # the load's freed temporaries (about as much again as the weights) back to the device
        self._prompt = None  # the prompt the frontend holds
        self._calibrated = set()  # the prompts the frontend has run once (calibrate: buffers, graph)
        self._schedule = None  # the (times, a, b, sigma) the frontend holds
        self.weight_version = 0

    def _frontend(self, prompt: str, images):
        fe = self._fe
        if self._prompt != prompt:
            fe.set_prompt(prompt)
            self._prompt = prompt
            if prompt not in self._calibrated:
                fe.calibrate([images])
                self._calibrated.add(prompt)
                torch.cuda.empty_cache()  # the calibration's temporaries, as after the load
        return fe

    def _images(self, observation):
        return {"images": [np.ascontiguousarray(observation[k], dtype=np.uint8) for k in self.view_keys]}

    def sample(self, observations, prompts, noise, schedule, step_noise=None):
        """One chunk per observation: (actions [n, horizon, action_dim], trace x [steps, n, horizon, action_dim],
        trace v, same shape), FP32 on the host. `noise` [n, horizon, action_dim]; `schedule` (times, a, b, sigma), sigma
        None for the deterministic sampler; `step_noise` [steps, n, horizon, action_dim] where sigma is given."""
        times, a, b, sigma = schedule
        if sigma is None:
            sigma = np.zeros(len(times), np.float32)
            step_noise = None
        n = len(observations)
        actions = np.empty((n, self.horizon, self.action_dim), np.float32)
        tx = np.empty((self.steps, n, self.horizon, self.action_dim), np.float32)
        tv = np.empty_like(tx)
        zeros = np.zeros((self.steps, self.horizon, self.action_dim), np.float32)
        for j, (observation, prompt) in enumerate(zip(observations, prompts)):
            images = self._images(observation)
            fe = self._frontend(prompt, images)
            key = tuple(np.asarray(v, np.float32).tobytes() for v in (times, a, b, sigma))
            if self._schedule != key:
                fe.set_sampler_schedule(np.asarray(times, np.float32), np.asarray(a, np.float32), np.asarray(b, np.float32),
                                        np.asarray(sigma, np.float32))
                self._schedule = key
            eps = zeros if step_noise is None else np.ascontiguousarray(step_noise[:, j], dtype=np.float32)
            result = fe.infer(images, noise=np.ascontiguousarray(noise[j], dtype=np.float32), step_noise=eps)
            actions[j] = fe.raw_actions()
            tx[:, j] = result["denoise_trace"]["x"]
            tv[:, j] = result["denoise_trace"]["v"]
        return actions, tx, tv

    def load_weights(self, trainer) -> float:
        """The trainer's parameters as its forward reads them, into the frontend (FlashRT's in-place reload, which
        refuses to run on a failure part way). Frozen parameters are the checkpoint's; the trained ones are read from
        the trainer. Returns the seconds the reloads took."""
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
        seconds = self._fe.reload_weights(weights)
        self.weight_version += 1
        return seconds
