"""A flow policy over camera views and a text prompt, on the engine's policy schedule: the device side of an observation.

An environment's adapter (`libero.Policy`, `synthetic.Policy`) adds what is the environment's: how a prompt becomes
tokens, how the model's output becomes the environment's actions.
"""

import numpy as np

from flashrt_train import device as arrays

MINUS_ONE_BF16 = 0xBF80  # -1.0: a blank view


def device_images(trainer, views, out=None, pixels=None):
    """bf16 [B, 3, H, W] in [-1, 1] on the trainer's device from a view's uint8 [B, H, W, 3] (host): the pixels go up as
    they are and the engine maps them (`Trainer.images_to_model`). `out` and `pixels` are device arrays to reuse."""
    views = np.ascontiguousarray(views, dtype=np.uint8)
    n, height, width, _ = views.shape
    pixels = arrays.Array(trainer, views.shape, np.uint8) if pixels is None else pixels
    out = arrays.Array(trainer, (n, 3, height, width), arrays.BF16) if out is None else out
    pixels.set(views)
    trainer.images_to_model(pixels, out, n, height, width)
    return out


class ViewPolicy:
    """A checkpoint behind the trainer's policy schedule, fed the views `view_keys` of an observation. `cameras` slots
    run; a slot beyond the views is fed a blank image with its mask off (the host policy's form of an absent camera)."""

    view_keys = ("image", "wrist_image")

    def __init__(self, model_path, *, text_tokens=64, horizon=10, trainable=False, arena_gib=24.0, device=0, graph=False, trainer_kwargs=None,
                 cameras=2):
        from flashrt_train.native import Trainer

        if not len(self.view_keys) <= cameras <= 3:
            raise ValueError(f"{cameras} camera slots for {len(self.view_keys)} views")
        self.text_tokens, self.horizon, self.cameras = text_tokens, horizon, cameras
        kwargs = dict(objective="policy", gemm_algo="invariant", text_tokens=text_tokens, suffix_len=horizon, frozen=["paligemma."],
                      cameras=cameras, optimizer=trainable, max_grad_norm=1.0, device=device, arena_bytes=int(arena_gib * (1 << 30)))
        kwargs.update(trainer_kwargs or {})
        self.trainer = Trainer(str(model_path), **kwargs)
        if graph:
            self.trainer.set_policy_graph(True)
        self._held = None  # the device arrays of the last observation, by batch and view size

    def _arrays(self, n, height, width):
        """Device arrays for a batch of n observations, kept and reused: the pixels on their way up, a camera slot's
        images, the tokens. A narrower batch uses the first rows of the widest one's."""
        held = self._held
        if held is None or held["n"] < n or held["size"] != (height, width):
            trainer = self.trainer
            held = {"n": n, "size": (height, width), "pixels": arrays.Array(trainer, (n, height, width, 3), np.uint8),
                    "images": [arrays.Array(trainer, (n, 3, height, width), arrays.BF16) for _ in range(self.cameras)],
                    "tokens": arrays.Array(trainer, (n, self.text_tokens), np.int64)}
            for slot in range(len(self.view_keys), self.cameras):
                held["images"][slot].set(np.full((n, 3, height, width), MINUS_ONE_BF16, dtype=np.uint16))
            self._held = held
        return held

    def tokens(self, prompts):
        """(token ids int64 [B, text_tokens], masks uint8 [B, text_tokens]) of a batch's prompts, on the host."""
        raise NotImplementedError

    def env_actions(self, raw):
        """The environment's actions from the model's output (a device array [B, horizon, action_dim], or its values)."""
        raise NotImplementedError

    def observation(self, observations, prompts):
        """The engine's inputs for a batch of observations, on the device: bf16 [B, 3, H, W] in [-1, 1] per camera slot
        (the views, then blank slots), the slots' masks, the tokens. They are the policy's own arrays, valid until the
        next call."""
        n, views = len(observations), len(self.view_keys)
        first = observations[0][self.view_keys[0]]
        held = self._arrays(n, first.shape[0], first.shape[1])
        images = []
        for slot, key in enumerate(self.view_keys):
            out = held["images"][slot][:n]
            device_images(self.trainer, np.stack([o[key] for o in observations]), out=out, pixels=held["pixels"][:n])
            images.append(out)
        images += [held["images"][slot][:n] for slot in range(views, self.cameras)]
        cameras = np.tile(np.asarray([[1] * views + [0] * (self.cameras - views)], dtype=np.uint8), (n, 1))
        rows, masks = self.tokens(prompts)
        return {"images": images, "tokens": held["tokens"][:n].set(rows), "masks": masks, "cameras": cameras}

    def prefix(self, inputs):
        """The kept prefix of `observation`'s result."""
        self.trainer.policy_prefix(inputs["images"], inputs["tokens"], inputs["masks"], image_masks=inputs["cameras"])
