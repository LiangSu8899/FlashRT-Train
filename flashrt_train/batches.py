"""A set of pre-processed batches on disk: what the framework-free runtime trains from (`apps/train_pi05`).

A host prepares batches the way it prepares them for its own trainer (decoding, augmentation, tokenization, the noise
and the times of its objective) and writes them once with `BatchWriter`; the runtime reads them back in order
(`native/runtime/batches.h` states the layout), and so does `BatchSet` here. The files hold the batches back to back:

    batches.json     the sizes and the image form ("u8" or "bf16")
    images.bin       per batch [cameras, batch, H, W, 3] uint8 (the engine maps the pixels), or
                     [cameras, batch, 3, H, W] bf16 in [-1, 1] as their 16 bits (a host that augments on its side)
    tokens.bin       [batch, text_tokens] int64      masks.bin   [batch, text_tokens] uint8, 1 = a valid token
    actions.bin      [batch, horizon, action_dim] fp32      noise.bin   the same shape
    time.bin         [batch] fp32
    image_masks.bin  (optional) [batch, cameras] uint8, 1 = the camera is present

`lr_at` is the runtime's learning-rate schedule (linear warmup into a cosine decay, in a host's form), in double as it
computes it.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

FORMAT = "flashrt_train.batches/1"
FILES = ("images", "tokens", "masks", "actions", "noise", "time")


def lr_at(step: int, *, lr: float = 2.5e-5, warmup_steps: int = 1000, decay_steps: int = 30000, decay_lr: float = 2.5e-6,
          form: str = "factor") -> float:
    """The learning rate of a 0-based step in one of the runtime's two forms (`native/runtime/schedule.h`): "factor", a
    LambdaLR factor times the peak with the cosine over the step itself, or "openpi", openpi's PyTorch launcher's own
    schedule with the cosine over the steps after the warmup (`flashrt_train.hosts.openpi.form.Form.lr` is the same)."""
    if form == "openpi":
        if step < warmup_steps:
            init_lr = lr / (warmup_steps + 1)
            return init_lr + (lr - init_lr) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        return decay_lr + (lr - decay_lr) * (0.5 * (1.0 + math.cos(math.pi * progress)))
    if form != "factor":
        raise ValueError("form is factor or openpi")
    if step < warmup_steps:
        if step <= 0:
            factor = 1.0 / float(warmup_steps + 1)
        else:
            frac = 1.0 - float(step) / float(warmup_steps)
            factor = (1.0 / float(warmup_steps + 1) - 1.0) * frac + 1.0
    else:
        s = float(min(step, decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * s / float(decay_steps)))
        alpha = decay_lr / lr
        factor = (1.0 - alpha) * cosine + alpha
    return lr * factor


def _shapes(meta: dict) -> dict:
    b, c, h, w = meta["batch"], meta["cameras"], meta["height"], meta["width"]
    images = ((c, b, h, w, 3), np.uint8) if meta["images"] == "u8" else ((c, b, 3, h, w), np.uint16)
    chunk = (b, meta["horizon"], meta["action_dim"])
    return {"images": images, "tokens": ((b, meta["text_tokens"]), np.int64), "masks": ((b, meta["text_tokens"]), np.uint8),
            "actions": (chunk, np.float32), "noise": (chunk, np.float32), "time": ((b,), np.float32), "image_masks": ((b, c), np.uint8)}


class BatchWriter:
    """Writes a set batch by batch; `close` writes its manifest (a set without one is not a set)."""

    def __init__(self, directory: str, *, batch: int, cameras: int, text_tokens: int, horizon: int, action_dim: int, height: int = 224,
                 width: int = 224, images: str = "u8", image_masks: bool = False):
        if images not in ("u8", "bf16"):
            raise ValueError("images are u8 or bf16")
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self.meta = {"format": FORMAT, "batches": 0, "batch": int(batch), "cameras": int(cameras), "height": int(height), "width": int(width),
                     "text_tokens": int(text_tokens), "horizon": int(horizon), "action_dim": int(action_dim), "images": images}
        self._shapes = _shapes(self.meta)
        self._names = FILES + (("image_masks",) if image_masks else ())
        self._files = {name: open(os.path.join(directory, name + ".bin"), "wb") for name in self._names}

    def write(self, **fields) -> None:
        """One batch: images, tokens, masks, actions, noise, time (and image_masks), each in the set's shape."""
        if set(fields) != set(self._names):
            raise ValueError(f"a batch has {sorted(self._names)}")
        for name in self._names:
            shape, dtype = self._shapes[name]
            a = np.ascontiguousarray(fields[name], dtype=dtype)
            if a.shape != shape:
                raise ValueError(f"{name} must be {shape}, got {a.shape}")
            self._files[name].write(a)
        self.meta["batches"] += 1

    def close(self) -> None:
        for f in self._files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        with open(os.path.join(self.directory, "batches.json"), "w") as f:
            json.dump(self.meta, f)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class BatchSet:
    """A set's batches by index, as host arrays."""

    def __init__(self, directory: str):
        with open(os.path.join(directory, "batches.json")) as f:
            self.meta = json.load(f)
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{directory}: not a batch set of format {FORMAT}")
        self.directory, self._shapes = directory, _shapes(self.meta)
        self.names = FILES + (("image_masks",) if os.path.exists(os.path.join(directory, "image_masks.bin")) else ())
        for name, value in self.meta.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return self.meta["batches"]

    def read(self, index: int) -> dict:
        index %= len(self)
        out = {}
        for name in self.names:
            shape, dtype = self._shapes[name]
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            with open(os.path.join(self.directory, name + ".bin"), "rb") as f:
                f.seek(index * nbytes)
                out[name] = np.frombuffer(f.read(nbytes), dtype=dtype).reshape(shape)
        return out


def write_synthetic(directory: str, *, batches: int, batch: int, cameras: int = 3, text_tokens: int = 48, horizon: int = 50, action_dim: int = 32,
                    size: int = 224, images: str = "u8", seed: int = 0) -> None:
    """A set of addressed draws: pixels, prompts of varying length, actions, noise and times. For checks and timings."""
    with BatchWriter(directory, batch=batch, cameras=cameras, text_tokens=text_tokens, horizon=horizon, action_dim=action_dim, height=size,
                     width=size, images=images) as writer:
        for i in range(batches):
            g = np.random.Generator(np.random.Philox(key=[int(seed), 200], counter=[i, 0, 0, 0]))
            pixels = np.frombuffer(g.bytes(cameras * batch * size * size * 3), dtype=np.uint8).reshape(cameras, batch, size, size, 3)
            if images == "bf16":  # the engine's own map of the pixels, as a host would hand over its augmented images
                x = pixels.transpose(0, 1, 4, 2, 3).astype(np.float32) * np.float32(1.0 / 255.0) * np.float32(2.0) - np.float32(1.0)
                bits = x.view(np.uint32)
                pixels = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
            lengths = g.integers(text_tokens // 2, text_tokens + 1, size=batch)
            masks = (np.arange(text_tokens)[None, :] < lengths[:, None]).astype(np.uint8)
            tokens = (g.integers(10, 2000, size=(batch, text_tokens)) * masks).astype(np.int64)
            writer.write(images=pixels, tokens=tokens, masks=masks, actions=g.standard_normal((batch, horizon, action_dim), dtype=np.float32),
                         noise=g.standard_normal((batch, horizon, action_dim), dtype=np.float32),
                         time=(g.random(batch, dtype=np.float32) * np.float32(0.998) + np.float32(0.001)))
