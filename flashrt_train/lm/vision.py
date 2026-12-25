"""Images for a Qwen3.5-family decoder without a host framework: the family's image processor written out in numpy,
and the native tower (flashrt_train.lm.Vision) behind the call a serving loop makes.

The processor (Qwen2VLImageProcessor in transformers, the checkpoint's processor_config.json): an RGB frame is
rescaled and normalized in one step, ``(x - mean / f) / (std / f)`` in fp32 with ``f`` the rescale factor, cut into
patches with the patches of every merge x merge block together, and its single frame repeated over the temporal
patch. The resize the processor applies first leaves a frame alone when its sides are multiples of patch x merge and
its area is within the configured bounds; frames that are not are refused here instead of resampled.
"""
from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np

from flashrt_train import lm
from flashrt_train.lm.serve import Image


def round_bf16(x: np.ndarray) -> np.ndarray:
    """fp32 values rounded to bf16 (to nearest, ties to even), as fp32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + (np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def bf16_codes(x: np.ndarray) -> np.ndarray:
    return (round_bf16(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


class Processor:
    def __init__(self, model_dir: str) -> None:
        # processor_config.json holds the image processor's settings under "image_processor"; older checkpoints keep
        # them alone in preprocessor_config.json
        path = os.path.join(model_dir, "processor_config.json")
        if not os.path.exists(path):
            path = os.path.join(model_dir, "preprocessor_config.json")
        with open(path) as f:
            c = json.load(f)
        c = c.get("image_processor", c)
        self.patch, self.temporal, self.merge = int(c["patch_size"]), int(c["temporal_patch_size"]), int(c["merge_size"])
        size = c.get("size", {})
        self.min_pixels = int(size.get("shortest_edge", c.get("min_pixels", 0)))
        self.max_pixels = int(size.get("longest_edge", c.get("max_pixels", 1 << 62)))
        scale = np.float32(1.0 / float(c.get("rescale_factor", 1.0 / 255.0)))
        self.mean = (np.asarray(c["image_mean"], dtype=np.float32) * scale).astype(np.float32)
        self.std = (np.asarray(c["image_std"], dtype=np.float32) * scale).astype(np.float32)

    def grid(self, h: int, w: int) -> tuple[int, int]:
        factor = self.patch * self.merge
        if h % factor or w % factor or not self.min_pixels <= h * w <= self.max_pixels or max(h, w) > 200 * min(h, w):
            raise NotImplementedError(f"a {h} x {w} frame: the processor would resample it (sides a multiple of {factor}, "
                                      f"{self.min_pixels} to {self.max_pixels} pixels are taken as they are)")
        return h // self.patch, w // self.patch

    def patches(self, frame: np.ndarray) -> np.ndarray:
        """An RGB frame [h, w, 3] uint8 -> fp32 [h/patch * w/patch, 3 * temporal * patch * patch]."""
        h, w, channels = frame.shape
        gh, gw = self.grid(h, w)
        m, p = self.merge, self.patch
        x = (frame.astype(np.float32) - self.mean) / self.std  # [h, w, c]
        x = x.reshape(gh // m, m, p, gw // m, m, p, channels).transpose(0, 3, 1, 4, 6, 2, 5)  # [gh/m, gw/m, m, m, c, p, p]
        x = np.broadcast_to(x[:, :, :, :, :, None], (gh // m, gw // m, m, m, channels, self.temporal, p, p))
        return np.ascontiguousarray(x).reshape(gh * gw, channels * self.temporal * p * p)


class Tower:
    """Frames to the decoder's image rows: the processor above and the native tower on ``device``, with its copies on
    the devices of ``helpers`` (lm.Vision)."""

    def __init__(self, model_dir: str, device: int = 0, helpers: Sequence[int] = ()) -> None:
        self.processor = Processor(model_dir)
        self.vision = lm.Vision(model_dir, device, helpers)
        if (self.vision.patch, self.vision.temporal, self.vision.merge) != (self.processor.patch, self.processor.temporal, self.processor.merge):
            raise ValueError("the checkpoint's processor and tower disagree on the patch layout")

    def encode(self, frames: Sequence[np.ndarray], embed_dtype=np.float32, pixel_dtype: str = "fp32") -> list[Image]:
        """``pixel_dtype`` "bf16": the pixel values are rounded to bf16 before the tower computes from them (a trainer
        that is given its trajectories' pixel values in bf16 computes from the rounded values)."""
        if not frames:
            return []
        pixels = np.concatenate([self.processor.patches(np.asarray(f)) for f in frames])
        if pixel_dtype == "bf16":
            pixels = round_bf16(pixels)
        grids = [self.processor.grid(*np.asarray(f).shape[:2]) for f in frames]
        rows = self.vision.encode(pixels, np.asarray([[1, gh, gw] for gh, gw in grids], dtype=np.int64))
        if embed_dtype == np.uint16:  # a bf16 decoder takes bf16 codes
            rows = bf16_codes(rows).reshape(rows.shape)
        images, at, m = [], 0, self.processor.merge
        for gh, gw in grids:
            hh, ww = gh // m, gw // m
            images.append(Image(np.ascontiguousarray(rows[at : at + hh * ww]), (hh, ww)))
            at += hh * ww
        return images

    def backward(self, frames: Sequence[np.ndarray], d_rows: np.ndarray, pixel_dtype: str = "fp32") -> None:
        """encode's backward: d_rows [the frames' rows, hidden] fp32, the adjoint of the rows encode gave (as the
        decoder took them, bf16 codes or not); the tower's gradients are added to."""
        if not frames:
            return
        pixels = np.concatenate([self.processor.patches(np.asarray(f)) for f in frames])
        if pixel_dtype == "bf16":
            pixels = round_bf16(pixels)
        grids = [self.processor.grid(*np.asarray(f).shape[:2]) for f in frames]
        self.vision.backward(pixels, np.asarray([[1, gh, gw] for gh, gw in grids], dtype=np.int64), d_rows)
