"""The Qwen3.5-family vision tower as the host runs it, for a decoder that takes image embeddings as given rows.

The native decoder has no vision tower yet. A host that serves it (flashrt_train/lm_serve.py) computes an image's
embeddings with the family's own tower and processor from transformers and hands them over: the arithmetic of the
image rows is then the host's, the same the trainer's forward uses. The tower is built from the checkpoint's
``vision_config`` and its ``model.visual.*`` weights alone; the language model is not loaded.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Optional, Sequence

import numpy as np
import torch

from flashrt_train.lm_serve import Image


class VisionTower:
    def __init__(self, model_dir: str, device: str = "cuda:0", dtype: torch.dtype = torch.float32) -> None:
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        config = AutoConfig.from_pretrained(model_dir)
        self.merge = int(config.vision_config.spatial_merge_size)
        self.image_token = int(config.image_token_id)
        self.model_dir = model_dir
        self.processor = None  # the family's image processor, loaded when pictures are first given
        tower = Qwen3_5VisionModel(config.vision_config)
        state = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "model*.safetensors"))):
            with safe_open(path, "pt") as f:
                for key in f.keys():
                    if key.startswith("model.visual."):
                        state[key[len("model.visual.") :]] = f.get_tensor(key)
        tower.load_state_dict(state, strict=True)
        self.tower = tower.to(device=device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype
        with open(os.path.join(model_dir, "config.json")) as f:
            self.hidden = int(json.load(f)["vision_config"]["out_hidden_size"])

    @torch.no_grad()
    def encode_pixels(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, embed_dtype=np.float32) -> list[Image]:
        """Images already cut into patches (the processor's ``pixel_values`` and ``image_grid_thw``)."""
        grid = grid_thw.to(self.device)
        out = self.tower(pixel_values.to(device=self.device, dtype=self.dtype), grid_thw=grid, return_dict=True).pooler_output
        values = out.float().cpu().numpy()
        if embed_dtype == np.uint16:  # the decoder's bf16 profile takes bf16 codes
            values = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        images, at = [], 0
        for t, h, w in grid_thw.tolist():
            if t != 1:
                raise NotImplementedError("images only: a grid of one frame")
            hh, ww = h // self.merge, w // self.merge
            images.append(Image(np.ascontiguousarray(values[at : at + hh * ww]), (hh, ww)))
            at += hh * ww
        return images

    def encode(self, pictures: Sequence, embed_dtype=np.float32, pixel_dtype: Optional[torch.dtype] = None) -> list[Image]:
        """PIL images (or what the family's image processor takes). ``pixel_dtype``: the processor's pixel values are
        rounded to it before the tower computes from them. A trainer that is given its trajectories' pixel values in
        bf16 (verl's ``data.pixel_dtype``) computes from the rounded values; a rollout whose recorded probabilities
        are to be the trainer's must too."""
        if not pictures:
            return []
        if self.processor is None:
            from transformers import AutoImageProcessor

            self.processor = AutoImageProcessor.from_pretrained(self.model_dir)
        batch = self.processor(images=list(pictures), return_tensors="pt")
        pixels = batch["pixel_values"] if pixel_dtype is None else batch["pixel_values"].to(pixel_dtype)
        return self.encode_pixels(pixels, batch["image_grid_thw"], embed_dtype)
