"""Image augmentation on the device, on a batch of uint8 frames, in the family the π0.5 hosts use on their non-wrist
cameras (openpi: random crop to 95% and resize back, rotation within ±5°, brightness / contrast / saturation jitter).
One `grid_sample` does crop and rotation together; the color jitter is elementwise. Per-sample parameters come from a
device generator, so the batch is one launch sequence and nothing touches the CPU. The output is the engine's image
input: bf16 [B, 3, H, W] in [-1, 1].

Augmentation is random by definition, so it is not an equivalence target; what the step sees is the augmented frame
either way. The host's exact parameter distributions differ by host and version: set them to the host's.
"""

from __future__ import annotations

import math

import torch


class GpuImageAugment:
    def __init__(self, *, crop_scale: float = 0.95, rotate_degrees: float = 5.0, brightness: float = 0.3, contrast: float = 0.4,
                 saturation: float = 0.5, enabled: bool = True, seed: int = 0, device: torch.device | str = "cuda"):
        self.crop_scale, self.rotate_degrees = crop_scale, rotate_degrees
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation
        self.enabled = enabled
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)

    def _uniform(self, batch: int, low: float, high: float) -> torch.Tensor:
        return torch.rand(batch, generator=self.generator, device=self.device) * (high - low) + low

    def __call__(self, images_u8: torch.Tensor, augment: bool | None = None) -> torch.Tensor:
        """images_u8: uint8 [B, 3, H, W] on the device. Returns bf16 [B, 3, H, W] in [-1, 1]."""
        if images_u8.dtype != torch.uint8 or images_u8.dim() != 4:
            raise ValueError("expected uint8 [B, 3, H, W]")
        x = images_u8.to(torch.float32) / 255.0
        if augment if augment is not None else self.enabled:
            B, _, H, W = x.shape
            # crop (scale s, random offset inside the frame) and rotation as one affine resample
            s = self.crop_scale
            theta_deg = self._uniform(B, -self.rotate_degrees, self.rotate_degrees)
            cos, sin = torch.cos(theta_deg * math.pi / 180.0), torch.sin(theta_deg * math.pi / 180.0)
            tx = self._uniform(B, -(1.0 - s), 1.0 - s)
            ty = self._uniform(B, -(1.0 - s), 1.0 - s)
            affine = torch.zeros(B, 2, 3, device=self.device, dtype=torch.float32)
            affine[:, 0, 0], affine[:, 0, 1], affine[:, 0, 2] = s * cos, -s * sin, tx
            affine[:, 1, 0], affine[:, 1, 1], affine[:, 1, 2] = s * sin, s * cos, ty
            grid = torch.nn.functional.affine_grid(affine, (B, 3, H, W), align_corners=False)
            x = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            # color jitter: brightness (multiply), contrast (about the per-image mean), saturation (toward gray)
            b = self._uniform(B, 1.0 - self.brightness, 1.0 + self.brightness).view(B, 1, 1, 1)
            c = self._uniform(B, 1.0 - self.contrast, 1.0 + self.contrast).view(B, 1, 1, 1)
            sat = self._uniform(B, 1.0 - self.saturation, 1.0 + self.saturation).view(B, 1, 1, 1)
            x = x * b
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * c + mean
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            x = (x - gray) * sat + gray
            x = x.clamp_(0.0, 1.0)
        return (x * 2.0 - 1.0).to(torch.bfloat16)
