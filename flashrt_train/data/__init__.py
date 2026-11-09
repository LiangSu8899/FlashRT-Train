"""The data path in front of the step: a decoded-frame cache over a LeRobot dataset, a dataset that reads it, GPU-side
image augmentation, and a device prefetcher. None of it is a trainer: the host keeps its loop; these pieces exist so
that a step the engine made several times faster is not fed by a path that decodes video per sample on the CPU.
"""

from .augment import GpuImageAugment
from .cached_dataset import CachedLeRobotDataset
from .frame_cache import FrameCache, build_frame_cache
from .prefetch import DevicePrefetcher

__all__ = ["CachedLeRobotDataset", "DevicePrefetcher", "FrameCache", "GpuImageAugment", "build_frame_cache"]
