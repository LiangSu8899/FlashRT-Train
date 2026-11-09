"""Upload batches to the device on a side stream, one batch ahead of the step, so the step never waits for a copy.

The loader yields host batches (pinned memory from the DataLoader); the prefetcher copies the next batch while the
current step runs and hands back device tensors with the copy stream joined to the compute stream.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch


class DevicePrefetcher:
    def __init__(self, loader: Iterable[dict[str, Any]], device: torch.device | str = "cuda", transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None):
        self.loader = loader
        self.device = torch.device(device)
        self.transform = transform
        self.stream = torch.cuda.Stream(device=self.device)

    def _upload(self, batch: dict[str, Any]) -> dict[str, Any]:
        with torch.cuda.stream(self.stream):
            out = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    out[key] = value.to(self.device, non_blocking=True)
                else:
                    out[key] = value
            if self.transform is not None:
                out = self.transform(out)
        return out

    def __iter__(self) -> Iterator[dict[str, Any]]:
        it = iter(self.loader)
        try:
            nxt = self._upload(next(it))
        except StopIteration:
            return
        while True:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            current = nxt
            for value in current.values():
                if isinstance(value, torch.Tensor):
                    value.record_stream(torch.cuda.current_stream(self.device))
            try:
                nxt = self._upload(next(it))
            except StopIteration:
                nxt = None
            yield current
            if nxt is None:
                return
