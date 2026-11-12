"""The kept prefix of every transition, between the rollout and the update.

`Trainer.policy_export` hands the prefix out as flat records (every layer's keys and values, the action tokens' mask,
the rotary tables); `Trainer.policy_import` takes any of them back in any batch and order, and the update then runs
the action expert alone. This store holds an iteration's records on a device of the host's choice.

An absent camera's keys and values are never read (its tokens are padding), so its columns can be left out of the
store and come back as zeros. That needs the record's layout, which is checked against the engine's record size; a
layout this file does not know is stored whole.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RecordLayout:
    """What a record is made of. The defaults are pi0.5's."""

    layers: int = 18
    head_dim: int = 256
    camera_tokens: int = 256
    cameras: int = 3

    def keys(self, text_tokens: int, horizon: int) -> int:
        return self.cameras * self.camera_tokens + text_tokens + horizon

    def key_value_bytes(self, keys: int) -> int:
        return 2 * self.layers * keys * self.head_dim * 2  # keys and values of every layer, bf16

    def record_bytes(self, text_tokens: int, horizon: int) -> int:
        keys = self.keys(text_tokens, horizon)
        pitch = (keys + 7) // 8 * 8
        pitch += 8 if pitch & (pitch - 1) == 0 else 0
        return (self.key_value_bytes(keys) + horizon * pitch + 2 * keys * self.head_dim * 2 + 63) // 64 * 64


class Records:
    """`capacity` records on `buffer_device`, handed back on `device`."""

    def __init__(self, record_bytes: int, capacity: int, *, horizon: int, text_tokens: int, absent_cameras=(), device="cpu",
                 buffer_device="cpu", full: bool = False, layout: RecordLayout = RecordLayout()):
        self.bytes, self.layout = record_bytes, layout
        self.dev, self.buf = torch.device(device), torch.device(buffer_device)
        self.keys = layout.keys(text_tokens, horizon)
        self.kv = layout.key_value_bytes(self.keys)
        keep = torch.ones(self.keys, dtype=torch.bool)
        for c in absent_cameras:
            keep[c * layout.camera_tokens:(c + 1) * layout.camera_tokens] = False
        self.known_layout = layout.record_bytes(text_tokens, horizon) == record_bytes
        self.compact = bool(absent_cameras) and not full and self.known_layout
        self.keep = torch.nonzero(keep).squeeze(1).to(self.buf)
        self.kept = int(keep.sum()) if self.compact else self.keys
        self.stored = layout.key_value_bytes(self.kept) + (self.bytes - self.kv)
        self.data = torch.empty(capacity, self.stored, dtype=torch.uint8, device=self.buf)

    def _columns(self, flat, n, keys):
        return flat.view(n, 2 * self.layout.layers, keys, self.layout.head_dim * 2)

    def put(self, rows, rec) -> None:
        rec = rec.to(self.buf)
        if self.compact:
            n = rec.shape[0]
            kv = self._columns(rec[:, : self.kv], n, self.keys).index_select(2, self.keep).reshape(n, -1)
            rec = torch.cat([kv, rec[:, self.kv:]], dim=1)
        self.data[rows] = rec

    def get(self, idx):
        rec = self.data[idx.to(self.buf)]
        if self.compact:
            n, kept_bytes = rec.shape[0], self.layout.key_value_bytes(self.kept)
            full = torch.zeros(n, self.bytes, dtype=torch.uint8, device=self.buf)
            self._columns(full[:, : self.kv], n, self.keys).index_copy_(2, self.keep, self._columns(rec[:, :kept_bytes], n, self.kept))
            full[:, self.kv:] = rec[:, kept_bytes:]
            rec = full
        return rec.to(self.dev).contiguous()
