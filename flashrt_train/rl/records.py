"""The kept prefix of every transition, between the rollout and the update.

`Trainer.policy_export` hands the prefix out as flat records (every layer's keys and values, the action tokens' mask,
the rotary tables); `Trainer.policy_import` takes any of them back in any batch and order, and the update then runs
the action expert alone. This store holds an iteration's records: on the trainer's device, where a batch of them is
picked by index without leaving it, or in page-locked host memory when the device has no room for them.

An absent camera's keys and values are never read (its tokens are padding), so its columns can be left out of the
store and come back as zeros. That needs the record's layout, which is checked against the engine's record size; a
layout this file does not know is stored whole.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass

import numpy as np

from flashrt_train import device, native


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
    """`capacity` records for `trainer`: on its device (`placement="device"`), or in page-locked host memory
    (`"host"`), there with as many of the first rows as `device_bytes` holds on the device (a store split where the device has room for
    part of an iteration's records: a batch's rows are gathered from either part in one launch, the host part read by
    the device through its mapping). With `trainer=None` the store is plain host memory (tests of the layout)."""

    def __init__(self, record_bytes: int, capacity: int, *, horizon: int, text_tokens: int, absent_cameras=(), trainer=None,
                 placement: str = "device", full: bool = False, layout: RecordLayout = RecordLayout(), device_bytes: int = 0):
        if placement not in ("device", "host"):
            raise ValueError(f"placement {placement!r}: device or host")
        self.bytes, self.layout, self.trainer = record_bytes, layout, trainer
        self.on_device = placement == "device" and trainer is not None
        self.keys = layout.keys(text_tokens, horizon)
        self.kv = layout.key_value_bytes(self.keys)
        keep = np.ones(self.keys, dtype=bool)
        for c in absent_cameras:
            keep[c * layout.camera_tokens:(c + 1) * layout.camera_tokens] = False
        self.known_layout = layout.record_bytes(text_tokens, horizon) == record_bytes
        self.compact = bool(absent_cameras) and not full and self.known_layout
        self.kept = int(keep.sum()) if self.compact else self.keys
        self.stored = layout.key_value_bytes(self.kept) + (self.bytes - self.kv)
        # a record as units of `unit` bytes, and for every unit of a stored record the unit of the whole record it holds
        column = layout.head_dim * 2
        self.unit = math.gcd(math.gcd(column, record_bytes), self.stored)
        if self.compact:
            per = column // self.unit
            columns = np.arange(2 * layout.layers * self.keys).reshape(2 * layout.layers, self.keys)[:, keep].reshape(-1)
            kept_units = (columns[:, None] * per + np.arange(per)[None, :]).reshape(-1)
            tail = np.arange(self.kv // self.unit, record_bytes // self.unit)
            self._source = np.concatenate([kept_units, tail]).astype(np.int64)
        self._maps = {}     # by batch: for every stored unit of the batch, the unit of the batch's whole records
        self._pinned = 0
        self.device_rows = 0  # a split store: rows [0, device_rows) on the device, the rest in self.data (host)
        self.head = None
        if self.on_device or trainer is None:
            if device_bytes:
                raise ValueError("device_bytes splits a host store")
            self.data = device.Array(trainer, (capacity, self.stored), np.uint8)
        else:
            self.device_rows = max(0, min(int(device_bytes) // self.stored, capacity))
            if self.device_rows:
                self.head = device.Array(trainer, (self.device_rows, self.stored), np.uint8)
            host_rows = capacity - self.device_rows
            self._pinned = native.host_alloc(max(host_rows * self.stored, 1))
            flat = np.ctypeslib.as_array((ctypes.c_uint8 * max(host_rows * self.stored, 1)).from_address(self._pinned))
            self.data = flat[:host_rows * self.stored].reshape(host_rows, self.stored)

    def close(self) -> None:
        if self._pinned:
            self.data = self.head = None
            native.host_free(self._pinned)
            self._pinned = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def in_place(self) -> bool:
        """Whether a batch's records can be exported straight into the store's rows (`rows`)."""
        return self.on_device and not self.compact

    def rows(self, row0: int, n: int):
        """The store's rows [row0, row0 + n) as the engine's export target (only when `in_place`)."""
        return self.data[row0:row0 + n]

    def _map(self, n: int):
        if n not in self._maps:
            whole = self.bytes // self.unit
            index = (np.arange(n, dtype=np.int64)[:, None] * whole + self._source[None, :]).reshape(-1)
            self._maps[n] = device.from_numpy(self.trainer, index)
        return self._maps[n]

    def _units(self, array, n: int, nbytes: int):
        return array.reshape(n * nbytes // self.unit, self.unit)

    def put(self, row0: int, rec) -> None:
        """Stores a batch's whole records (a device array [n, record bytes]) at rows row0 on."""
        n = rec.shape[0]
        if self.compact:
            small = device.Array(self.trainer, (n, self.stored), np.uint8)
            self._units(rec, n, self.bytes).take(self._map(n), out=self._units(small, n, self.stored))
            rec = small
        if self._pinned:
            head = max(0, min(n, self.device_rows - row0))  # the batch's rows that fall in the device part
            if head:
                self.head[row0:row0 + head].copy_(rec[:head])
            if head < n:
                start = row0 + head - self.device_rows
                self.trainer.copy(self._pinned + start * self.stored, rec[head:], (n - head) * self.stored)
        else:
            self.data[row0:row0 + n].copy_(rec)

    def get(self, idx, out=None):
        """The whole records of rows `idx` (an int64 array [n] where the store's arithmetic runs) into `out` (an array
        [n, record bytes], made here when None); returns it."""
        n = len(idx)
        if out is None:
            out = device.Array(self.trainer, (n, self.bytes), np.uint8)
        if not self.compact:
            if self._pinned:
                return self._from_host(idx, out)
            return self.data.take(idx, out=out)
        stored = device.Array(self.trainer, (n, self.stored), np.uint8)
        if self._pinned:
            self._from_host(idx, stored)
        else:
            self.data.take(idx, out=stored)
        out.zero_()
        self._units(out, n, self.bytes).put(self._map(n), self._units(stored, n, self.stored))
        return out

    def to_policy(self, idx, scratch=None) -> None:
        """Makes the records of rows `idx` the trainer's kept prefix: straight from the store's rows when they are whole
        records on the device, else through `scratch` (an array [n, record bytes], made here when None)."""
        if self.in_place:
            self.trainer.policy_import(self.data, rows=idx)
        else:
            self.trainer.policy_import(self.get(idx, scratch))

    def _from_host(self, idx, dst):
        """Rows `idx` (device int64 [n]) of a host store into a device array, read by the device itself from the
        page-locked rows (mapped into its address space) in one gather: no host-side copy, the link's bandwidth. In a
        split store the rows of the device part come from there."""
        if self.head is not None:
            self.trainer.gather_rows_split(dst, self.head, self._pinned, self.device_rows, idx, len(idx), self.stored)
        else:
            self.trainer.gather_rows(dst, self._pinned, idx, len(idx), self.stored)
        return dst
