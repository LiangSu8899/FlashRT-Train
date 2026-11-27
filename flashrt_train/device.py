"""Arrays on a trainer's device for a loop that has no tensor framework.

An `Array` is a shape and a dtype over device memory the engine allocated (`Trainer.device_alloc`). It is not a tensor
library: it holds memory, hands the engine its address, goes to and from numpy, and picks rows. Arithmetic on it is
the engine's (the model's calls, and the on-policy update's own arithmetic in `flashrt_train.native.Trainer`).

The binding takes an `Array` wherever it takes a framework's device tensor. Slicing the leading dimension gives a view
of the same memory; a view keeps its owner alive. bf16 values are held as their 16 bits (`uint16`).

With `trainer=None` an array lives in host memory behind the same interface: the loop's bookkeeping (buffers, records,
the ledger of a group) can then be tested without a device. Such an array is not something the engine can be handed.
"""

from __future__ import annotations

import numpy as np

BF16 = np.dtype(np.uint16)


class Array:
    is_cuda = True

    def __init__(self, trainer, shape, dtype=np.float32, *, _address: int | None = None, _owner=None, _host=None):
        self.trainer, self.shape, self.dtype = trainer, tuple(int(s) for s in shape), np.dtype(dtype)
        self._owner, self._owns, self._host = _owner, False, _host
        if trainer is None:
            if _host is None:
                self._host = np.empty(self.shape, dtype=self.dtype)
            self._address = int(self._host.ctypes.data)
        elif _address is None:
            self._address, self._owns = trainer.device_alloc(self.nbytes), True
        else:
            self._address = int(_address)

    # ---- what the binding reads ----
    def data_ptr(self) -> int:
        return self._address

    def numel(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1

    def element_size(self) -> int:
        return self.dtype.itemsize

    def is_contiguous(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        return self.numel() * self.dtype.itemsize

    def __len__(self) -> int:
        return self.shape[0]

    # ---- views ----
    def _row_bytes(self) -> int:
        return int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize

    def _view(self, shape, first_row: int, host) -> "Array":
        owner = self._owner if self._owner is not None else self
        return Array(self.trainer, shape, self.dtype, _address=self._address + first_row * self._row_bytes(), _owner=owner, _host=host)

    def __getitem__(self, key) -> "Array":
        """A view of rows of the leading dimension: an index, or a slice of step 1."""
        if isinstance(key, (int, np.integer)):
            i = int(key) + (self.shape[0] if key < 0 else 0)
            if not 0 <= i < self.shape[0]:
                raise IndexError(key)
            return self._view(self.shape[1:], i, None if self._host is None else self._host[i:i + 1].reshape(self.shape[1:]))
        if isinstance(key, slice):
            lo, hi, step = key.indices(self.shape[0])
            if step != 1:
                raise IndexError("a view is a contiguous run of rows")
            hi = max(hi, lo)
            return self._view((hi - lo, *self.shape[1:]), lo, None if self._host is None else self._host[lo:hi])
        raise IndexError("rows by an index or a slice; `take` picks rows by an index array")

    def reshape(self, *shape) -> "Array":
        shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)
        if int(np.prod(shape, dtype=np.int64)) * self.dtype.itemsize != self.nbytes:
            raise ValueError(f"cannot view {self.shape} as {shape}")
        owner = self._owner if self._owner is not None else self
        return Array(self.trainer, shape, self.dtype, _address=self._address, _owner=owner, _host=None if self._host is None else self._host.reshape(shape))

    def first(self, n: int, shape) -> "Array":
        """A view of the first elements as `shape` (a buffer sized for the widest batch, used at a narrower one)."""
        shape = tuple(int(s) for s in shape)
        count = int(np.prod(shape, dtype=np.int64))
        if count * self.dtype.itemsize > self.nbytes or shape[0] != n:
            raise ValueError(f"{shape} does not fit in {self.shape}")
        owner = self._owner if self._owner is not None else self
        host = None if self._host is None else self._host.reshape(-1)[:count].reshape(shape)
        return Array(self.trainer, shape, self.dtype, _address=self._address, _owner=owner, _host=host)

    # ---- host <-> device ----
    def set(self, host) -> "Array":
        """The host array's values (cast to this dtype) into the array; complete on return."""
        a = np.ascontiguousarray(host, dtype=self.dtype)
        if a.size != self.numel():
            raise ValueError(f"{a.shape} does not fill {self.shape}")
        if self._host is not None:
            self._host[...] = a.reshape(self.shape)
        elif a.nbytes:
            self.trainer.copy(self._address, a, a.nbytes)
        return self

    def numpy(self) -> np.ndarray:
        """A copy of the values on the host (waits for the device work queued so far)."""
        if self._host is not None:
            return self._host.copy()
        out = np.empty(self.shape, dtype=self.dtype)
        if out.nbytes:
            self.trainer.copy(out, self._address, out.nbytes)
        return out

    def copy_(self, src: "Array") -> "Array":
        if src.nbytes != self.nbytes:
            raise ValueError(f"{src.shape} does not fill {self.shape}")
        if self._host is not None:
            self._host[...] = src._host.reshape(self.shape)
        elif self.nbytes:
            self.trainer.copy(self._address, src._address, self.nbytes)
        return self

    def zero_(self) -> "Array":
        if self._host is not None:
            self._host[...] = 0
        elif self.nbytes:
            self.trainer.zero(self._address, self.nbytes)
        return self

    # ---- rows by index ----
    def take(self, rows: "Array", out: "Array | None" = None) -> "Array":
        """out[r] = self[rows[r]]; `rows`: an int64 array [n] on the same device."""
        n = len(rows)
        if out is None:
            out = Array(self.trainer, (n, *self.shape[1:]), self.dtype)
        if self._host is not None:
            out._host[...] = self._host[rows._host].reshape(out.shape)
        else:
            self.trainer.gather_rows(out, self, rows, n, self._row_bytes())
        return out

    def put(self, rows: "Array", src: "Array") -> "Array":
        """self[rows[r]] = src[r]."""
        if self._host is not None:
            self._host[rows._host] = src._host.reshape((len(rows), *self.shape[1:]))
        else:
            self.trainer.scatter_rows(self, src, rows, len(rows), self._row_bytes())
        return self

    def free(self) -> None:
        if self._owns and self._address:
            self.trainer.device_free(self._address)
        self._address, self._owns = 0, False

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


def empty(trainer, shape, dtype=np.float32) -> Array:
    return Array(trainer, shape, dtype)


def zeros(trainer, shape, dtype=np.float32) -> Array:
    return Array(trainer, shape, dtype).zero_()


def from_numpy(trainer, host, dtype=None) -> Array:
    host = np.asarray(host)
    return Array(trainer, host.shape, dtype or host.dtype).set(host)
