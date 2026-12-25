"""ctypes binding of the language-model rollout (native/api/flashrt_lm.h).

The shared library is found as ``flashrt_train.native`` finds it (``FRT_TRAIN_LIB`` or next to the package). A
``Decoder`` holds a model's sessions on the device; ``step`` gives some sessions more rows and advances some streams,
``propose`` asks the draft head for the next step's drafts. One thread at a time.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from flashrt_train.native import _find_library

ABI_VERSION = 4
MAX_DRAFTS = 4


class _Config(ctypes.Structure):
    _fields_ = [
        ("model_dir", ctypes.c_char_p),
        ("profile", ctypes.c_char_p),
        ("devices", ctypes.POINTER(ctypes.c_int32)),
        ("device_count", ctypes.c_int32),
        ("max_sessions", ctypes.c_int32),
        ("max_len", ctypes.c_int64),
        ("layers", ctypes.c_int32),
        ("pool_rows", ctypes.c_int64),
    ]


class _Info(ctypes.Structure):
    _fields_ = [
        ("vocab", ctypes.c_int64),
        ("hidden", ctypes.c_int64),
        ("shares", ctypes.c_int32),
        ("has_draft_head", ctypes.c_int32),
        ("embed_is_f32", ctypes.c_int32),
    ]


class _Rows(ctypes.Structure):
    _fields_ = [
        ("session", ctypes.c_int32),
        ("count", ctypes.c_int64),
        ("ids", ctypes.c_void_p),
        ("pos", ctypes.c_void_p),
        ("embeds", ctypes.c_void_p),
        ("embed_at", ctypes.c_void_p),
    ]


class _Stream(ctypes.Structure):
    _fields_ = [
        ("session", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("next", ctypes.c_int64),
        ("position", ctypes.c_int64),
        ("drafts", ctypes.c_int32),
        ("draft", ctypes.c_int64 * MAX_DRAFTS),
        ("limit", ctypes.c_int64),
        ("emitted", ctypes.c_int32),
        ("tokens", ctypes.c_int64 * (1 + MAX_DRAFTS)),
        ("log_probs", ctypes.c_float * (1 + MAX_DRAFTS)),
    ]


@dataclass
class Rows:
    """Rows a session is given: tokens after what it holds, their positions [3, count] (t, h, w) and, for the rows
    whose embedding is given instead of looked up, ``embeds`` [m, hidden] with ``embed_at`` [count] (an index or -1)."""

    session: int
    ids: np.ndarray
    pos: np.ndarray
    embeds: Optional[np.ndarray] = None
    embed_at: Optional[np.ndarray] = None


@dataclass
class Stream:
    """A stream between steps: its last sampled token (known, not yet given to the session) and that token's position."""

    session: int
    seed: int
    next: int
    position: int
    drafts: list[int] = field(default_factory=list)
    limit: int = 0  # the most tokens the next step may emit; 0: no limit
    tokens: list[int] = field(default_factory=list)  # what the last step emitted
    log_probs: list[float] = field(default_factory=list)
    # with Decoder.set_heads(k): per emitted token the k most probable tokens of its distribution, [emitted, k]
    head_ids: Optional[np.ndarray] = None
    head_log_probs: Optional[np.ndarray] = None


_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(_find_library())
        lib.frt_lm_last_error.restype = ctypes.c_char_p
        if lib.frt_lm_abi_version() != ABI_VERSION:
            raise RuntimeError(f"libflashrt_train has rollout ABI {lib.frt_lm_abi_version()}, this binding {ABI_VERSION}")
        lib.frt_lm_destroy.argtypes = [ctypes.c_void_p]
        lib.frt_lm_destroy.restype = None
        _lib = lib
    return _lib


def _check(code: int) -> None:
    if code != 0:
        raise RuntimeError(_load().frt_lm_last_error().decode())


class Decoder:
    def __init__(
        self,
        model_dir: str,
        max_sessions: int,
        max_len: int,
        profile: str = "fp32_stream",
        devices: Sequence[int] = (),
        layers: int = 0,
        pool_rows: int = 0,
    ) -> None:
        lib = _load()
        devs = (ctypes.c_int32 * max(len(devices), 1))(*devices)
        config = _Config(model_dir.encode(), profile.encode(), devs if devices else None, len(devices), max_sessions, max_len, layers, pool_rows)
        handle = ctypes.c_void_p()
        _check(lib.frt_lm_create(ctypes.byref(config), ctypes.byref(handle)))
        self._lib, self._handle = lib, handle
        info = _Info()
        _check(lib.frt_lm_get_info(handle, ctypes.byref(info)))
        self.vocab, self.hidden, self.shares = info.vocab, info.hidden, info.shares
        self.has_draft_head = bool(info.has_draft_head)
        self.embed_dtype = np.float32 if info.embed_is_f32 else np.uint16  # given rows: fp32, or bf16 codes
        self.max_sessions, self.max_len = max_sessions, max_len
        self.model_dir = model_dir
        if layers <= 0:  # the checkpoint's (its text model's) layer count
            import json
            import os

            with open(os.path.join(model_dir, "config.json")) as f:
                c = json.load(f)
            layers = int(c.get("text_config", c).get("num_hidden_layers", 0))
        self.layers = layers

    def close(self) -> None:
        if self._handle:
            self._lib.frt_lm_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def reset(self, session: int) -> None:
        _check(self._lib.frt_lm_reset(self._handle, ctypes.c_int32(session)))

    def length(self, session: int) -> int:
        out = ctypes.c_int64()
        _check(self._lib.frt_lm_length(self._handle, ctypes.c_int32(session), ctypes.byref(out)))
        return out.value

    def free_rows(self) -> int:
        """Rows the attention caches can still take, over all sessions."""
        out = ctypes.c_int64()
        _check(self._lib.frt_lm_free_rows(self._handle, ctypes.byref(out)))
        return out.value

    def resize_pool(self, rows: int) -> None:
        """The attention caches made again for ``rows`` rows over all sessions (every session reset first): an update
        of a long trajectory takes the memory of the rollout's caches for the time it runs."""
        _check(self._lib.frt_lm_resize_pool(self._handle, ctypes.c_int64(rows)))

    def fork(self, source: int, target: int) -> None:
        _check(self._lib.frt_lm_fork(self._handle, ctypes.c_int32(source), ctypes.c_int32(target)))

    def set_draft_list(self, ids: Sequence[int]) -> None:
        a = np.unique(np.asarray(ids, dtype=np.int64))
        _check(self._lib.frt_lm_set_draft_list(self._handle, a.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(a.size)))

    def copy_weights_from(self, other: "Decoder") -> None:
        """Every weight from ``other``, a decoder of the same checkpoint, profile and cut on devices of its own (a share's
        from the same share's, over the link), and the draft list's rows of lm_head again: the weights another decoder's
        optimizer step wrote (a decoder that samples while another trains). Complete on return; neither in a call."""
        _check(self._lib.frt_lm_copy_weights(self._handle, other._handle))

    def set_draft_window(self, rows: int) -> None:
        """The draft head's attention looks at a session's last ``rows`` keys (0: all): drafts only, not what is generated."""
        _check(self._lib.frt_lm_set_draft_window(self._handle, ctypes.c_int64(rows)))

    def set_heads(self, k: int) -> None:
        """The sampler's head: every step then gives each stream, for the tokens it emits, the ``k`` most probable tokens of
        the distribution each was drawn from and their log-probabilities (``head_ids`` / ``head_log_probs``). 0: none."""
        _check(self._lib.frt_lm_set_heads(self._handle, ctypes.c_int32(k)))
        self.heads = int(k)

    def step(self, context: Sequence[Rows], streams: Sequence[Stream], temperature: float = 1.0, stops: Sequence[int] = ()) -> None:
        """One call of the decoder. Every stream's ``tokens`` / ``log_probs`` are what it emitted; its ``next`` and
        ``position`` are advanced, its drafts cleared."""
        rows, keep = self._rows(context)
        native = (_Stream * max(len(streams), 1))()
        for i, s in enumerate(streams):
            if len(s.drafts) > MAX_DRAFTS:
                raise ValueError(f"a stream brings at most {MAX_DRAFTS} drafts")
            native[i].session, native[i].seed, native[i].next, native[i].position = s.session, s.seed, s.next, s.position
            native[i].drafts, native[i].limit = len(s.drafts), s.limit
            for j, d in enumerate(s.drafts):
                native[i].draft[j] = d
        stop = np.ascontiguousarray(stops, dtype=np.int64)
        _check(
            self._lib.frt_lm_step(
                self._handle, rows, ctypes.c_int32(len(context)), native, ctypes.c_int32(len(streams)), ctypes.c_float(temperature),
                stop.ctypes.data_as(ctypes.c_void_p), ctypes.c_int32(stop.size),
            )
        )
        for i, s in enumerate(streams):
            n = native[i].emitted
            s.tokens = [int(native[i].tokens[j]) for j in range(n)]
            s.log_probs = [float(native[i].log_probs[j]) for j in range(n)]
            s.next, s.position, s.drafts = int(native[i].next), int(native[i].position), []
        if getattr(self, "heads", 0):
            total = sum(len(s.tokens) for s in streams)
            ids = np.empty((max(total, 1), self.heads), dtype=np.int32)
            log_probs = np.empty((max(total, 1), self.heads), dtype=np.float32)
            got = ctypes.c_int64()
            _check(self._lib.frt_lm_heads(self._handle, ids.ctypes.data_as(ctypes.c_void_p), log_probs.ctypes.data_as(ctypes.c_void_p),
                                          ctypes.c_int64(total), ctypes.byref(got)))
            if got.value != total:
                raise RuntimeError(f"{got.value} heads for {total} emitted tokens")
            at = 0
            for s in streams:
                s.head_ids, s.head_log_probs = ids[at : at + len(s.tokens)], log_probs[at : at + len(s.tokens)]
                at += len(s.tokens)
        self._last = native  # the streams of this step, as the library advanced them: what propose() is asked about
        self._last_count = len(streams)

    def _rows(self, context: Sequence[Rows]):
        keep = []  # the arrays the C structs point into
        rows = (_Rows * max(len(context), 1))()
        for i, c in enumerate(context):
            ids = np.ascontiguousarray(c.ids, dtype=np.int64)
            pos = np.ascontiguousarray(c.pos, dtype=np.int64)
            if pos.shape != (3, ids.size):
                raise ValueError(f"positions {pos.shape} for {ids.size} rows: [3, rows] expected")
            rows[i].session, rows[i].count = c.session, ids.size
            rows[i].ids, rows[i].pos = ids.ctypes.data, pos.ctypes.data
            keep += [ids, pos]
            if c.embeds is not None:
                embeds = np.ascontiguousarray(c.embeds, dtype=self.embed_dtype)
                at = np.ascontiguousarray(c.embed_at, dtype=np.int32)
                if at.size != ids.size or embeds.ndim != 2 or embeds.shape[1] != self.hidden:
                    raise ValueError("embeds [m, hidden] with embed_at [rows] expected")
                rows[i].embeds, rows[i].embed_at = embeds.ctypes.data, at.ctypes.data
                keep += [embeds, at]
        return rows, keep

    def score(self, context: Sequence[Rows], targets: Sequence[int]) -> np.ndarray:
        """Gives the rows (committed) and returns log p(targets[row] | the row's context) for each, in the rows' order."""
        rows, keep = self._rows(context)
        t = np.ascontiguousarray(targets, dtype=np.int64)
        if t.size != sum(int(c.ids.size if hasattr(c.ids, "size") else len(c.ids)) for c in context):
            raise ValueError("one target per row")
        out = np.empty(t.size, dtype=np.float32)
        _check(self._lib.frt_lm_score(self._handle, rows, ctypes.c_int32(len(context)), t.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p)))
        self._last_count = -1
        return out

    def score_at(self, ids: np.ndarray) -> np.ndarray:
        """After score: the log-probabilities of more tokens of every scored row (ids [rows, k]; -1: none, -inf)."""
        t = np.ascontiguousarray(ids, dtype=np.int64)
        out = np.empty(t.shape, dtype=np.float32)
        _check(self._lib.frt_lm_score_at(self._handle, t.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(t.shape[0]), ctypes.c_int32(t.shape[1]),
                                         out.ctypes.data_as(ctypes.c_void_p)))
        return out

    def propose(self, streams: Sequence[Stream], drafts: int, sampled: bool = True, temperature: float = 1.0) -> None:
        """Drafts for the next step of the streams of the last ``step`` (all of them, in its order), into their
        ``drafts``."""
        if len(streams) != getattr(self, "_last_count", -1):
            raise ValueError("propose() takes the streams of the last step, all of them, in its order")
        if not streams or drafts == 0 or not self.has_draft_head:
            return
        native = self._last
        _check(self._lib.frt_lm_propose(self._handle, native, ctypes.c_int32(len(streams)), ctypes.c_int32(drafts), ctypes.c_int32(int(sampled)), ctypes.c_float(temperature)))
        for i, s in enumerate(streams):
            s.drafts = [int(native[i].draft[j]) for j in range(native[i].drafts)]

    def times(self) -> dict[str, float]:
        q, s, p = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        _check(self._lib.frt_lm_times(self._handle, ctypes.byref(q), ctypes.byref(s), ctypes.byref(p)))
        times = {"queue": q.value, "step": s.value, "propose": p.value}
        if hasattr(self._lib, "frt_lm_graphs"):  # calls captured as graphs, replayed from them, captures given up
            counts = [ctypes.c_int64() for _ in range(3)]
            self._lib.frt_lm_graphs.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_int64)] * 3
            _check(self._lib.frt_lm_graphs(self._handle, *[ctypes.byref(c) for c in counts]))
            times.update(graphs_captured=counts[0].value, graphs_replayed=counts[1].value, graphs_given_up=counts[2].value)
        return times



class Update:
    """An update's forward and backward over a trajectory (native/models/qwen3_5/update.h) on a decoder with the
    fp32_stream profile. The decoder's sessions are the update's to use. stride 0: the stream at every boundary kept
    on the device; k: the input of every k-th layer kept in host memory and each span of k layers computed again."""

    def __init__(self, decoder: Decoder, chunk: int = 256, stride: int = 0, boundary_dir: Optional[str] = None) -> None:
        lib = decoder._lib
        lib.frt_lm_update_destroy.argtypes = [ctypes.c_void_p]
        lib.frt_lm_update_destroy.restype = None
        lib.frt_lm_update_zero.argtypes = [ctypes.c_void_p]
        lib.frt_lm_update_zero.restype = None
        handle = ctypes.c_void_p()
        _check(lib.frt_lm_update_create(decoder._handle, ctypes.c_int64(chunk), ctypes.c_int64(stride), ctypes.byref(handle)))
        self._lib, self._handle, self._decoder = lib, handle, decoder
        self.rows = 0
        self.stride = stride
        self._where = ""
        if boundary_dir:
            self.set_boundary_dir(boundary_dir)

    def set_boundary_dir(self, directory: str) -> None:
        """The kept boundaries in a file of the directory (empty: host memory), for the trajectories that follow."""
        _check(self._lib.frt_lm_update_set_boundary_dir(self._handle, directory.encode()))
        self._where = directory

    def set_stride(self, stride: int) -> None:
        """The stride for the trajectories that follow (a long trajectory's boundaries need a short one)."""
        _check(self._lib.frt_lm_update_set_stride(self._handle, ctypes.c_int64(stride)))
        self.stride = stride

    def close(self) -> None:
        if self._handle:
            self._lib.frt_lm_update_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def forward(self, rows: Rows, targets: Sequence[int], at_ids: Optional[np.ndarray] = None):
        """The trajectory given to its (reset) session and scored: log p(targets[row]) [rows], and with at_ids
        [rows, k] (-1: none) the log-probabilities there too. Returns (log_probs, at_log_probs or None)."""
        native, keep = self._decoder._rows([rows])
        t = np.ascontiguousarray(targets, dtype=np.int64)
        n = int(native[0].count)
        if t.size != n:
            raise ValueError("one target per row")
        out = np.empty(n, dtype=np.float32)
        at, at_out, per_row = None, None, 0
        if at_ids is not None:
            at = np.ascontiguousarray(at_ids, dtype=np.int64)
            if at.ndim != 2 or at.shape[0] != n:
                raise ValueError("at_ids [rows, k] expected")
            per_row, at_out = at.shape[1], np.empty(at.shape, dtype=np.float32)
        _check(self._lib.frt_lm_update_forward(self._handle, native, t.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                                               at.ctypes.data_as(ctypes.c_void_p) if at is not None else None, ctypes.c_int32(per_row),
                                               at_out.ctypes.data_as(ctypes.c_void_p) if at_out is not None else None))
        self.rows = n
        return out, at_out

    def backward(self, dense: np.ndarray, rows: np.ndarray, tokens: np.ndarray, values: np.ndarray, keep: bool = True) -> None:
        """The loss's gradient at a row's logits: dense[row] times the row's distribution, but for the listed
        (row, token) places where it is values[i] (flashrt_train/lm/rl/loss.py makes them)."""
        d = np.ascontiguousarray(dense, dtype=np.float32)
        r = np.ascontiguousarray(rows, dtype=np.int32)
        t = np.ascontiguousarray(tokens, dtype=np.int64)
        v = np.ascontiguousarray(values, dtype=np.float32)
        if d.size != self.rows or not (r.size == t.size == v.size):
            raise ValueError("dense [rows] and places of one length expected")
        _check(self._lib.frt_lm_update_backward(self._handle, d.ctypes.data_as(ctypes.c_void_p), r.ctypes.data_as(ctypes.c_void_p), t.ctypes.data_as(ctypes.c_void_p),
                                                v.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(r.size), ctypes.c_int32(int(keep))))

    def squares(self, reset: bool = True) -> float:
        out = ctypes.c_double()
        _check(self._lib.frt_lm_update_squares(self._handle, ctypes.byref(out), ctypes.c_int32(int(reset))))
        return out.value

    def adjoint(self) -> np.ndarray:
        """The adjoint of the trajectory's input rows after the backward, [rows, hidden] fp32."""
        out = np.empty((self.rows, self._decoder.hidden), dtype=np.float32)
        _check(self._lib.frt_lm_update_adjoint(self._handle, out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(out.size)))
        return out

    def adjoint_rows(self, rows: np.ndarray) -> np.ndarray:
        """The adjoint of the given input rows only (ascending), [len(rows), hidden] fp32: the image rows."""
        r = np.ascontiguousarray(rows, dtype=np.int64)
        out = np.empty((r.size, self._decoder.hidden), dtype=np.float32)
        _check(self._lib.frt_lm_update_adjoint_rows(self._handle, r.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(r.size), out.ctypes.data_as(ctypes.c_void_p)))
        return out

    def gradient(self, share: int, name: str) -> Optional[np.ndarray]:
        count = ctypes.c_int64()
        _check(self._lib.frt_lm_update_gradient(self._handle, ctypes.c_int32(share), name.encode(), None, ctypes.c_int64(0), ctypes.byref(count)))
        if count.value == 0:
            return None
        out = np.empty(count.value, dtype=np.float32)
        _check(self._lib.frt_lm_update_gradient(self._handle, ctypes.c_int32(share), name.encode(), out.ctypes.data_as(ctypes.c_void_p), count, ctypes.byref(count)))
        return out

    def zero(self) -> None:
        self._lib.frt_lm_update_zero(self._handle)

    def set_optimizer(self, optimizer: Optional["Optimizer"]) -> None:
        """The gradients of every backward with keep off go to the optimizer as they are settled (the update's decoder:
        the optimizer's, or one of its replicas)."""
        _check(self._lib.frt_lm_update_set_optimizer(self._handle, optimizer._handle if optimizer is not None else None))
        self._optimizer = optimizer  # kept alive while the update hands gradients to it

    def set_place(self, place: int) -> None:
        """The place in the step's batch of the trajectory whose backward runs next (an ordered optimizer adds the
        gradients in the batch's order)."""
        _check(self._lib.frt_lm_update_set_place(self._handle, ctypes.c_int64(int(place))))


class _OptimizerConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("beta1", "beta2", "eps", "weight_decay", "max_grad_norm")] + [("state_dir", ctypes.c_char_p),
                                                                                                                 ("grad_host_bytes", ctypes.c_int64)]


class _OptimizerResult(ctypes.Structure):
    _fields_ = [("norm", ctypes.c_double), ("coefficient", ctypes.c_float), ("skipped", ctypes.c_int32), ("parameters", ctypes.c_int64),
                ("predicted", ctypes.c_double), ("changed", ctypes.c_int64), ("predicted_tower", ctypes.c_double), ("changed_tower", ctypes.c_int64)]


class Optimizer:
    """The update's optimizer (native/models/qwen3_5/optimizer.h): torch.optim.AdamW's foreach step on fp32 masters of
    the decoder's parameters after the global norm is clipped; a step rewrites the decoder's weights. Defaults: the
    recipe's (verl's actor optimizer as PEAR runs it). state_dir: the masters and the moments in files there (a local
    disk) instead of host memory, for a model whose states do not fit it; the gradients accumulate in host memory, or
    with grad_host_bytes (and state_dir) within that budget there and the others in the state files."""

    def __init__(self, decoder: Decoder, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01,
                 max_grad_norm: float = 1.0, state_dir: Optional[str] = None, grad_host_bytes: int = 0) -> None:
        lib = decoder._lib
        lib.frt_lm_optimizer_destroy.argtypes = [ctypes.c_void_p]
        lib.frt_lm_optimizer_destroy.restype = None
        config = _OptimizerConfig(beta1, beta2, eps, weight_decay, max_grad_norm, state_dir.encode() if state_dir else None, int(grad_host_bytes))
        handle = ctypes.c_void_p()
        _check(lib.frt_lm_optimizer_create(decoder._handle, ctypes.byref(config), ctypes.byref(handle)))
        self._lib, self._handle, self._decoder = lib, handle, decoder

    def close(self) -> None:
        if self._handle:
            self._lib.frt_lm_optimizer_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def step(self, lr: float) -> dict:
        r = _OptimizerResult()
        _check(self._lib.frt_lm_optimizer_step(self._handle, ctypes.c_double(lr), ctypes.byref(r)))
        return {"norm": r.norm, "coefficient": r.coefficient, "skipped": bool(r.skipped), "parameters": r.parameters, "predicted": r.predicted, "changed": r.changed,
                "predicted_tower": r.predicted_tower, "changed_tower": r.changed_tower}

    def save(self, directory: str) -> None:
        _check(self._lib.frt_lm_optimizer_save(self._handle, directory.encode()))

    def set_grad_host_bytes(self, n: int) -> None:
        """The gradients' budget of host memory from the next step on (0: none, all of them there)."""
        _check(self._lib.frt_lm_optimizer_set_grad_host_bytes(self._handle, ctypes.c_int64(int(n))))

    def set_grad_device_bytes(self, share: int, n: int) -> None:
        """A share's device memory for the gradients from the next step on (0: none): a parameter the share alone holds
        may accumulate there (the same bits; read back by the step)."""
        _check(self._lib.frt_lm_optimizer_set_grad_device_bytes(self._handle, ctypes.c_int64(int(share)), ctypes.c_int64(int(n))))

    def grad_device_used(self) -> int:
        """Bytes of the step's gradients (or of the last step's) in device memory, all shares."""
        n = ctypes.c_int64()
        _check(self._lib.frt_lm_optimizer_grad_device_used(self._handle, ctypes.byref(n)))
        return n.value

    def grad_placement(self) -> tuple:
        """(bytes in host memory, bytes in the file) of the step's gradients so far, or of the last step's."""
        host, file = ctypes.c_int64(), ctypes.c_int64()
        _check(self._lib.frt_lm_optimizer_grad_placement(self._handle, ctypes.byref(host), ctypes.byref(file)))
        return host.value, file.value

    def add_vision(self, vision: "Vision") -> None:
        """The image tower's parameters trained too: a step takes the gradients its backward accumulated."""
        _check(self._lib.frt_lm_optimizer_add_vision(self._handle, vision._handle))
        self._vision = vision  # the optimizer holds the tower: kept alive with it

    def add_replica(self, decoder: Decoder, vision: Optional["Vision"] = None) -> None:
        """Another decoder of the same checkpoint and cut on devices of its own, and its tower (when the optimizer
        trains one): every step writes its weights too, and its updates' gradients come here (in the batch's order:
        set_ordered). Before set_ordered and before any gradient."""
        _check(self._lib.frt_lm_optimizer_add_replica(self._handle, decoder._handle, vision._handle if vision is not None else None))
        self._replicas = getattr(self, "_replicas", []) + [(decoder, vision)]  # kept alive with the optimizer

    def set_ordered(self, ordered: bool = True) -> None:
        """The batch's order: gradients carry their trajectory's place (Update.set_place) and are added in that order
        whatever replica gives them, so a step's gradients do not depend on the replicas; the tower's are taken a
        trajectory at a time (take_tower). The gradients stay in host memory. Between steps."""
        _check(self._lib.frt_lm_optimizer_set_ordered(self._handle, ctypes.c_int32(1 if ordered else 0)))

    def abort(self) -> None:
        """A replica failed in the middle of a step: the others stop waiting for their turns; the step is refused."""
        _check(self._lib.frt_lm_optimizer_abort(self._handle))

    def end_place(self, place: int) -> None:
        """The trajectory at `place` is over (its backward and its tower's): a parameter it gave nothing of is passed."""
        _check(self._lib.frt_lm_optimizer_end_place(self._handle, ctypes.c_int64(int(place))))

    def take_tower(self, vision: "Vision", place: int) -> None:
        """A trajectory's tower gradients (after its backward through `vision`, or none) at its place, then the
        tower's gradients cleared."""
        _check(self._lib.frt_lm_optimizer_take_tower(self._handle, vision._handle, ctypes.c_int64(int(place))))


class _VisionInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("patch", "temporal", "merge", "channels", "out_hidden")]


class Vision:
    """The family's image tower (native/models/qwen3_5/vision.h) on one device: images in the family's processor
    layout to the rows a decoder takes in place of its image tokens' embeddings. ``helpers``: devices whose own copies
    of the tower share its encodes' images and its backwards' groups of images (the same bits as the tower alone)."""

    def __init__(self, model_dir: str, device: int = 0, helpers: Sequence[int] = ()) -> None:
        lib = _load()
        lib.frt_lm_vision_destroy.argtypes = [ctypes.c_void_p]
        lib.frt_lm_vision_destroy.restype = None
        handle = ctypes.c_void_p()
        _check(lib.frt_lm_vision_create(model_dir.encode(), ctypes.c_int32(device), ctypes.byref(handle)))
        self._lib, self._handle = lib, handle
        info = _VisionInfo()
        _check(lib.frt_lm_vision_get_info(handle, ctypes.byref(info)))
        self.patch, self.temporal, self.merge, self.channels, self.hidden = info.patch, info.temporal, info.merge, info.channels, info.out_hidden
        self.inputs = self.channels * self.temporal * self.patch * self.patch
        if helpers:
            devices = np.ascontiguousarray(list(helpers), dtype=np.int32)
            _check(lib.frt_lm_vision_set_helpers(handle, devices.ctypes.data_as(ctypes.c_void_p), ctypes.c_int32(len(devices))))

    def close(self) -> None:
        if self._handle:
            self._lib.frt_lm_vision_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def copy_parameters_from(self, other: "Vision") -> None:
        """Every parameter from ``other``, a tower of the same checkpoint (on another device or this one)."""
        _check(self._lib.frt_lm_vision_copy_parameters(self._handle, other._handle))

    def encode(self, pixels: np.ndarray, grid_thw: np.ndarray) -> np.ndarray:
        """pixels fp32 [patches, inputs], grid_thw [images, 3] = (1, h, w) in patches -> fp32 [rows, hidden]."""
        px = np.ascontiguousarray(pixels, dtype=np.float32)
        grid = np.ascontiguousarray(grid_thw, dtype=np.int64).reshape(-1, 3)
        patches = int((grid[:, 1] * grid[:, 2]).sum())
        if px.shape != (patches, self.inputs):
            raise ValueError(f"pixels {px.shape} for grids of {patches} patches of {self.inputs} values")
        out = np.empty((patches // (self.merge * self.merge), self.hidden), dtype=np.float32)
        _check(self._lib.frt_lm_vision_encode(self._handle, px.ctypes.data_as(ctypes.c_void_p), grid.ctypes.data_as(ctypes.c_void_p), ctypes.c_int32(len(grid)),
                                              out.ctypes.data_as(ctypes.c_void_p)))
        return out

    def backward(self, pixels: np.ndarray, grid_thw: np.ndarray, d_out: np.ndarray) -> None:
        """encode's backward for the same images: d_out [rows, hidden] fp32 the adjoint of its rows; the tower's
        gradients are added to (on its device)."""
        px = np.ascontiguousarray(pixels, dtype=np.float32)
        grid = np.ascontiguousarray(grid_thw, dtype=np.int64).reshape(-1, 3)
        patches = int((grid[:, 1] * grid[:, 2]).sum())
        d = np.ascontiguousarray(d_out, dtype=np.float32)
        if px.shape != (patches, self.inputs) or d.shape != (patches // (self.merge * self.merge), self.hidden):
            raise ValueError("pixels [patches, inputs] and d_out [rows, hidden] of the grids expected")
        _check(self._lib.frt_lm_vision_backward(self._handle, px.ctypes.data_as(ctypes.c_void_p), grid.ctypes.data_as(ctypes.c_void_p), ctypes.c_int32(len(grid)),
                                                d.ctypes.data_as(ctypes.c_void_p)))

    def zero(self) -> None:
        self._lib.frt_lm_vision_zero.argtypes = [ctypes.c_void_p]
        self._lib.frt_lm_vision_zero.restype = None
        self._lib.frt_lm_vision_zero(self._handle)

    def gradient(self, name: str) -> Optional[np.ndarray]:
        count = ctypes.c_int64()
        _check(self._lib.frt_lm_vision_gradient(self._handle, name.encode(), None, ctypes.c_int64(0), ctypes.byref(count)))
        if count.value == 0:
            return None
        out = np.empty(count.value, dtype=np.float32)
        _check(self._lib.frt_lm_vision_gradient(self._handle, name.encode(), out.ctypes.data_as(ctypes.c_void_p), count, ctypes.byref(count)))
        return out
