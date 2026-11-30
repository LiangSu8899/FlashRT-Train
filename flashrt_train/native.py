"""ctypes binding of the native trainer (native/api/flashrt_train.h).

The shared library is found through ``FRT_TRAIN_LIB`` (a path to libflashrt_train.so) or next to this package. Inputs
are framework tensors on the device: anything with ``data_ptr()`` (PyTorch) or ``__cuda_array_interface__`` (CuPy,
JAX via dlpack) works; masks and times are host arrays. The trainer synchronizes the device after every step unless a
stream is given, so the host's tensors may be reused as soon as the call returns.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

ABI_VERSION = 22
BF16, F32, I64 = 0, 1, 2
_DTYPE_NAMES = {BF16: "bf16", F32: "f32", I64: "i64"}


class _Config(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("profile", ctypes.c_char_p),
        ("objective", ctypes.c_char_p),
        ("adamw", ctypes.c_char_p),
        ("text_tokens", ctypes.c_int64),
        ("suffix_len", ctypes.c_int64),
        ("beta1", ctypes.c_double),
        ("beta2", ctypes.c_double),
        ("eps", ctypes.c_double),
        ("weight_decay", ctypes.c_double),
        ("max_grad_norm", ctypes.c_double),
        ("arena_bytes", ctypes.c_size_t),
        ("arena_margin_bytes", ctypes.c_size_t),
        ("activation_budget", ctypes.c_size_t),
        ("dynamic_text", ctypes.c_int),
        ("text_bucket", ctypes.c_int64),
        ("optimizer", ctypes.c_int),
        ("device", ctypes.c_int),
        ("shard_optimizer", ctypes.c_int),
        ("gemm_algo", ctypes.c_char_p),
        ("mlp_gate_up", ctypes.c_char_p),
        ("key_pitch", ctypes.c_char_p),
        ("soft_prompt_tokens", ctypes.c_int64),
        ("image_frames", ctypes.c_int64),
        ("mem_attention_every", ctypes.c_int64),
        ("mem_drop_after", ctypes.c_int64),
        ("attention_logits", ctypes.c_char_p),
        ("frozen", ctypes.c_char_p),
        ("adapter", ctypes.c_char_p),
        ("gemm_reference_width", ctypes.c_int64),
        ("cameras", ctypes.c_int64),
    ]


class _Inputs(ctypes.Structure):
    _fields_ = [
        ("batch", ctypes.c_int64),
        ("images", ctypes.c_void_p * 3),
        ("lang_tokens", ctypes.c_void_p),
        ("lang_masks", ctypes.c_void_p),
        ("actions", ctypes.c_void_p),
        ("actions_dtype", ctypes.c_int),
        ("noise", ctypes.c_void_p),
        ("time", ctypes.c_void_p),
        ("loss_mask", ctypes.c_void_p),
        ("loss_mask_dtype", ctypes.c_int),
        ("dataset_id", ctypes.c_void_p),
        ("image_masks", ctypes.c_void_p),
    ]


class _Result(ctypes.Structure):
    _fields_ = [
        ("loss_mean", ctypes.c_double),
        ("grad_total_norm", ctypes.c_float),
        ("clip_coefficient", ctypes.c_float),
        ("optimizer_steps", ctypes.c_int64),
    ]


class _ParamInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("dtype", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("shape", ctypes.c_int64 * 8),
        ("numel", ctypes.c_int64),
        ("data", ctypes.c_void_p),
        ("grad", ctypes.c_void_p),
        ("exp_avg", ctypes.c_void_p),
        ("exp_avg_sq", ctypes.c_void_p),
        ("state_dtype", ctypes.c_int),
        ("master", ctypes.c_void_p),
    ]


class _Observation(ctypes.Structure):
    _fields_ = [
        ("batch", ctypes.c_int64),
        ("images", ctypes.c_void_p * 3),
        ("lang_tokens", ctypes.c_void_p),
        ("lang_masks", ctypes.c_void_p),
        ("image_masks", ctypes.c_void_p),
    ]


def _find_library() -> str:
    env = os.environ.get("FRT_TRAIN_LIB")
    candidates = [env] if env else []
    here = pathlib.Path(__file__).resolve().parent
    candidates += [str(here / "libflashrt_train.so"), str(here.parent / "build" / "libflashrt_train.so")]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("libflashrt_train.so not found: set FRT_TRAIN_LIB to the built library")


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(_find_library())
    lib.frt_abi_version.restype = ctypes.c_int
    lib.frt_last_error.restype = ctypes.c_char_p
    lib.frt_trainer_config_default.argtypes = [ctypes.POINTER(_Config)]
    lib.frt_trainer_create.argtypes = [ctypes.POINTER(_Config), ctypes.POINTER(ctypes.c_void_p)]
    lib.frt_trainer_destroy.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_trainer_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Inputs), ctypes.c_double, ctypes.POINTER(_Result)]
    lib.frt_trainer_forward_backward.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Inputs), ctypes.POINTER(_Result)]
    lib.frt_trainer_optimizer_step.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(_Result)]
    lib.frt_trainer_set_gradient_accumulation.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.frt_trainer_zero_gradients.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_state_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    lib.frt_trainer_state_bytes.restype = ctypes.c_size_t
    lib.frt_trainer_state_range.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    for name in ("frt_trainer_read_state", "frt_trainer_write_state"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    for name in ("frt_trainer_read_param_bytes", "frt_trainer_write_param_bytes"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    lib.frt_trainer_reset_optimizer_state.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_comm_rank.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_comm_rank.restype = ctypes.c_int
    lib.frt_trainer_optimizer_steps.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_optimizer_steps.restype = ctypes.c_int64
    lib.frt_trainer_set_optimizer_steps.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.frt_profile_enabled.restype = ctypes.c_int
    lib.frt_profile_reset.restype = None
    lib.frt_profile_report.argtypes = [ctypes.c_double]
    lib.frt_profile_report.restype = None
    lib.frt_trainer_unproduced_gradients.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_unproduced_gradients.restype = ctypes.c_char_p
    lib.frt_trainer_param_count.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_param_count.restype = ctypes.c_int64
    lib.frt_trainer_param_info.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(_ParamInfo)]
    lib.frt_trainer_param_index.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.frt_trainer_param_index.restype = ctypes.c_int64
    lib.frt_trainer_read_param.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t]
    lib.frt_trainer_write_param.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t]
    lib.frt_trainer_read_grad.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t]
    lib.frt_policy_prefix.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Observation)]
    lib.frt_policy_prefix_given.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_velocity.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_release.argtypes = [ctypes.c_void_p]
    lib.frt_policy_set_graph.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.frt_policy_sample_schedule.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 8
    lib.frt_policy_prefix_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_feature_dim.argtypes = [ctypes.c_void_p]
    lib.frt_policy_feature_dim.restype = ctypes.c_int64
    lib.frt_policy_record_bytes.argtypes = [ctypes.c_void_p]
    lib.frt_policy_record_bytes.restype = ctypes.c_int64
    lib.frt_policy_export_prefix.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_import_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lib.frt_policy_import_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_forward_kept.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.frt_policy_forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Inputs), ctypes.c_void_p]
    lib.frt_policy_backward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Result)]
    lib.frt_trainer_prefix_len.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_prefix_len.restype = ctypes.c_int64
    lib.frt_trainer_synchronize.argtypes = [ctypes.c_void_p]
    lib.frt_comm_unique_id_size.restype = ctypes.c_size_t
    lib.frt_comm_unique_id.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_set_comm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.frt_trainer_comm_world.argtypes = [ctypes.c_void_p]
    lib.frt_trainer_comm_world.restype = ctypes.c_int
    vp, i64, u64, f32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
    lib.frt_device_alloc.argtypes = [vp, u64, ctypes.POINTER(vp)]
    lib.frt_device_free.argtypes = [vp, vp]
    lib.frt_host_alloc.argtypes = [u64, ctypes.POINTER(vp)]
    lib.frt_host_free.argtypes = [vp]
    lib.frt_device_memory.argtypes = [vp, ctypes.POINTER(u64), ctypes.POINTER(u64)]
    lib.frt_copy.argtypes = [vp, vp, vp, u64]
    lib.frt_trainer_arena.argtypes = [vp, ctypes.POINTER(u64), ctypes.POINTER(u64)]
    lib.frt_zero.argtypes = [vp, vp, u64]
    lib.frt_gather_rows.argtypes = [vp, vp, vp, vp, i64, u64]
    lib.frt_gather_rows_split.argtypes = [vp, vp, vp, vp, i64, vp, i64, u64]
    lib.frt_scatter_rows.argtypes = [vp, vp, vp, vp, i64, u64]
    lib.frt_images_to_model.argtypes = [vp, vp, vp, i64, i64, i64]
    lib.frt_flow_log_prob.argtypes = [vp, vp, vp, vp, vp, vp, i64, i64, i64, vp, vp]
    lib.frt_flow_ppo_backward.argtypes = [vp] + [vp] * 8 + [i64, i64, i64, f32, f32, vp, vp]
    lib.frt_value_head_create.argtypes = [vp, i64, ctypes.POINTER(i64), ctypes.c_int, vp] + [ctypes.c_double] * 5 + [ctypes.POINTER(vp)]
    lib.frt_value_head_destroy.argtypes = [vp]
    lib.frt_value_head_destroy.restype = None
    lib.frt_value_head_values.argtypes = [vp, vp, vp, i64, vp]
    lib.frt_value_head_backward.argtypes = [vp, vp, vp, vp, vp, vp, i64, f32, f32, f32, vp]
    lib.frt_value_head_zero_gradients.argtypes = [vp]
    lib.frt_value_head_step.argtypes = [vp, ctypes.c_double, ctypes.POINTER(f32)]
    lib.frt_value_head_tensors.argtypes = [vp]
    lib.frt_value_head_tensors.restype = i64
    lib.frt_value_head_tensor_floats.argtypes = [vp, i64]
    lib.frt_value_head_tensor_floats.restype = i64
    lib.frt_value_head_read.argtypes = [vp, ctypes.c_int, i64, vp]
    lib.frt_value_head_write.argtypes = [vp, ctypes.c_int, i64, vp]
    lib.frt_value_head_steps.argtypes = [vp]
    lib.frt_value_head_steps.restype = i64
    lib.frt_value_head_set_steps.argtypes = [vp, i64]
    if lib.frt_abi_version() != ABI_VERSION:
        raise RuntimeError(f"libflashrt_train ABI {lib.frt_abi_version()} does not match the binding's {ABI_VERSION}")
    _lib = lib
    return lib


def _device_ptr(t: Any) -> int:
    """Device address of a framework tensor (PyTorch data_ptr, or the CUDA array interface)."""
    if hasattr(t, "data_ptr"):
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError("tensors must be contiguous")
        if hasattr(t, "is_cuda") and not t.is_cuda:
            raise ValueError("tensors must live on the device")
        return int(t.data_ptr())
    iface = getattr(t, "__cuda_array_interface__", None)
    if iface is not None:
        return int(iface["data"][0])
    raise TypeError(f"not a device tensor: {type(t)}")


def _bytes_ptr(t: Any) -> tuple[int, int]:
    """Address and size in bytes of a contiguous buffer in device or host memory: a torch tensor on either, a numpy
    array, or anything with the CUDA array interface."""
    if hasattr(t, "data_ptr"):
        if not t.is_contiguous():
            raise ValueError("tensors must be contiguous")
        return int(t.data_ptr()), int(t.numel() * t.element_size())
    if isinstance(t, np.ndarray):
        if not t.flags["C_CONTIGUOUS"]:
            raise ValueError("arrays must be contiguous")
        return int(t.ctypes.data), int(t.nbytes)
    iface = getattr(t, "__cuda_array_interface__", None)
    if iface is not None:
        return int(iface["data"][0]), int(np.prod(iface["shape"], dtype=np.int64)) * np.dtype(iface["typestr"]).itemsize
    raise TypeError(f"not a device or host buffer: {type(t)}")


def _any_ptr(t: Any) -> int:
    """Address of a buffer in device or host memory, or of a raw address given as an int."""
    return int(t) if isinstance(t, int) else _bytes_ptr(t)[0]


def _opt_ptr(t: Any):
    return ctypes.c_void_p(_any_ptr(t)) if t is not None else None


def _host_array(a: Any, dtype) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a, dtype=dtype))


def profile_enabled() -> bool:
    """Whether the engine's synchronized profile is on (FRT_TRAIN_SYNC_PROFILE set before the library was loaded)."""
    return bool(_load().frt_profile_enabled())


def profile_reset() -> None:
    _load().frt_profile_reset()


def profile_report(per: float = 1.0) -> None:
    """Prints the engine's ranges and leaf operations since the last reset to stdout, every figure divided by `per`."""
    sys.stdout.flush()
    _load().frt_profile_report(float(per))


def comm_unique_id() -> bytes:
    """A new communicator id for a data-parallel group (rank 0 makes it and hands it to every rank)."""
    lib = _load()
    n = int(lib.frt_comm_unique_id_size())
    if n == 0:
        raise RuntimeError("this libflashrt_train has no NCCL")
    buf = ctypes.create_string_buffer(n)
    if lib.frt_comm_unique_id(buf) != 0:
        raise RuntimeError(lib.frt_last_error().decode(errors="replace"))
    return buf.raw


@dataclass
class ParamInfo:
    index: int
    name: str
    dtype: str
    shape: tuple
    data: int
    grad: int | None
    exp_avg: int | None
    exp_avg_sq: int | None
    state_dtype: str = "bf16"
    master: int | None = None

    @property
    def nbytes(self) -> int:
        n = int(np.prod(self.shape)) if self.shape else 1
        return n * {"bf16": 2, "f32": 4, "i64": 8}[self.dtype]


@dataclass
class StepResult:
    loss_mean: float
    grad_total_norm: float
    clip_coefficient: float
    optimizer_steps: int


class Trainer:
    """One native training step of a model: forward, backward, clip and AdamW on the trainer's own parameters.

    The trainer lives on one CUDA device (`device`, default the current one); input tensors must be on that device.
    """

    def __init__(self, model_path: str, *, profile: str = "openpi_bf16", objective: str = "flow_matching", adamw: str = "foreach",
                 text_tokens: int | None = None, suffix_len: int | None = None, beta1: float | None = None, beta2: float | None = None,
                 eps: float | None = None, weight_decay: float | None = None, max_grad_norm: float | None = None,
                 arena_bytes: int = 0, arena_margin_bytes: int = 0, activation_budget: int | None = None, dynamic_text: bool = False,
                 text_bucket: int = 1, optimizer: bool = True, device: int = -1, shard_optimizer: bool = True,
                 gemm_algo: str | None = None, mlp_gate_up: str | None = None, key_pitch: str | None = None, soft_prompt_tokens: int = 0,
                 image_frames: int = 1, mem_attention_every: int = 4, mem_drop_after: int = 0,
                 attention_logits: str | None = None, frozen: Sequence[str] | None = None, adapter: str | None = None,
                 gemm_reference_width: int | None = None, cameras: int = 3):
        """gemm_algo ("heuristic" | "autotune" | "invariant": one algorithm per operator whatever the row count, so a
        sample's result does not depend on its batch; rollouts and on-policy updates then share their bits;
        gemm_reference_width is the width, in samples, whose algorithms every width then runs: 8 unless given, 0 for one
        fixed row count per operator), mlp_gate_up ("fused" | "split"), key_pitch ("aligned" | "packed") and
        attention_logits ("bf16" | "fp32": the joint attention's scores rounded to bf16 before the softmax as in the host's
        eager attention, or kept in fp32 as in its fused SDPA kernels) are Tier-2 choices (docs/EQUIVALENCE.md); None leaves
        them to the FRT_TRAIN_* environment variables, else the defaults.

        Partial-parameter forms: `frozen` lists name fragments of the parameters the host does not train (its
        requires_grad=False sets, e.g. ["vision_tower"] or ["paligemma."]); `adapter` is a PEFT LoRA adapter directory,
        whose low-rank pairs become the trainable parameters over a frozen base model. Frozen parameters get no gradient
        and no optimizer state, and the backward leaves out what only they would need."""
        lib = _load()
        c = _Config()
        lib.frt_trainer_config_default(ctypes.byref(c))
        self._strings = [s.encode() for s in (model_path, profile, objective, adamw)]  # keep the bytes alive
        c.model_path, c.profile, c.objective, c.adamw = self._strings
        if isinstance(frozen, str):
            raise TypeError(f"frozen: a sequence of name fragments, not the string {frozen!r}")
        frozen_list = ",".join(frozen) if frozen else None
        for field, value in (("gemm_algo", gemm_algo), ("mlp_gate_up", mlp_gate_up), ("key_pitch", key_pitch),
                             ("attention_logits", attention_logits), ("frozen", frozen_list), ("adapter", adapter)):
            if value is not None:
                self._strings.append(value.encode())
                setattr(c, field, self._strings[-1])
        if gemm_reference_width is not None:
            c.gemm_reference_width = int(gemm_reference_width)
        c.cameras = int(cameras)  # the camera slots the model runs (the first of three); the others are not computed
        self.cameras = int(cameras)
        c.soft_prompt_tokens = int(soft_prompt_tokens)  # learned prompt tokens after the text (0: none); steps then need dataset_id
        # image history (MEM): frames per camera (images [B, frames, 3, 224, 224], oldest to current), the host's
        # image_history_length / mem_st_attn_every / mem_drop_past_after (0: two thirds of the tower)
        c.image_frames, c.mem_attention_every, c.mem_drop_after = int(image_frames), int(mem_attention_every), int(mem_drop_after)
        self.image_frames = int(image_frames)
        if text_tokens is not None:
            c.text_tokens = text_tokens
        if suffix_len is not None:
            c.suffix_len = suffix_len
        for field, value in (("beta1", beta1), ("beta2", beta2), ("eps", eps), ("weight_decay", weight_decay), ("max_grad_norm", max_grad_norm)):
            if value is not None:
                setattr(c, field, value)
        c.arena_bytes = arena_bytes
        c.arena_margin_bytes = arena_margin_bytes
        if activation_budget is not None:  # None: automatic; -1: keep everything; 0: recompute all; else bytes
            c.activation_budget = ctypes.c_size_t(activation_budget if activation_budget >= 0 else -1).value
        c.dynamic_text = int(dynamic_text)
        c.text_bucket = text_bucket
        c.optimizer = int(optimizer)
        c.device = int(device)  # CUDA ordinal; -1 = the current device
        c.shard_optimizer = int(shard_optimizer)
        handle = ctypes.c_void_p()
        self._check(lib.frt_trainer_create(ctypes.byref(c), ctypes.byref(handle)))
        self._lib = lib
        self._h = handle
        self.text_tokens = int(c.text_tokens)
        self.suffix_len = int(c.suffix_len)
        self.has_optimizer = bool(optimizer)

    def _check(self, code: int) -> None:
        if code != 0:
            raise RuntimeError(_load().frt_last_error().decode(errors="replace"))

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.frt_trainer_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def set_stream(self, cuda_stream: int | None) -> None:
        """Run on this CUDA stream (e.g. torch.cuda.current_stream().cuda_stream); None restores the trainer's own."""
        self._check(self._lib.frt_trainer_set_stream(self._h, ctypes.c_void_p(cuda_stream) if cuda_stream else None))

    def _image_masks(self, image_masks: Any | None, batch: int):
        """Host uint8 [batch, cameras] (1 = the camera is present), or None for all present."""
        if image_masks is None:
            return None
        m = _host_array(image_masks, np.uint8)
        if m.shape != (batch, self.cameras):
            raise ValueError(f"image_masks must be [batch, {self.cameras}], got {m.shape}")
        return m

    def _inputs(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, actions: Any, actions_dtype: str, noise: Any,
                time: Any | None, loss_mask: Any | None = None, dataset_id: Any | None = None, image_masks: Any | None = None):
        if len(images) != self.cameras:
            raise ValueError(f"{self.cameras} camera images are required")
        batch = int(getattr(images[0], "shape")[0])
        inp = _Inputs()
        inp.batch = batch
        expected = (batch, 3, 224, 224) if self.image_frames == 1 else (batch, self.image_frames, 3, 224, 224)
        for i in range(self.cameras):
            shape = tuple(int(d) for d in getattr(images[i], "shape"))
            if shape != expected and not (self.image_frames == 1 and shape == (batch, 1, 3, 224, 224)):
                raise ValueError(f"images[{i}] must be {expected} (bf16, [-1, 1]), got {shape}")
            inp.images[i] = _device_ptr(images[i])
        inp.lang_tokens = _device_ptr(lang_tokens)
        masks = _host_array(lang_masks, np.uint8)
        if masks.shape != (batch, self.text_tokens):
            raise ValueError(f"lang_masks must be [batch, {self.text_tokens}], got {masks.shape}")
        inp.lang_masks = masks.ctypes.data
        inp.actions = _device_ptr(actions)
        if actions_dtype not in ("bf16", "f32"):
            raise ValueError("actions_dtype must be 'bf16' or 'f32'")
        inp.actions_dtype = BF16 if actions_dtype == "bf16" else F32
        inp.noise = _device_ptr(noise)
        times = None
        if time is not None:
            times = _host_array(time, np.float32)
            if times.shape != (batch,):
                raise ValueError("time must be [batch]")
            inp.time = times.ctypes.data
        if loss_mask is not None:  # per-element loss weights (the host's padding mask), bf16 or f32 on the device
            dtype = str(getattr(loss_mask, "dtype", ""))
            if "bfloat16" in dtype:
                inp.loss_mask_dtype = BF16
            elif "float32" in dtype:
                inp.loss_mask_dtype = F32
            else:
                raise ValueError(f"loss_mask must be bfloat16 or float32, got {dtype}")
            inp.loss_mask = _device_ptr(loss_mask)
        ids = None
        if dataset_id is not None:  # host int64 [batch]: the sample's soft prompt rows
            ids = _host_array(dataset_id, np.int64)
            if ids.shape != (batch,):
                raise ValueError("dataset_id must be [batch]")
            inp.dataset_id = ids.ctypes.data
        cams = self._image_masks(image_masks, batch)
        if cams is not None:
            inp.image_masks = cams.ctypes.data
        return inp, (masks, times, ids, cams)  # the arrays must outlive the call

    def step(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, actions: Any, noise: Any, *, lr: float,
             actions_dtype: str = "bf16", time: Any | None = None, loss_mask: Any | None = None, dataset_id: Any | None = None,
             image_masks: Any | None = None) -> StepResult:
        """Forward, backward, clip and AdamW at `lr`. Gradients stay in the trainer (ParamInfo.grad). `loss_mask`: per-element
        loss weights [batch, suffix_len, action_dim] (the host's padding mask), else every element weighs 1. `dataset_id`: host
        int64 [batch], required with a soft prompt. `image_masks`: host [batch, cameras], 0 where a camera is absent (the host's
        image_masks: its tokens are padding); None: all present."""
        inp, keep = self._inputs(images, lang_tokens, lang_masks, actions, actions_dtype, noise, time, loss_mask, dataset_id, image_masks)
        r = _Result()
        self._check(self._lib.frt_trainer_step(self._h, ctypes.byref(inp), float(lr), ctypes.byref(r)))
        del keep
        return StepResult(r.loss_mean, r.grad_total_norm, r.clip_coefficient, r.optimizer_steps)

    def forward_backward(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, actions: Any, noise: Any, *,
                         actions_dtype: str = "bf16", time: Any | None = None, loss_mask: Any | None = None,
                         dataset_id: Any | None = None, image_masks: Any | None = None) -> StepResult:
        inp, keep = self._inputs(images, lang_tokens, lang_masks, actions, actions_dtype, noise, time, loss_mask, dataset_id, image_masks)
        r = _Result()
        self._check(self._lib.frt_trainer_forward_backward(self._h, ctypes.byref(inp), ctypes.byref(r)))
        del keep
        return StepResult(r.loss_mean, r.grad_total_norm, r.clip_coefficient, r.optimizer_steps)

    def set_gradient_accumulation(self, on: bool = True) -> None:
        """While on, every backward adds its gradients to a running sum (the host's `.grad +=`), which the optimizer
        step and read_grad then use; zero_gradients() starts a new sum. The loss scale is the host's. In a group
        (`set_comm`) each rank sums its own backwards, any number of them, and `optimizer_step`, called on every rank,
        reduces the sums once (each divided by the world size, then summed); zero_gradients() before the next backward."""
        self._check(self._lib.frt_trainer_set_gradient_accumulation(self._h, int(bool(on))))

    def zero_gradients(self) -> None:
        self._check(self._lib.frt_trainer_zero_gradients(self._h))

    def optimizer_step(self, lr: float) -> StepResult:
        r = _Result()
        self._check(self._lib.frt_trainer_optimizer_step(self._h, float(lr), ctypes.byref(r)))
        return StepResult(r.loss_mean, r.grad_total_norm, r.clip_coefficient, r.optimizer_steps)

    # ---- the policy: rollouts and on-policy updates on one arithmetic ----
    def _observation(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, image_masks: Any | None = None):
        if len(images) != self.cameras:
            raise ValueError(f"{self.cameras} camera images are required")
        batch = int(getattr(images[0], "shape")[0])
        obs = _Observation()
        obs.batch = batch
        for i in range(self.cameras):
            shape = tuple(int(d) for d in getattr(images[i], "shape"))
            if shape not in ((batch, 3, 224, 224), (batch, 1, 3, 224, 224)):
                raise ValueError(f"images[{i}] must be [{batch}, 3, 224, 224] (bf16, [-1, 1]), got {shape}")
            obs.images[i] = _device_ptr(images[i])
        obs.lang_tokens = _device_ptr(lang_tokens)
        masks = _host_array(lang_masks, np.uint8)
        if masks.shape != (batch, self.text_tokens):
            raise ValueError(f"lang_masks must be [batch, {self.text_tokens}], got {masks.shape}")
        obs.lang_masks = masks.ctypes.data
        cams = self._image_masks(image_masks, batch)
        if cams is not None:
            obs.image_masks = cams.ctypes.data
        return obs, (masks, cams), batch

    def policy_prefix(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, image_masks: Any | None = None) -> int:
        """An observation's prefix through the vision tower and the language model, once; every layer's keys and values
        stay in the trainer for `policy_velocity` / `policy_sample` until the next prefix or `policy_release`. Returns the
        batch. `image_masks`: host [batch, cameras], 0 where a camera is absent (pass any image for it)."""
        obs, masks, batch = self._observation(images, lang_tokens, lang_masks, image_masks)
        self._check(self._lib.frt_policy_prefix(self._h, ctypes.byref(obs)))
        del masks
        self._policy_batch = batch
        return batch

    def policy_prefix_given(self, batch: int, keys: Any, values: Any, layer_stride: int, hidden: Any, lang_masks: Any,
                            image_masks: Any | None = None, *, hidden_rows: int | None = None) -> int:
        """The kept prefix from what another engine computed on this layout (an inference engine computing this
        schedule's arithmetic), in place of `policy_prefix`: `keys` / `values` device bf16, layer l at
        `layer_stride` bytes from the first, [batch, prefix + suffix, 256] each in the model's column order (the
        prefix rows are read); `hidden` device bf16 [batch, hidden_rows, 2048], the last layer's input on the
        prefix's first `hidden_rows` rows (default: every prefix row; every real token among them), the feature's mean;
        `lang_masks` host [batch, text_tokens], `image_masks` host [batch, cameras] or None. The tables of the masks are
        built here, as `policy_prefix` builds them. Returns the batch."""
        lang = np.ascontiguousarray(_host_array(lang_masks, np.uint8))
        cams = None if image_masks is None else np.ascontiguousarray(_host_array(image_masks, np.uint8))
        self._check(self._lib.frt_policy_prefix_given(self._h, int(batch), ctypes.c_void_p(_any_ptr(keys)), ctypes.c_void_p(_any_ptr(values)),
                                                      int(layer_stride), ctypes.c_void_p(_any_ptr(hidden)),
                                                      int(self.prefix_len() if hidden_rows is None else hidden_rows), lang.ctypes.data,
                                                      None if cams is None else cams.ctypes.data))
        self._policy_batch = int(batch)
        return int(batch)

    def policy_velocity(self, x: Any, time: Any, out: Any) -> Any:
        """out (device f32 [batch, suffix_len, action_dim]) = the velocity at x (device f32, the same shape) and the
        per-sample times (host [batch]), against the kept prefix."""
        times = _host_array(time, np.float32)
        if times.shape != (getattr(self, "_policy_batch", 0),):
            raise ValueError("time must be [batch]")
        self._check(self._lib.frt_policy_velocity(self._h, ctypes.c_void_p(_device_ptr(x)), times.ctypes.data, ctypes.c_void_p(_device_ptr(out))))
        return out

    def policy_sample(self, noise: Any, actions: Any, *, steps: int = 10, sigma: Any | None = None, step_noise: Any | None = None,
                      trace_x: Any | None = None, trace_v: Any | None = None) -> Any:
        """A rollout from `noise`: `steps` Euler steps from t = 1 to 0 into `actions` (device f32
        [batch, suffix_len, action_dim]; may be `noise` itself). With `sigma` (host [steps]) and `step_noise` (device f32
        [steps, batch, suffix_len, action_dim]) every step is the flow-SDE transition x + dt v + sigma eps. `trace_x` /
        `trace_v` (device f32 [steps, batch, suffix_len, action_dim]) receive every step's input and velocity."""
        sig = None
        if (sigma is None) != (step_noise is None):
            raise ValueError("sigma and step_noise come together")
        if sigma is not None:
            sig = _host_array(sigma, np.float32)
            if sig.shape != (int(steps),):
                raise ValueError("sigma must be [steps]")

        def ptr(t):
            return ctypes.c_void_p(_device_ptr(t)) if t is not None else None

        self._check(self._lib.frt_policy_sample(self._h, ptr(noise), int(steps), sig.ctypes.data if sig is not None else None, ptr(step_noise),
                                                ptr(actions), ptr(trace_x), ptr(trace_v)))
        return actions

    def policy_sample_schedule(self, noise: Any, actions: Any, *, times: Any, a: Any, b: Any, sigma: Any | None = None,
                               step_noise: Any | None = None, trace_x: Any | None = None, trace_v: Any | None = None) -> Any:
        """A rollout on the host's schedule: step s evaluates v at (x, times[s]) and sets x <- (a[s] x + b[s] v) +
        sigma[s] step_noise[s], each product and sum rounded on its own in fp32 (a * x + b * v in fp32 on the host is the
        mean's bits). times, a, b: host [steps]; sigma (host [steps]) and step_noise (device f32 [steps, batch, suffix_len,
        action_dim]) together or not at all. The flow-SDE transitions of on-policy methods have this form."""
        ts, aa, bb = (_host_array(t, np.float32) for t in (times, a, b))
        steps = int(ts.shape[0])
        if ts.ndim != 1 or aa.shape != (steps,) or bb.shape != (steps,):
            raise ValueError("times, a and b must be [steps]")
        if (sigma is None) != (step_noise is None):
            raise ValueError("sigma and step_noise come together")
        sig = None
        if sigma is not None:
            sig = _host_array(sigma, np.float32)
            if sig.shape != (steps,):
                raise ValueError("sigma must be [steps]")

        def ptr(t):
            return ctypes.c_void_p(_device_ptr(t)) if t is not None else None

        self._check(self._lib.frt_policy_sample_schedule(self._h, ptr(noise), steps, ts.ctypes.data, aa.ctypes.data, bb.ctypes.data,
                                                         sig.ctypes.data if sig is not None else None, ptr(step_noise), ptr(actions),
                                                         ptr(trace_x), ptr(trace_v)))
        return actions

    def policy_feature_dim(self) -> int:
        return int(self._lib.frt_policy_feature_dim(self._h))

    def policy_prefix_features(self, out: Any) -> Any:
        """out (device f32 [batch, policy_feature_dim()]) = the kept prefix's feature per observation: the mean over its
        real tokens of the last hidden state the schedule computes. A value function's input; available after
        `policy_prefix`, not after `policy_import`."""
        self._check(self._lib.frt_policy_prefix_features(self._h, ctypes.c_void_p(_device_ptr(out))))
        return out

    def set_policy_graph(self, on: bool = True) -> None:
        """Run `policy_sample`'s steps as one device graph: captured on the second rollout at a layout (batch, steps,
        sampler, trace) and replayed after that, the same bits without the per-launch cost of a rollout at low width."""
        self._check(self._lib.frt_policy_set_graph(self._h, int(bool(on))))

    def policy_release(self) -> None:
        self._check(self._lib.frt_policy_release(self._h))

    def policy_record_bytes(self) -> int:
        """Bytes of one sample's prefix record (every layer's keys and values, the action tokens' mask, the rotary tables)."""
        return int(self._lib.frt_policy_record_bytes(self._h))

    def policy_export(self, records: Any) -> Any:
        """Copies the kept prefix into `records` (a device byte tensor [batch, policy_record_bytes()]): what a replay
        buffer keeps per observation."""
        self._check(self._lib.frt_policy_export_prefix(self._h, ctypes.c_void_p(_device_ptr(records))))
        return records

    def policy_import(self, records: Any, rows: Any = None) -> int:
        """Makes records (device bytes [batch, policy_record_bytes()], any batch and order) the kept prefix. With
        `rows` (device int64 [batch]) `records` is a store and the batch is its records `rows`, in that order."""
        if rows is not None:
            batch = int(rows.shape[0])
            self._check(self._lib.frt_policy_import_rows(self._h, batch, ctypes.c_void_p(_device_ptr(records)), ctypes.c_void_p(_device_ptr(rows))))
            self._policy_batch = batch
            return batch
        batch = int(records.shape[0])
        self._check(self._lib.frt_policy_import_prefix(self._h, batch, ctypes.c_void_p(_device_ptr(records))))
        self._policy_batch = batch
        return batch

    def policy_forward_kept(self, x: Any, time: Any, out: Any) -> Any:
        """The on-policy update's forward against the kept prefix (objective="policy", every prefix parameter frozen):
        the velocity into `out`, with what `policy_backward` needs kept. The prefix is not run again."""
        times = _host_array(time, np.float32)
        if times.shape != (getattr(self, "_policy_batch", 0),):
            raise ValueError("time must be [batch]")
        self._update_keep = (x,)
        self._check(self._lib.frt_policy_forward_kept(self._h, ctypes.c_void_p(_device_ptr(x)), times.ctypes.data, ctypes.c_void_p(_device_ptr(out))))
        return out

    def policy_forward(self, images: Sequence[Any], lang_tokens: Any, lang_masks: Any, x: Any, time: Any, out: Any, *,
                       x_dtype: str = "f32", dataset_id: Any | None = None, image_masks: Any | None = None) -> Any:
        """The on-policy update's forward (a trainer created with objective="policy"): the training forward at the
        host's x and times, its velocity into `out` (device f32 [batch, suffix_len, action_dim]). The host forms its loss
        from it and calls `policy_backward` with d loss / d v; the inputs must stay alive until then."""
        inp, keep = self._inputs(images, lang_tokens, lang_masks, x, x_dtype, x, time, None, dataset_id, image_masks)
        inp.noise = None
        self._update_keep = (keep, images, lang_tokens, x)
        self._check(self._lib.frt_policy_forward(self._h, ctypes.byref(inp), ctypes.c_void_p(_device_ptr(out))))
        return out

    def policy_backward(self, cotangent: Any) -> StepResult:
        """The backward from the host's d loss / d v (device f32 [batch, suffix_len, action_dim]); gradients stay in the
        trainer for `optimizer_step`."""
        r = _Result()
        self._check(self._lib.frt_policy_backward(self._h, ctypes.c_void_p(_device_ptr(cotangent)), ctypes.byref(r)))
        self._update_keep = None
        return StepResult(r.loss_mean, r.grad_total_norm, r.clip_coefficient, r.optimizer_steps)

    def set_comm(self, world: int, rank: int, unique_id: bytes) -> None:
        """Join a data-parallel group: after every backward the ranks' gradients are averaged (DeepSpeed's order)."""
        buf = ctypes.create_string_buffer(unique_id, len(unique_id))
        self._check(self._lib.frt_trainer_set_comm(self._h, int(world), int(rank), buf))

    def comm_world(self) -> int:
        return int(self._lib.frt_trainer_comm_world(self._h))

    def comm_rank(self) -> int:
        return int(self._lib.frt_trainer_comm_rank(self._h))

    def unproduced_gradients(self) -> list[str]:
        s = self._lib.frt_trainer_unproduced_gradients(self._h).decode()
        return [x for x in s.split("\n") if x]

    def prefix_len(self) -> int:
        return int(self._lib.frt_trainer_prefix_len(self._h))

    def synchronize(self) -> None:
        self._check(self._lib.frt_trainer_synchronize(self._h))

    def params(self) -> list[ParamInfo]:
        out = []
        for i in range(int(self._lib.frt_trainer_param_count(self._h))):
            info = _ParamInfo()
            self._check(self._lib.frt_trainer_param_info(self._h, i, ctypes.byref(info)))
            out.append(ParamInfo(i, info.name.decode(), _DTYPE_NAMES[info.dtype], tuple(info.shape[: info.ndim]), info.data or 0,
                                 info.grad or None, info.exp_avg or None, info.exp_avg_sq or None,
                                 _DTYPE_NAMES.get(info.state_dtype, "bf16"), info.master or None))
        return out

    def param_index(self, name: str) -> int:
        return int(self._lib.frt_trainer_param_index(self._h, name.encode()))

    def read_param(self, index: int, dst: Any) -> None:
        """Copies a parameter's device values into `dst` (a device tensor of the same size in bytes)."""
        nbytes = int(dst.numel() * dst.element_size()) if hasattr(dst, "element_size") else int(dst.nbytes)
        self._check(self._lib.frt_trainer_read_param(self._h, index, ctypes.c_void_p(_device_ptr(dst)), nbytes))

    def read_grad(self, index: int, dst: Any) -> None:
        """Copies a parameter's gradient from the last backward into `dst` (a device tensor of the gradient's size)."""
        nbytes = int(dst.numel() * dst.element_size()) if hasattr(dst, "element_size") else int(dst.nbytes)
        self._check(self._lib.frt_trainer_read_grad(self._h, index, ctypes.c_void_p(_device_ptr(dst)), nbytes))

    # the optimizer's states of a parameter, for a checkpoint that resumes exactly
    STATE_EXP_AVG, STATE_EXP_AVG_SQ, STATE_MASTER = 0, 1, 2

    def state_bytes(self, index: int, which: int) -> int:
        """A state's size in bytes; 0 where it does not exist (a frozen parameter, no optimizer, no fp32 master)."""
        return int(self._lib.frt_trainer_state_bytes(self._h, index, which))

    def state_range(self, index: int) -> tuple[int, int]:
        """The bytes [begin, end) of each of a parameter's states that this trainer holds: all of them on one device or
        with a replicated optimizer, this rank's slice (maybe empty) once `set_comm` has sharded the optimizer."""
        begin, end = ctypes.c_uint64(), ctypes.c_uint64()
        self._check(self._lib.frt_trainer_state_range(self._h, index, ctypes.byref(begin), ctypes.byref(end)))
        return int(begin.value), int(end.value)

    def read_state(self, index: int, which: int, dst: Any, offset: int = 0) -> None:
        """Copies the bytes of a parameter's optimizer state from `offset` on into `dst`, all of `dst`: a device or
        host buffer (torch tensor, numpy array). The bytes must be among those the trainer holds (`state_range`)."""
        ptr, nbytes = _bytes_ptr(dst)
        self._check(self._lib.frt_trainer_read_state(self._h, index, which, int(offset), ctypes.c_void_p(ptr), nbytes))

    def write_state(self, index: int, which: int, src: Any, offset: int = 0) -> None:
        ptr, nbytes = _bytes_ptr(src)
        self._check(self._lib.frt_trainer_write_state(self._h, index, which, int(offset), ctypes.c_void_p(ptr), nbytes))

    def reset_optimizer_state(self) -> None:
        """A new optimizer over the parameters as they are: zero moments, step count 0, fp32 masters widened from the
        parameters (after writing parameters alone: a warm start from them)."""
        self._check(self._lib.frt_trainer_reset_optimizer_state(self._h))

    def read_param_bytes(self, index: int, dst: Any, offset: int = 0) -> None:
        """Copies a parameter's bytes from `offset` on into `dst`, all of `dst`: a device or host buffer."""
        ptr, nbytes = _bytes_ptr(dst)
        self._check(self._lib.frt_trainer_read_param_bytes(self._h, index, int(offset), ctypes.c_void_p(ptr), nbytes))

    def write_param_bytes(self, index: int, src: Any, offset: int = 0) -> None:
        """The reverse; the write that ends at the parameter's last byte refreshes its bf16 shadow, if it has one."""
        ptr, nbytes = _bytes_ptr(src)
        self._check(self._lib.frt_trainer_write_param_bytes(self._h, index, int(offset), ctypes.c_void_p(ptr), nbytes))

    # ---- a loop without a tensor framework: memory, copies, and the on-policy update's own arithmetic ----

    def device_alloc(self, nbytes: int) -> int:
        """Device memory on the trainer's device (an address); the caller frees it with `device_free`.
        `flashrt_train.device.Array` wraps one with a shape and a dtype."""
        out = ctypes.c_void_p()
        self._check(self._lib.frt_device_alloc(self._h, int(nbytes), ctypes.byref(out)))
        return int(out.value)

    def device_free(self, address: int) -> None:
        if getattr(self, "_h", None):
            self._check(self._lib.frt_device_free(self._h, ctypes.c_void_p(int(address))))

    def device_memory(self) -> tuple[int, int]:
        """(free, total) bytes of the trainer's device now."""
        free, total = ctypes.c_uint64(), ctypes.c_uint64()
        self._check(self._lib.frt_device_memory(self._h, ctypes.byref(free), ctypes.byref(total)))
        return int(free.value), int(total.value)

    def arena(self) -> tuple[int, int]:
        """(capacity, peak) bytes of the activation arena: the most of it in use since the trainer was made."""
        capacity, peak = ctypes.c_uint64(), ctypes.c_uint64()
        self._check(self._lib.frt_trainer_arena(self._h, ctypes.byref(capacity), ctypes.byref(peak)))
        return int(capacity.value), int(peak.value)

    def copy(self, dst: Any, src: Any, nbytes: int) -> None:
        """`nbytes` from `src` to `dst`: either a device buffer, a host array or a raw address; complete on return."""
        self._check(self._lib.frt_copy(self._h, ctypes.c_void_p(_any_ptr(dst)), ctypes.c_void_p(_any_ptr(src)), int(nbytes)))

    def zero(self, dst: Any, nbytes: int) -> None:
        self._check(self._lib.frt_zero(self._h, ctypes.c_void_p(_any_ptr(dst)), int(nbytes)))

    def gather_rows_split(self, dst: Any, first: Any, second: Any, split: int, rows: Any, n: int, row_bytes: int) -> None:
        """Rows of a store in two parts: dst[r] = rows[r] < split ? first[rows[r]] : second[rows[r] - split]; `rows`:
        device int64 [n]; a part is device memory or page-locked host memory (read through the device's mapping)."""
        self._check(self._lib.frt_gather_rows_split(self._h, _opt_ptr(dst), _opt_ptr(first), _opt_ptr(second), int(split), _opt_ptr(rows), int(n),
                                                    int(row_bytes)))

    def gather_rows(self, dst: Any, src: Any, rows: Any, n: int, row_bytes: int) -> None:
        """dst[r] = src[rows[r]] for rows of `row_bytes` bytes; `rows`: device int64 [n]."""
        self._check(self._lib.frt_gather_rows(self._h, _opt_ptr(dst), _opt_ptr(src), _opt_ptr(rows), int(n), int(row_bytes)))

    def scatter_rows(self, dst: Any, src: Any, rows: Any, n: int, row_bytes: int) -> None:
        """dst[rows[r]] = src[r]."""
        self._check(self._lib.frt_scatter_rows(self._h, _opt_ptr(dst), _opt_ptr(src), _opt_ptr(rows), int(n), int(row_bytes)))

    def images_to_model(self, pixels: Any, images: Any, batch: int, height: int, width: int) -> None:
        """Views (device uint8 [batch, height, width, 3]) as the model's images (device bf16 [batch, 3, height, width]):
        ((u * (1 / 255)) * 2) - 1 in fp32 (the reciprocal rounded to fp32 first), rounded to bf16."""
        self._check(self._lib.frt_images_to_model(self._h, _opt_ptr(pixels), _opt_ptr(images), int(batch), int(height), int(width)))

    def flow_log_prob(self, v: Any, x: Any, x_next: Any, coef: Any, n: int, *, horizon: int, dims: int, rows: Any | None = None,
                      elements: Any | None = None, log_prob: Any | None = None) -> None:
        """The log-probability of the stochastic step x' ~ N(a x + b v, s^2) over the scored part of the chunk (the
        first `horizon` actions and `dims` dimensions): `elements` (device f32 [n, horizon, dims]) and `log_prob` (device
        f32 [n], the elements added pair by pair in a fixed order). `v`, `x`: the call's rows; `x_next` and `coef`
        (a, b, s, base per row) are a store's, read at rows[r] (device int64 [n]; None: at r)."""
        self._check(self._lib.frt_flow_log_prob(self._h, _opt_ptr(v), _opt_ptr(x), _opt_ptr(x_next), _opt_ptr(coef), _opt_ptr(rows), int(n),
                                                int(horizon), int(dims), _opt_ptr(elements), _opt_ptr(log_prob)))

    def flow_ppo_backward(self, v: Any, x: Any, x_next: Any, coef: Any, old_log_prob: Any, advantage: Any, weight: Any, n: int, cotangent: Any, *,
                          horizon: int, dims: int, clip: float, scale: float, rows: Any | None = None, stats: Any | None = None) -> None:
        """PPO's clipped surrogate over those log-probabilities and its gradient at `v`, into `cotangent` (device f32
        [n, suffix_len, action_dim]): what `policy_backward` takes. `stats` (device f32 [n, 3]): every decision's loss, 1
        where the clipped branch is the larger, old - new log-probability."""
        self._check(self._lib.frt_flow_ppo_backward(self._h, _opt_ptr(v), _opt_ptr(x), _opt_ptr(x_next), _opt_ptr(coef), _opt_ptr(old_log_prob),
                                                    _opt_ptr(advantage), _opt_ptr(weight), _opt_ptr(rows), int(n), int(horizon), int(dims),
                                                    float(clip), float(scale), _opt_ptr(cotangent), _opt_ptr(stats)))

    @property
    def optimizer_steps(self) -> int:
        """Optimizer steps taken (AdamW's bias correction follows from it)."""
        return int(self._lib.frt_trainer_optimizer_steps(self._h))

    @optimizer_steps.setter
    def optimizer_steps(self, steps: int) -> None:
        self._check(self._lib.frt_trainer_set_optimizer_steps(self._h, int(steps)))

    def write_param(self, index: int, src: Any) -> None:
        nbytes = int(src.numel() * src.element_size()) if hasattr(src, "element_size") else int(src.nbytes)
        self._check(self._lib.frt_trainer_write_param(self._h, index, ctypes.c_void_p(_device_ptr(src)), nbytes))


def host_alloc(nbytes: int) -> int:
    """Page-locked host memory (an address); `host_free` releases it."""
    out = ctypes.c_void_p()
    if _load().frt_host_alloc(int(nbytes), ctypes.byref(out)) != 0:
        raise RuntimeError(_load().frt_last_error().decode(errors="replace"))
    return int(out.value)


def host_free(address: int) -> None:
    if _load().frt_host_free(ctypes.c_void_p(int(address))) != 0:
        raise RuntimeError(_load().frt_last_error().decode(errors="replace"))


class ValueHead:
    """A critic head on a trainer's device (native/api/flashrt_train.h, frt_value_head): an fp32 MLP from a feature to a
    scalar, its clipped Huber loss, gradients accumulated over micro-batches, AdamW with clipping.

    `init`: per layer the weight [out, in] and the bias [out] (fp32 host arrays), `len(hidden) + 1` layers."""

    VALUES, EXP_AVG, EXP_AVG_SQ, GRADIENT = 0, 1, 2, 3

    def __init__(self, trainer: Trainer, in_features: int, hidden: Sequence[int], init: Sequence[np.ndarray], *, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01, max_grad_norm: float = 1.0):
        widths = [int(in_features), *[int(w) for w in hidden], 1]
        shapes = [s for l in range(len(widths) - 1) for s in ((widths[l + 1], widths[l]), (widths[l + 1],))]
        if len(init) != len(shapes) or any(tuple(a.shape) != s for a, s in zip(init, shapes)):
            raise ValueError(f"init must be the layers' weights and biases, shapes {shapes}")
        flat = np.ascontiguousarray(np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in init]))
        hid = (ctypes.c_int64 * max(len(hidden), 1))(*[int(w) for w in hidden])
        handle = ctypes.c_void_p()
        self._lib, self._trainer, self.shapes = trainer._lib, trainer, shapes
        trainer._check(self._lib.frt_value_head_create(trainer._h, widths[0], hid, len(hidden), flat.ctypes.data, beta1, beta2, eps, weight_decay,
                                                       max_grad_norm, ctypes.byref(handle)))
        self._h = handle

    def close(self) -> None:
        if getattr(self, "_h", None) and getattr(self._trainer, "_h", None):
            self._lib.frt_value_head_destroy(self._h)
        self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def values(self, features: Any, n: int, out: Any, *, rows: Any | None = None) -> Any:
        """out (device f32 [n]) = the values of the features (device f32 [*, in_features]) at rows[r] (None: at r)."""
        self._trainer._check(self._lib.frt_value_head_values(self._h, _opt_ptr(features), _opt_ptr(rows), int(n), _opt_ptr(out)))
        return out

    def backward(self, features: Any, old_values: Any, returns: Any, weight: Any, n: int, *, clip: float, delta: float, scale: float,
                 rows: Any | None = None, stats: Any | None = None) -> None:
        """One micro-batch of the clipped Huber loss, its gradient added to the running sum; `stats` (device f32 [n]):
        every decision's loss."""
        self._trainer._check(self._lib.frt_value_head_backward(self._h, _opt_ptr(features), _opt_ptr(old_values), _opt_ptr(returns),
                                                               _opt_ptr(weight), _opt_ptr(rows), int(n), float(clip), float(delta), float(scale),
                                                               _opt_ptr(stats)))

    def zero_gradients(self) -> None:
        self._trainer._check(self._lib.frt_value_head_zero_gradients(self._h))

    def step(self, lr: float) -> float:
        """Clip and AdamW on the accumulated gradients; returns the gradient's norm before clipping."""
        norm = ctypes.c_float()
        self._trainer._check(self._lib.frt_value_head_step(self._h, float(lr), ctypes.byref(norm)))
        return float(norm.value)

    def read(self, which: int = 0) -> list[np.ndarray]:
        """The head's tensors (weight and bias per layer): their values, one of AdamW's moments, or the accumulated
        gradient."""
        out = []
        for i, shape in enumerate(self.shapes):
            a = np.empty(shape, dtype=np.float32)
            self._trainer._check(self._lib.frt_value_head_read(self._h, int(which), i, a.ctypes.data))
            out.append(a)
        return out

    def write(self, which: int, tensors: Sequence[np.ndarray]) -> None:
        if len(tensors) != len(self.shapes) or any(tuple(a.shape) != s for a, s in zip(tensors, self.shapes)):
            raise ValueError(f"tensors must have shapes {self.shapes}")
        for i, a in enumerate(tensors):
            a = np.ascontiguousarray(a, dtype=np.float32)
            self._trainer._check(self._lib.frt_value_head_write(self._h, int(which), i, a.ctypes.data))

    @property
    def steps(self) -> int:
        return int(self._lib.frt_value_head_steps(self._h))

    @steps.setter
    def steps(self, steps: int) -> None:
        self._trainer._check(self._lib.frt_value_head_set_steps(self._h, int(steps)))
