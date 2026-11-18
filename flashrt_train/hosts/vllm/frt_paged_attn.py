"""vLLM FlashAttention backend -> the paged attention kernel, for steps whose requests all have a few query tokens
(decode: 1; speculative verify: 1 + draft tokens; the drafter's own layer). Everything else (prefill, mixed steps,
other attention types or options) keeps vLLM's path.

Environment:
  FRT_PAGED_LIB      the shared library (default: libfrt_paged_attention.so next to this file, from build.sh)
  FRT_PAGED_CHUNK    keys per partial result (default 1024); part of the arithmetic, keep it fixed in a run
  FRT_PAGED_MIN_Q    smallest max query length the kernel takes (default 1; 2 leaves decode steps to vLLM)
  FRT_PAGED_CHECK=n  on the first n eligible calls outside graph capture, also run vLLM's path and print the relative
                     L2 distance of the two outputs (a layout check on live tensors)

The bound of a step's keys (it sizes the kernel's grid and scratch) is sequences x (the metadata's max_seq_len + the
query length): during graph capture vLLM's max_seq_len is the model's maximum length, so no replayed step exceeds it
(the sequences' lengths can add up to more than the cache holds, with shared prefixes, so the cache's capacity is not
a bound).
"""
import ctypes
import os

import torch

_LIB = os.environ.get("FRT_PAGED_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfrt_paged_attention.so"))
_CHUNK = int(os.environ.get("FRT_PAGED_CHUNK", "1024"))
_MIN_Q = int(os.environ.get("FRT_PAGED_MIN_Q", "1"))
_check_left = int(os.environ.get("FRT_PAGED_CHECK", "0"))
_HEAD_DIM = 256
_MAX_ROWS = 64


class _Args(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p), ("out", ctypes.c_void_p), ("k", ctypes.c_void_p), ("v", ctypes.c_void_p),
        ("block_stride", ctypes.c_int64), ("head_stride", ctypes.c_int64), ("slot_stride", ctypes.c_int64),
        ("block_table", ctypes.c_void_p), ("q_begin", ctypes.c_void_p), ("seq_len", ctypes.c_void_p),
        ("sequences", ctypes.c_int64), ("table_width", ctypes.c_int64), ("block_size", ctypes.c_int64),
        ("q_heads", ctypes.c_int64), ("kv_heads", ctypes.c_int64), ("head_dim", ctypes.c_int64),
        ("max_q", ctypes.c_int64), ("max_total_keys", ctypes.c_int64), ("chunk", ctypes.c_int64),
        ("scale", ctypes.c_float), ("scratch", ctypes.c_void_p), ("scratch_bytes", ctypes.c_int64),
        ("stream", ctypes.c_void_p),
    ]


_lib = None
_scratch = {}  # device -> the buffers ever handed out (captured graphs keep their addresses), the last one current
_seen = set()
_error = ctypes.create_string_buffer(512)


def _library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(_LIB)
        _lib.frt_paged_attention_scratch_bytes.restype = ctypes.c_int64
        _lib.frt_paged_attention_scratch_bytes.argtypes = [ctypes.c_int64] * 6
        _lib.frt_paged_attention_bf16.restype = ctypes.c_int
        _lib.frt_paged_attention_bf16.argtypes = [ctypes.POINTER(_Args), ctypes.c_char_p, ctypes.c_int]
    return _lib


def _scratch_for(device, nbytes):
    buffers = _scratch.setdefault(device, [])
    if not buffers or buffers[-1].numel() < nbytes:
        buffers.append(torch.empty(nbytes, dtype=torch.uint8, device=device))
    return buffers[-1]


def _static_ok(impl, module):
    """What does not change between calls of one attention layer."""
    ok = getattr(impl, "_frt_paged_ok", None)
    if ok is None:
        facts = {
            "attn_type": impl.attn_type == module.AttentionType.DECODER,
            "head_size": impl.head_size == _HEAD_DIM,
            "heads": impl.num_heads % impl.num_kv_heads == 0,
            "dcp": impl.dcp_world_size == 1,
            "sliding_window": impl.sliding_window is None or tuple(impl.sliding_window) == (-1, -1),
            "soft_cap": not impl.logits_soft_cap,
            "alibi": impl.alibi_slopes is None,
            "sinks": impl.sinks is None,
            "kv_dtype": not module.is_quantized_kv_cache(impl.kv_cache_dtype),
        }
        ok = all(facts.values())
        if not ok:
            failed = [k for k, v in facts.items() if not v]
            if "static" not in _seen:
                _seen.add("static")
                print(f"[frt_paged] pid {os.getpid()}: layer not taken: {failed} (attn_type {impl.attn_type!r}, head {impl.head_size}, "
                      f"window {impl.sliding_window!r}, soft cap {impl.logits_soft_cap!r})", flush=True)
        impl._frt_paged_ok = ok
    return ok


def install(module):
    impl_cls = module.FlashAttentionImpl
    original = impl_cls.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None):
        global _check_left
        md = attn_metadata
        reason = None
        if md is None:
            reason = "no metadata"
        elif output_scale is not None or output_block_scale is not None:
            reason = "output quantization"
        elif not _static_ok(self, module):
            reason = "layer options"
        elif md.use_cascade or md.causal is not True or md.mm_prefix_query_range_tensor is not None or md.rswa_prefix_lens is not None:
            reason = "mask options"
        elif not (_MIN_Q <= md.max_query_len and md.max_query_len * (self.num_heads // self.num_kv_heads) <= _MAX_ROWS):
            reason = "query length"
        elif query.dtype != torch.bfloat16 or kv_cache.dtype != torch.bfloat16:
            reason = f"dtypes {query.dtype} {kv_cache.dtype}"
        elif not query.is_contiguous() or not output.is_contiguous() or kv_cache.stride(3) != 1 or not md.block_table.is_contiguous():
            reason = "layout"
        elif md.block_table.dtype != torch.int32 or md.query_start_loc.dtype != torch.int32 or md.seq_lens.dtype != torch.int32:
            reason = f"index dtypes {md.block_table.dtype} {md.query_start_loc.dtype} {md.seq_lens.dtype}"
        if reason is not None:
            if reason not in _seen and reason not in ("no metadata", "query length"):
                _seen.add(reason)
                print(f"[frt_paged] pid {os.getpid()}: vLLM's path kept ({reason})", flush=True)
            return original(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)

        lib = _library()
        sequences = md.query_start_loc.shape[0] - 1
        group = self.num_heads // self.num_kv_heads
        block_size = kv_cache.shape[2]
        bound = sequences * (int(md.max_seq_len) + int(md.max_query_len))
        nbytes = lib.frt_paged_attention_scratch_bytes(sequences, self.num_kv_heads, group, md.max_query_len, bound, _CHUNK)
        scratch = _scratch_for(query.device, nbytes)
        table, q_begin, seq_len = md.block_table, md.query_start_loc, md.seq_lens
        a = _Args()
        a.q = query.data_ptr()
        a.out = output.data_ptr()
        a.k = kv_cache.data_ptr()
        a.v = kv_cache.data_ptr() + _HEAD_DIM * 2
        a.block_stride, a.head_stride, a.slot_stride = kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)
        a.block_table = table.data_ptr()
        a.q_begin = q_begin.data_ptr()
        a.seq_len = seq_len.data_ptr()
        a.sequences = sequences
        a.table_width = table.shape[1]
        a.block_size = block_size
        a.q_heads = self.num_heads
        a.kv_heads = self.num_kv_heads
        a.head_dim = _HEAD_DIM
        a.max_q = md.max_query_len
        a.max_total_keys = bound
        a.chunk = _CHUNK
        a.scale = self.scale
        a.scratch = scratch.data_ptr()
        a.scratch_bytes = scratch.numel()
        a.stream = torch.cuda.current_stream(query.device).cuda_stream

        capturing = torch.cuda.is_current_stream_capturing()
        check = _check_left > 0 and not capturing and md.max_seq_len > 64
        if check:
            _check_left -= 1
            n = md.num_actual_tokens
            ref = torch.empty_like(output)
            original(self, layer, query, key, value, kv_cache, attn_metadata, ref, output_scale, output_block_scale)
        if lib.frt_paged_attention_bf16(ctypes.byref(a), _error, len(_error)) != 0:
            raise RuntimeError(f"frt paged attention: {_error.value.decode()}")
        tag = (md.max_query_len, sequences, capturing)
        if tag not in _seen and len(_seen) < 40:
            _seen.add(tag)
            print(f"[frt_paged] pid {os.getpid()} max_query_len {md.max_query_len} sequences {sequences} tokens {md.num_actual_tokens} "
                  f"max_seq_len {md.max_seq_len} heads {self.num_heads}/{self.num_kv_heads} cache {tuple(kv_cache.shape)} strides "
                  f"{tuple(kv_cache.stride())} capturing {capturing} scratch {scratch.numel() / 1e6:.0f} MB", flush=True)
        if check:
            got, want = output[:n].float(), ref[:n].float()
            rel = float((got - want).norm() / want.norm().clamp_min(1e-30))
            print(f"[frt_paged] check: max_query_len {md.max_query_len} tokens {n} max_seq_len {md.max_seq_len} rel-L2 vs vLLM {rel:.3e} "
                  f"finite {bool(torch.isfinite(got).all())}", flush=True)
        return output

    impl_cls.forward = forward
    print(f"[frt_paged] pid {os.getpid()}: paged attention installed, v3 (chunk {_CHUNK}, min query len {_MIN_Q})", flush=True)
