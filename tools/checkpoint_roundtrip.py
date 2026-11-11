"""Checkpoint round-trip of the native step through the host's checkpoint format, bit for bit.

1. A trainer loads the checkpoint and runs `--steps` training steps on synthetic inputs of the host's shapes.
2. Every parameter is read out in the dtype the trainer holds it (the host's precision profile) and written as a
   safetensors file under the checkpoint's own names (the format the host's load_state_dict reads); the AdamW moments of
   every in-graph parameter go to a second file (`<name>.exp_avg`, `<name>.exp_avg_sq`).
3. A second trainer loads the exported file: every parameter must equal the first trainer's, bit for bit. The first
   trainer's moments are written into the second's state buffers and read back, bit for bit.
4. With --host (openpi's PyTorch model on PYTHONPATH), the host model loads the exported file the way
   tools/dump_reference_openpi.py loads a checkpoint, and every host parameter must equal the exported tensor bit
   for bit.

The optimizer's step count is not part of the C ABI's state, so a reloaded trainer restarts AdamW's bias correction;
the round trip covers parameters and moments, not a bitwise continuation of the run.

Usage: FRT_TRAIN_LIB=build/libflashrt_train.so python tools/checkpoint_roundtrip.py --checkpoint model.safetensors \
           --out /tmp/rt [--steps 2 --batch 1] [--host]
Prints: checkpoint round-trip: params <n>/<N> bitwise, moments <m>/<M> bitwise, host <h>/<H> bitwise
"""

import argparse
import ctypes
import pathlib
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from flashrt_train.native import Trainer  # noqa: E402

TORCH_DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32}


def synthetic_batch(batch, text_tokens, suffix_len, action_dim, seed, device):
    g = torch.Generator().manual_seed(seed)
    images = [
        (torch.randint(0, 256, (batch, 3, 224, 224), generator=g).float() / 255.0 * 2.0 - 1.0)
        .to(torch.bfloat16)
        .to(device)
        for _ in range(3)
    ]
    tokens = torch.randint(1, 257152, (batch, text_tokens), generator=g)
    masks = np.zeros((batch, text_tokens), dtype=np.uint8)
    for b in range(batch):
        masks[b, : max(16, 160 - 17 * b)] = 1
    tokens = (tokens * torch.from_numpy(masks).long()).to(device)
    actions = torch.randn(batch, suffix_len, action_dim, generator=g).to(torch.bfloat16).to(device)
    noise = torch.randn(batch, suffix_len, action_dim, generator=g).to(device)
    times = (torch.rand(batch, generator=g) * 0.999 + 0.001).numpy().astype(np.float32)
    return images, tokens, masks, actions, noise, times


def cuda_memcpy():
    for name in ("libcudart.so.12", "libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            fn = lib.cudaMemcpy
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int
            return fn
        except OSError:
            continue
    raise RuntimeError("libcudart not found")


def read_params(trainer, device):
    out = {}
    for p in trainer.params():
        t = torch.empty(p.shape, dtype=TORCH_DTYPES[p.dtype], device=device)
        trainer.read_param(p.index, t)
        out[p.name] = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--host", action="store_true", help="also load the export into openpi's PyTorch model")
    ap.add_argument("--arena-gib", type=int, default=16, help="each trainer's activation arena")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())
    memcpy = cuda_memcpy()
    with safe_open(args.checkpoint, "pt") as f:
        checkpoint_names = set(f.keys())

    arena = args.arena_gib << 30  # an explicit arena: torch allocates next to the trainer
    a = Trainer(
        args.checkpoint,
        profile="openpi_bf16",
        objective="flow_matching",
        adamw="foreach",
        text_tokens=200,
        max_grad_norm=1.0,
        arena_bytes=arena,
    )
    action_dim = next(p.shape[0] for p in a.params() if p.name.endswith("action_out_proj.weight"))
    for step in range(args.steps):
        images, tokens, masks, actions, noise, times = synthetic_batch(
            args.batch, a.text_tokens, a.suffix_len, action_dim, 1234 + step, device
        )
        r = a.step(images, tokens, masks, actions, noise, lr=2.5e-5 / 1001, time=times)
        print(
            f"step {step}: loss {r.loss_mean:.6f} total norm {r.grad_total_norm:.4f} "
            f"optimizer steps {r.optimizer_steps}"
        )
    a.synchronize()

    params_a = {n: t.cpu() for n, t in read_params(a, device).items()}
    unknown = sorted(set(params_a) - checkpoint_names)
    if unknown:
        raise SystemExit(f"{len(unknown)} trainer parameters are not checkpoint names, e.g. {unknown[:3]}")
    save_file({n: t.cpu().contiguous() for n, t in params_a.items()}, str(out / "model.safetensors"))
    moments = {}
    for p in a.params():
        if not p.exp_avg:
            continue
        for key, ptr in (("exp_avg", p.exp_avg), ("exp_avg_sq", p.exp_avg_sq)):
            t = torch.empty(p.shape, dtype=TORCH_DTYPES[p.state_dtype], device=device)
            if memcpy(ctypes.c_void_p(t.data_ptr()), ctypes.c_void_p(ptr), t.numel() * t.element_size(), 3) != 0:
                raise RuntimeError("cudaMemcpy device to device failed")
            moments[f"{p.name}.{key}"] = t.cpu()
    torch.cuda.synchronize()
    save_file({n: t.cpu().contiguous() for n, t in moments.items()}, str(out / "optimizer.safetensors"))
    print(f"exported {len(params_a)} parameters and {len(moments)} moments to {out}")
    a.close()  # one trainer on the device at a time
    torch.cuda.empty_cache()

    b = Trainer(
        str(out / "model.safetensors"),
        profile="openpi_bf16",
        objective="flow_matching",
        adamw="foreach",
        text_tokens=200,
        max_grad_norm=1.0,
        arena_bytes=arena,
    )
    params_b = {n: t.cpu() for n, t in read_params(b, device).items()}
    same_params = sum(
        1
        for n, t in params_a.items()
        if n in params_b
        and params_b[n].dtype == t.dtype
        and torch.equal(params_b[n].view(torch.uint8), t.view(torch.uint8))
    )
    for n, t in params_a.items():
        if not (
            n in params_b
            and params_b[n].dtype == t.dtype
            and torch.equal(params_b[n].view(torch.uint8), t.view(torch.uint8))
        ):
            print(f"  parameter differs after reload: {n}")
    same_moments, total_moments = 0, 0
    for p in b.params():
        if not p.exp_avg:
            continue
        for key, ptr in (("exp_avg", p.exp_avg), ("exp_avg_sq", p.exp_avg_sq)):
            src = moments[f"{p.name}.{key}"].to(device)
            memcpy(ctypes.c_void_p(ptr), ctypes.c_void_p(src.data_ptr()), src.numel() * src.element_size(), 3)
            back = torch.empty_like(src)
            memcpy(ctypes.c_void_p(back.data_ptr()), ctypes.c_void_p(ptr), back.numel() * back.element_size(), 3)
            torch.cuda.synchronize()
            total_moments += 1
            same_moments += int(torch.equal(back.view(torch.uint8), src.view(torch.uint8)))
    b.close()
    torch.cuda.empty_cache()

    host_same, host_total = 0, 0
    if args.host:
        from dump_reference_openpi import build_model, load_checkpoint  # noqa: E402  (tools/ on sys.path below)

        model, _ = build_model(device)
        missing, unexpected = load_checkpoint(model, str(out / "model.safetensors"))
        named = model.state_dict()  # tied parameters (the language model head and the embedding) under both names
        for n, t in params_a.items():
            host_total += 1
            h = named.get(n)
            if (
                h is not None
                and h.dtype == t.dtype
                and torch.equal(h.detach().cpu().view(torch.uint8), t.view(torch.uint8))
            ):
                host_same += 1
            else:
                print(f"  host parameter differs: {n} ({None if h is None else h.dtype} vs {t.dtype})")
        print(f"host load: missing {len(missing)} unexpected {len(unexpected)}")
    print(
        f"checkpoint round-trip: params {same_params}/{len(params_a)} bitwise, "
        f"moments {same_moments}/{total_moments} bitwise, "
        f"host {host_same}/{host_total} bitwise"
    )
    ok = same_params == len(params_a) and same_moments == total_moments and host_same == host_total
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    sys.exit(main())
