"""A reference for the Qwen3.5-family image tower (native/models/qwen3_5/vision.h), computed here in fp64 with numpy
from the checkpoint's weights: the family's forward written out (patch embedding, the position table interpolated
to the grid, 2D rotary attention blocks, the merger), no host framework involved.

  dump_reference_lm_vision.py --model DIR --out REF.safetensors [--grids 32x32,32x32] [--pixels FILE.safetensors]
  dump_reference_lm_vision.py --make-tiny DIR --out REF.safetensors [--grids 8x8,8x8,4x6] [--gradients]

--make-tiny writes a small random tower (config.json with a vision_config, model.safetensors with model.visual.*)
first. --pixels takes `pixel_values` [patches, inputs] and `grid_thw` from a file (a host's processor output) instead
of random pixels; when that file also holds a host's `merged`, the two references are compared.

The file: pixel_values (fp32), grid_thw, patch_embed, block00.., merged (fp32 of the fp64 results).
tests/native/lm/test_lm_vision reads it.

--gradients adds the tower's backward: an adjoint of the merged rows `d_merged` (random, fp32) and every
parameter's gradient of sum(merged * d_merged), `grad.<name>` (fp32 of fp64), by torch's autograd in fp64 on the
CPU over the same forward written in torch (checked against the numpy one first). --host-fp32 adds the same
gradients computed in fp32 (`grad32.<name>`, on a GPU when there is one): what an fp32 host leaves against fp64,
the reading an engine's own distance from fp64 is put next to.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

PREFIX = "model.visual."


def make_tiny(path: str, seed: int = 0, out_hidden: int = 96) -> None:
    rng = np.random.default_rng(seed)
    c = dict(depth=3, hidden_size=64, num_heads=4, intermediate_size=152, patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
             in_channels=3, num_position_embeddings=36, out_hidden_size=out_hidden, hidden_act="gelu_pytorch_tanh")
    d, inputs = c["hidden_size"], 3 * 2 * 4 * 4
    joined = d * 4

    def w(*shape, scale=None):
        return (rng.standard_normal(shape) * (scale or 1.0 / math.sqrt(shape[-1]))).astype(np.float32)

    t = {"patch_embed.proj.weight": w(d, inputs).reshape(d, 3, 2, 4, 4), "patch_embed.proj.bias": w(d, scale=0.1), "pos_embed.weight": w(36, d, scale=0.5)}
    for i in range(c["depth"]):
        b = f"blocks.{i}."
        for n in ("norm1", "norm2"):
            t[b + n + ".weight"] = (1.0 + 0.1 * rng.standard_normal(d)).astype(np.float32)
            t[b + n + ".bias"] = w(d, scale=0.1)
        t[b + "attn.qkv.weight"], t[b + "attn.qkv.bias"] = w(3 * d, d, scale=2.0 / math.sqrt(d)), w(3 * d, scale=0.1)
        t[b + "attn.proj.weight"], t[b + "attn.proj.bias"] = w(d, d), w(d, scale=0.1)
        t[b + "mlp.linear_fc1.weight"], t[b + "mlp.linear_fc1.bias"] = w(c["intermediate_size"], d), w(c["intermediate_size"], scale=0.1)
        t[b + "mlp.linear_fc2.weight"], t[b + "mlp.linear_fc2.bias"] = w(d, c["intermediate_size"]), w(d, scale=0.1)
    t["merger.norm.weight"], t["merger.norm.bias"] = (1.0 + 0.1 * rng.standard_normal(d)).astype(np.float32), w(d, scale=0.1)
    t["merger.linear_fc1.weight"], t["merger.linear_fc1.bias"] = w(joined, joined), w(joined, scale=0.1)
    t["merger.linear_fc2.weight"], t["merger.linear_fc2.bias"] = w(c["out_hidden_size"], joined), w(c["out_hidden_size"], scale=0.1)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"model_type": "qwen3_5", "vision_config": c}, f, indent=1)
    save_file({PREFIX + k: v for k, v in t.items()}, os.path.join(path, "model.safetensors"))


def load(model: str):
    with open(os.path.join(model, "config.json")) as f:
        c = json.load(f)["vision_config"]
    t = {}
    for path in sorted(glob.glob(os.path.join(model, "model*.safetensors"))):
        with safe_open(path, "np") as f:
            for key in f.keys():
                if key.startswith(PREFIX):
                    t[key[len(PREFIX):]] = f.get_tensor(key).astype(np.float64)
    return c, t


def linspace32(last: int, steps: int) -> np.ndarray:
    """torch.linspace(0, last, steps) in fp32 (from the start in the first half, from the end in the second)."""
    if steps == 1:
        return np.zeros(1, np.float32)
    step = np.float32(last) / np.float32(steps - 1)
    i = np.arange(steps)
    return np.where(i < steps // 2, i.astype(np.float32) * step, np.float32(last) - (steps - i - 1).astype(np.float32) * step).astype(np.float32)


def order(h: int, w: int, m: int):
    """(row, column) of every token in the tower's order: the patches of a merge block together, blocks in raster order."""
    rows = np.arange(h).reshape(h // m, m)[:, None, :, None]
    cols = np.arange(w).reshape(w // m, m)[None, :, None, :]
    return np.broadcast_to(rows, (h // m, w // m, m, m)).reshape(-1), np.broadcast_to(cols, (h // m, w // m, m, m)).reshape(-1)


def erf(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf as f

        return f(x)
    except ImportError:
        return np.vectorize(math.erf)(x)


def layer_norm(x, weight, bias, eps=1e-6):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def forward(c, t, pixels: np.ndarray, grids):
    d, heads, m = c["hidden_size"], c["num_heads"], c["spatial_merge_size"]
    hd, side = d // heads, int(round(math.sqrt(c["num_position_embeddings"])))
    out = {}
    x = pixels.astype(np.float64) @ t["patch_embed.proj.weight"].reshape(d, -1).T + t["patch_embed.proj.bias"]
    out["patch_embed"] = x.copy()
    inv_freq = (1.0 / (np.float32(10000.0) ** (np.arange(0, hd // 2, 2, dtype=np.float32) / np.float32(hd // 2)))).astype(np.float32)
    position, cos, sin, spans = [], [], [], []
    at = 0
    for _, h, w in grids:
        rows, cols = order(h, w, m)
        hg, wg = linspace32(side - 1, h), linspace32(side - 1, w)
        hf, wf = hg.astype(np.int64), wg.astype(np.int64)
        hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
        hfrac, wfrac = (hg - hf.astype(np.float32)).astype(np.float32), (wg - wf.astype(np.float32)).astype(np.float32)
        table = t["pos_embed.weight"]
        p = 0.0
        for hi, wi, hw, ww in ((hf, wf, 1 - hfrac, 1 - wfrac), (hf, wc, 1 - hfrac, wfrac), (hc, wf, hfrac, 1 - wfrac), (hc, wc, hfrac, wfrac)):
            weight = (hw[rows].astype(np.float32) * ww[cols].astype(np.float32)).astype(np.float64)
            p = p + table[hi[rows] * side + wi[cols]] * weight[:, None]
        position.append(p)
        angles = np.concatenate([(rows[:, None].astype(np.float32) * inv_freq), (cols[:, None].astype(np.float32) * inv_freq)], axis=1).astype(np.float64)
        angles = np.concatenate([angles, angles], axis=1)  # [tokens, head_dim]
        cos.append(np.cos(angles)), sin.append(np.sin(angles))
        spans.append((at, at + h * w))
        at += h * w
    x = x + np.concatenate(position)

    def rotate(v, cs, sn):  # v [tokens, heads, hd]
        half = hd // 2
        turned = np.concatenate([-v[..., half:], v[..., :half]], axis=-1)
        return v * cs[:, None, :] + turned * sn[:, None, :]

    for i in range(c["depth"]):
        b = f"blocks.{i}."
        n = layer_norm(x, t[b + "norm1.weight"], t[b + "norm1.bias"])
        qkv = (n @ t[b + "attn.qkv.weight"].T + t[b + "attn.qkv.bias"]).reshape(-1, 3, heads, hd)
        mixed = np.empty((x.shape[0], heads, hd))
        for (lo, hi), cs, sn in zip(spans, cos, sin):
            q, k, v = rotate(qkv[lo:hi, 0], cs, sn), rotate(qkv[lo:hi, 1], cs, sn), qkv[lo:hi, 2]
            logits = q.transpose(1, 0, 2) @ k.transpose(1, 2, 0) / math.sqrt(hd)  # [heads, tokens, tokens]
            logits -= logits.max(-1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(-1, keepdims=True)
            mixed[lo:hi] = (probs @ v.transpose(1, 0, 2)).transpose(1, 0, 2)
        x = x + mixed.reshape(-1, d) @ t[b + "attn.proj.weight"].T + t[b + "attn.proj.bias"]
        n = layer_norm(x, t[b + "norm2.weight"], t[b + "norm2.bias"])
        a = n @ t[b + "mlp.linear_fc1.weight"].T + t[b + "mlp.linear_fc1.bias"]
        a = 0.5 * a * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * a ** 3)))
        x = x + a @ t[b + "mlp.linear_fc2.weight"].T + t[b + "mlp.linear_fc2.bias"]
        out[f"block{i:02d}"] = x.copy()
    n = layer_norm(x, t["merger.norm.weight"], t["merger.norm.bias"]).reshape(-1, d * m * m)
    a = n @ t["merger.linear_fc1.weight"].T + t["merger.linear_fc1.bias"]
    a = 0.5 * a * (1.0 + erf(a / math.sqrt(2.0)))
    out["merged"] = a @ t["merger.linear_fc2.weight"].T + t["merger.linear_fc2.bias"]
    return out


def gradients(c, t, pixels: np.ndarray, grids, d_merged: np.ndarray, expect: np.ndarray, dtype: str = "float64", device: str = "cpu"):
    """The forward above in torch (fp64 on the CPU, or the dtype and device given) and every parameter's gradient of
    sum(merged * d_merged)."""
    import torch

    dt = getattr(torch, dtype)
    if dtype == "float32":  # true fp32 products
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    d, heads, m = c["hidden_size"], c["num_heads"], c["spatial_merge_size"]
    hd, side = d // heads, int(round(math.sqrt(c["num_position_embeddings"])))

    def tensor(v):
        return torch.tensor(np.asarray(v), dtype=dt, device=device)

    p = {k: tensor(v).requires_grad_(True) for k, v in t.items()}
    x = tensor(pixels) @ p["patch_embed.proj.weight"].reshape(d, -1).T + p["patch_embed.proj.bias"]
    inv_freq = (1.0 / (np.float32(10000.0) ** (np.arange(0, hd // 2, 2, dtype=np.float32) / np.float32(hd // 2)))).astype(np.float32)
    position, cos, sin, spans = [], [], [], []
    at = 0
    for _, h, w in grids:
        rows, cols = order(h, w, m)
        hg, wg = linspace32(side - 1, h), linspace32(side - 1, w)
        hf, wf = hg.astype(np.int64), wg.astype(np.int64)
        hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
        hfrac, wfrac = (hg - hf.astype(np.float32)).astype(np.float32), (wg - wf.astype(np.float32)).astype(np.float32)
        q = 0.0
        for hi, wi, hw, ww in ((hf, wf, 1 - hfrac, 1 - wfrac), (hf, wc, 1 - hfrac, wfrac), (hc, wf, hfrac, 1 - wfrac), (hc, wc, hfrac, wfrac)):
            weight = tensor((hw[rows].astype(np.float32) * ww[cols].astype(np.float32)).astype(np.float64))
            q = q + p["pos_embed.weight"][torch.tensor(hi[rows] * side + wi[cols], device=device)] * weight[:, None]
        position.append(q)
        angles = np.concatenate([(rows[:, None].astype(np.float32) * inv_freq), (cols[:, None].astype(np.float32) * inv_freq)], axis=1).astype(np.float64)
        angles = np.concatenate([angles, angles], axis=1)
        cos.append(tensor(np.cos(angles))), sin.append(tensor(np.sin(angles)))
        spans.append((at, at + h * w))
        at += h * w
    x = x + torch.cat(position)

    def norm(v, weight, bias, eps=1e-6):
        mean = v.mean(-1, keepdim=True)
        var = ((v - mean) ** 2).mean(-1, keepdim=True)
        return (v - mean) / torch.sqrt(var + eps) * weight + bias

    def rotate(v, cs, sn):
        half = hd // 2
        turned = torch.cat([-v[..., half:], v[..., :half]], dim=-1)
        return v * cs[:, None, :] + turned * sn[:, None, :]

    for i in range(c["depth"]):
        b = f"blocks.{i}."
        n = norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"])
        qkv = (n @ p[b + "attn.qkv.weight"].T + p[b + "attn.qkv.bias"]).reshape(-1, 3, heads, hd)
        mixed = []
        for (lo, hi), cs, sn in zip(spans, cos, sin):
            q, k, v = rotate(qkv[lo:hi, 0], cs, sn), rotate(qkv[lo:hi, 1], cs, sn), qkv[lo:hi, 2]
            probs = torch.softmax(q.transpose(0, 1) @ k.permute(1, 2, 0) / math.sqrt(hd), dim=-1)
            mixed.append((probs @ v.transpose(0, 1)).transpose(0, 1))
        x = x + torch.cat(mixed).reshape(-1, d) @ p[b + "attn.proj.weight"].T + p[b + "attn.proj.bias"]
        n = norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"])
        a = n @ p[b + "mlp.linear_fc1.weight"].T + p[b + "mlp.linear_fc1.bias"]
        a = 0.5 * a * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * a ** 3)))
        x = x + a @ p[b + "mlp.linear_fc2.weight"].T + p[b + "mlp.linear_fc2.bias"]
    n = norm(x, p["merger.norm.weight"], p["merger.norm.bias"]).reshape(-1, d * m * m)
    a = n @ p["merger.linear_fc1.weight"].T + p["merger.linear_fc1.bias"]
    a = 0.5 * a * (1.0 + torch.erf(a / math.sqrt(2.0)))
    merged = a @ p["merger.linear_fc2.weight"].T + p["merger.linear_fc2.bias"]
    gap = float((merged.detach().double().cpu().numpy() - expect).__abs__().max())
    if dtype == "float64" and gap > 1e-10 * max(1.0, float(np.abs(expect).max())):
        raise RuntimeError(f"the torch forward is {gap:.3e} from the numpy one")
    (merged * tensor(d_merged)).sum().backward()
    return {k: v.grad.double().cpu().numpy() for k, v in p.items()}, gap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--make-tiny")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grids", default="8x8,8x8,4x6,8x8")
    ap.add_argument("--pixels")
    ap.add_argument("--pixels-key", default="pixel_values")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gradients", action="store_true")
    ap.add_argument("--host-fp32", action="store_true", help="with --gradients: the same gradients in fp32 too (grad32.*)")
    ap.add_argument("--out-hidden", type=int, default=96, help="--make-tiny: the decoder's width the tower's rows have")
    args = ap.parse_args()
    if args.make_tiny:
        make_tiny(args.make_tiny, args.seed, args.out_hidden)
    model = args.make_tiny or args.model
    c, t = load(model)
    host = None
    if args.pixels:
        with safe_open(args.pixels, "np") as f:
            pixels, grids = f.get_tensor(args.pixels_key), f.get_tensor("grid_thw").tolist()
            host = f.get_tensor("merged") if "merged" in f.keys() else None
    else:
        grids = [[1] + [int(v) for v in g.split("x")] for g in args.grids.split(",")]
        inputs = c.get("in_channels", 3) * c["temporal_patch_size"] * c["patch_size"] ** 2
        pixels = np.random.default_rng(args.seed + 1).uniform(-1.0, 1.0, (sum(h * w for _, h, w in grids), inputs)).astype(np.float32)
    out = forward(c, t, pixels, grids)
    arrays = {"pixel_values": pixels.astype(np.float32), "grid_thw": np.asarray(grids, np.int64)}
    arrays.update({k: v.astype(np.float32) for k, v in out.items()})
    if args.gradients:
        d_merged = np.random.default_rng(args.seed + 2).standard_normal(out["merged"].shape).astype(np.float32)
        grads, gap = gradients(c, t, pixels, grids, d_merged, out["merged"])
        arrays["d_merged"] = d_merged
        arrays.update({"grad." + k: v.astype(np.float32) for k, v in grads.items()})
        print(f"gradients of {len(grads)} parameters (the torch forward {gap:.1e} from the numpy one)")
        if args.host_fp32:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            grads32, gap32 = gradients(c, t, pixels, grids, d_merged, out["merged"], "float32", device)
            arrays.update({"grad32." + k: v.astype(np.float32) for k, v in grads32.items()})

            def rel(a, b):
                return math.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())

            worst = max(grads, key=lambda k: rel(grads32[k], grads[k]))
            print(f"fp32 on {device}: the forward {gap32:.1e} from fp64; gradients against fp64, worst rel-L2 {rel(grads32[worst], grads[worst]):.3e} ({worst})")
    save_file(arrays, args.out)
    print(f"{len(grids)} images, {pixels.shape[0]} patches -> merged {out['merged'].shape}, rms {math.sqrt((out['merged'] ** 2).mean()):.4f}")
    if host is not None:
        diff = out["merged"] - host.astype(np.float64)
        print(f"against the file's merged (a host's): rel-L2 {math.sqrt((diff ** 2).sum() / (out['merged'] ** 2).sum()):.3e}, max |d| {np.abs(diff).max():.3e}")


if __name__ == "__main__":
    main()
