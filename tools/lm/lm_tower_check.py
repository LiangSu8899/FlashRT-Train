"""The gradient of a trajectory's loss at its image rows and through the image tower, from the engine, written down
for a host's autograd to be read against. The tower's own backward is read against fp64 given an adjoint; this reads
the adjoint the decoder hands it, on the real model and a recorded trajectory.

  lm_tower_check.py engine --model DIR --run RUN [--trajectory NAME] [--rows 4096] [--devices 0,1] [--layers N] [--stride K]
                           [--decoder-grads 0,31,63] [--image-rows FILE] --out FILE
  lm_tower_check.py compare REFERENCE FILE [FILE ...]

engine: the trajectory's first --rows rows (ended on a text token), the loss -(1/N) sum log p(token) over the N
generated tokens among them (a REINFORCE term of advantage 1), scored by the update's forward (the fp32_stream
profile), its backward, the adjoint of every input row, and the native tower's backward from the image rows' part
(the pixel values rounded to bf16 first, as a trainer given bf16 pixel values computes). Without --trajectory: the
shortest of the run's trajectories with two images or more in those rows. --layers N: the decoder's first N layers
only, then its final norm and head (a host given the same --layers computes the same model): where along the depth
a distance grows. --stride K: the update's stride (the stream kept at every K-th layer, in host memory; less device
memory, the same bits). --decoder-grads: the gradients of the listed decoder layers' parameters too, the shares'
slices put together in the checkpoint's layout (decoder.layers.<i>.<parameter>, fp32). --image-rows FILE: the image
rows the decoder takes from FILE's image_embeds (a host's tower) in place of the native tower's (the tower's backward
is still the native one's).
The file (safetensors): input_ids [n], position_ids [4, n] (text, t, h, w), image_rows, pixel_values [patches,
inputs] fp32 (as the tower took them), image_grid_thw [images, 3], scoring (the rows whose next token was generated),
targets [n], loss [1], log_probs [scoring], adjoint [n, hidden] fp32, image_embeds [image rows, hidden] fp32 (the
image rows as the decoder took them), grad.<tower parameter> fp32 in its shape.
A host's file (tools/hosts/transformers/tower_grads_qwen3_5.py) has the same keys.

compare: every file against the reference (a host's fp32 run): the loss, the scored log-probabilities, the adjoint
of the image rows and of the text rows, the tower's gradients (all together, by block, the farthest parameters), as
rel-L2 and cosine; when both files have them, the decoder layers' gradients (by layer and part, all together) and the
token embeddings' gradient the text rows' adjoint gives (summed by token). A run of a lower precision beside the engine (the host's own bf16 forms) is the scale a distance
is read on.
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np


def _visual_shapes(model_dir):
    shapes = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name.startswith("model.visual."):
                shapes[name[len("model.visual."):]] = tuple(meta["shape"])
    return shapes


def _decoder_grads(directory, model_dir, layers, shares):
    """The dumped slices (FRT_TRAIN_LM_DUMP_GRADS: <share>.<name>.f32) of the listed layers' gradients put together
    in the checkpoint's layout: a dict decoder.<name> -> fp32 array in the parameter's shape."""
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    c = config.get("text_config", config)
    H, I, S = int(c["hidden_size"]), int(c["intermediate_size"]), int(shares)
    heads, kv, hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
    KH, VH, dd, W = int(c["linear_num_key_heads"]), int(c["linear_num_value_heads"]), int(c["linear_key_head_dim"]), int(c["linear_conv_kernel_dim"])
    shapes = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if ".language_model.layers." in name or name.startswith("model.layers."):
                shapes[name[name.index("layers."):]] = tuple(meta["shape"])

    def read(p, name):
        return np.fromfile(os.path.join(directory, f"{p}.{name}.f32"), dtype=np.float32)

    def rows(name, first):  # the shares' row blocks one after another
        return np.concatenate([read(p, name).reshape(first // S, -1) for p in range(S)])

    def columns(name, first, second):  # each share's block of columns
        return np.concatenate([read(p, name).reshape(first, second // S) for p in range(S)], axis=1)

    out = {}
    for i in layers:
        layer = f"layers.{i}."
        g = {layer + "input_layernorm.weight": read(0, layer + "input_layernorm.weight"),
             layer + "post_attention_layernorm.weight": read(0, layer + "post_attention_layernorm.weight"),
             layer + "mlp.gate_proj.weight": rows(layer + "mlp.gate_proj.weight", I), layer + "mlp.up_proj.weight": rows(layer + "mlp.up_proj.weight", I),
             layer + "mlp.down_proj.weight": columns(layer + "mlp.down_proj.weight", H, I)}
        if os.path.exists(os.path.join(directory, f"0.{layer}self_attn.in_proj.f32")):
            base, Hq, Hk = layer + "self_attn.", heads // S, kv // S
            q_row, kv_row = Hq * hd, Hk * hd
            q, k, v = np.zeros((heads * 2 * hd, H), np.float32), np.zeros((kv * hd, H), np.float32), np.zeros((kv * hd, H), np.float32)
            qn, kn = np.zeros(hd, np.float32), np.zeros(hd, np.float32)
            for p in range(S):  # a share's rows [query | gate | key | value]; q_proj is [head][query | gate]
                st = read(p, base + "in_proj").reshape(-1, H)
                for hh in range(Hq):
                    head = p * Hq + hh
                    q[head * 2 * hd:head * 2 * hd + hd] = st[hh * hd:(hh + 1) * hd]
                    q[head * 2 * hd + hd:(head + 1) * 2 * hd] = st[q_row + hh * hd:q_row + (hh + 1) * hd]
                k[p * kv_row:(p + 1) * kv_row] = st[2 * q_row:2 * q_row + kv_row]
                v[p * kv_row:(p + 1) * kv_row] = st[2 * q_row + kv_row:2 * q_row + 2 * kv_row]
                qn += read(p, base + "q_norm.weight")
                kn += read(p, base + "k_norm.weight")
            g.update({base + "q_proj.weight": q, base + "k_proj.weight": k, base + "v_proj.weight": v, base + "q_norm.weight": qn, base + "k_norm.weight": kn,
                      base + "o_proj.weight": columns(base + "o_proj.weight", H, heads * hd)})
        else:
            base, KHs, VHs = layer + "linear_attn.", KH // S, VH // S
            kd, vd, KD, VD = KHs * dd, VHs * dd, KH * dd, VH * dd
            C, CC = 2 * kd + vd, 2 * KD + VD
            qkv, conv = np.zeros((CC, H), np.float32), np.zeros((CC, W), np.float32)
            z, b, a_ = np.zeros((VD, H), np.float32), np.zeros((VH, H), np.float32), np.zeros((VH, H), np.float32)
            nw, a_log, dt = np.zeros(dd, np.float32), [], []
            for p in range(S):  # a share's rows [q | k | v | z | b | a] and its q | k | v channels of the convolution
                st, cw = read(p, base + "in_proj").reshape(-1, H), read(p, base + "conv1d.weight").reshape(-1, W)
                for to, frm, count in ((p * kd, 0, kd), (KD + p * kd, kd, kd), (2 * KD + p * vd, 2 * kd, vd)):
                    qkv[to:to + count] = st[frm:frm + count]
                    conv[to:to + count] = cw[frm:frm + count]
                z[p * vd:(p + 1) * vd] = st[C:C + vd]
                b[p * VHs:(p + 1) * VHs] = st[C + vd:C + vd + VHs]
                a_[p * VHs:(p + 1) * VHs] = st[C + vd + VHs:C + vd + 2 * VHs]
                nw += read(p, base + "norm.weight")
                a_log.append(read(p, base + "A_log"))
                dt.append(read(p, base + "dt_bias"))
            g.update({base + "in_proj_qkv.weight": qkv, base + "in_proj_z.weight": z, base + "in_proj_b.weight": b, base + "in_proj_a.weight": a_,
                      base + "conv1d.weight": conv, base + "out_proj.weight": columns(base + "out_proj.weight", H, VD), base + "norm.weight": nw,
                      base + "A_log": np.concatenate(a_log), base + "dt_bias": np.concatenate(dt)})
        for name, x in g.items():
            out["decoder." + name] = np.ascontiguousarray(x.reshape(shapes[name]))
    return out


def _cut(ids, image_token, rows):
    """The prefix's length: at most `rows`, ending on a text token (an image's run is never cut)."""
    n = min(int(rows), ids.size)
    while n > 0 and ids[n - 1] == image_token:
        n -= 1
    return n


def _runs(is_image):
    return int(np.count_nonzero(np.diff(np.concatenate([[0], is_image.astype(np.int8)])) == 1))


def engine(a):
    from safetensors.numpy import save_file

    from flashrt_train import lm
    from flashrt_train.lm import serve, vision

    with open(os.path.join(a.model, "config.json")) as f:
        image_token = int(json.load(f)["image_token_id"])
    paths = sorted(glob.glob(os.path.join(a.run, "trajectories", "*.npz")))
    if a.trajectory:
        paths = [p for p in paths if os.path.basename(p).startswith(a.trajectory)]
    chosen = None
    for path in sorted(paths, key=lambda p: int(np.load(p)["ids"].size)):
        t = np.load(path)
        ids = t["ids"].astype(np.int64)
        n = _cut(ids, image_token, a.rows)
        generated = int(t["prompt"]) + np.flatnonzero(t["mask"].astype(bool))
        if _runs(ids[:n] == image_token) >= (1 if a.trajectory else 2) and np.count_nonzero(generated < n) > 0:
            chosen = (path, t, n)
            break
    if chosen is None:
        sys.exit("no trajectory with images and generated tokens in its first rows")
    path, t, n = chosen
    ids = t["ids"].astype(np.int64)[:n]
    generated = int(t["prompt"]) + np.flatnonzero(t["mask"].astype(bool))
    generated = generated[generated < n]
    scoring = generated - 1  # token j is scored by row j - 1
    images_in = _runs(ids == image_token)
    frames = [np.asarray(f) for f in list(t["frames"])[:images_in]]
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    decoder = lm.Decoder(a.model, 1, (n + 16 + 255) // 256 * 256, a.profile, devices, layers=a.layers)
    tower = vision.Tower(a.model, devices[0] if devices else 0)
    images = tower.encode(frames, decoder.embed_dtype, "bf16")

    def as_f32(x):  # bf16 codes (a bf16 decoder's) or fp32 values
        return (x.astype(np.uint32) << np.uint32(16)).view(np.float32) if x.dtype == np.uint16 else x.astype(np.float32)
    native = np.concatenate([as_f32(im.embeds) for im in images])
    if a.image_rows:  # another tower's image rows (a host's file's image_embeds) in place of the native tower's
        from safetensors.numpy import load_file as load

        given, at, placed = load(a.image_rows)["image_embeds"].astype(np.float32), 0, []
        print(f"the image rows of {os.path.basename(a.image_rows)} against the native tower's: rel-L2 {_rel(given, native):.3e} "
              f"(after rounding to the decoder's dtype {_rel(as_f32(vision.bf16_codes(given)) if decoder.embed_dtype == np.uint16 else given, native):.3e})", flush=True)
        for im in images:
            part = given[at:at + im.embeds.shape[0]]
            at += im.embeds.shape[0]
            placed.append(serve.Image(np.ascontiguousarray(vision.bf16_codes(part).reshape(part.shape) if decoder.embed_dtype == np.uint16 else part), im.grid))
        images = placed
    rows, _, count = serve.prompt_rows(0, ids, 0, 0, image_token, decoder.hidden, lambda i: images[i])
    update = lm.Update(decoder, a.chunk, a.stride)
    targets = np.append(ids[1:], ids[-1])
    lp, _ = update.forward(rows, targets, None)
    w = np.float32(1.0 / scoring.size)
    dense = np.zeros(n, dtype=np.float32)
    dense[scoring] = w
    values = (w * np.exp(lp[scoring].astype(np.float64)) - w).astype(np.float32)  # (p - 1) / N at the sampled token
    layers = [int(x) for x in a.decoder_grads.split(",")] if a.decoder_grads else []
    dump = a.out + ".grads"
    if layers:
        os.makedirs(dump, exist_ok=True)
        os.environ["FRT_TRAIN_LM_DUMP_GRADS"], os.environ["FRT_TRAIN_LM_DUMP_GRADS_LAYERS"] = dump, a.decoder_grads
    update.backward(dense, scoring.astype(np.int32), targets[scoring], values, keep=False)
    os.environ.pop("FRT_TRAIN_LM_DUMP_GRADS", None)
    adjoint = update.adjoint()
    image_rows = np.flatnonzero(ids == image_token)
    tower.vision.zero()
    tower.backward(frames, np.ascontiguousarray(adjoint[image_rows]), "bf16")
    pixels = vision.round_bf16(np.concatenate([tower.processor.patches(f) for f in frames]))
    grids = np.asarray([[1, *tower.processor.grid(*f.shape[:2])] for f in frames], dtype=np.int64)
    out = {"input_ids": ids, "position_ids": np.concatenate([np.arange(n, dtype=np.int64)[None], rows.pos]), "image_rows": image_rows.astype(np.int64),
           "pixel_values": pixels.astype(np.float32), "image_grid_thw": grids, "scoring": scoring.astype(np.int64), "targets": targets,
           "loss": np.asarray([-float((w * lp[scoring].astype(np.float64)).sum())], dtype=np.float32), "log_probs": lp[scoring].astype(np.float32),
           "adjoint": adjoint, "image_embeds": np.concatenate([as_f32(im.embeds) for im in images])}
    for name, shape in _visual_shapes(a.model).items():
        g = tower.vision.gradient(name)
        if g is not None:
            out["grad." + name] = g.reshape(shape)
    if layers:
        out.update(_decoder_grads(dump, a.model, layers, max(len(devices), 1)))
        for f in glob.glob(os.path.join(dump, "*.f32")):
            os.remove(f)
        os.rmdir(dump)
    save_file(out, a.out, metadata={"source": "engine", "trajectory": os.path.basename(path), "profile": a.profile, "layers": str(a.layers)})
    print(f"{os.path.basename(path)}: the first {n} rows ({count} images, {image_rows.size} image rows, {scoring.size} generated tokens); loss {float(out['loss'][0]):+.6f}; "
          f"adjoint rms: image rows {float(np.sqrt((adjoint[image_rows] ** 2).mean())):.3e}, all rows {float(np.sqrt((adjoint ** 2).mean())):.3e}; "
          f"{sum(1 for k in out if k.startswith('grad.'))} tower gradients, {sum(1 for k in out if k.startswith('decoder.'))} decoder ones -> {a.out}", flush=True)


def _rel(x, ref):
    x, ref = x.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    d = float(np.linalg.norm(ref))
    return float(np.linalg.norm(x - ref)) / d if d else float("nan")


def _cos(x, ref):
    x, ref = x.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    return float(x @ ref) / max(float(np.linalg.norm(x) * np.linalg.norm(ref)), 1e-300)


def _load(path):  # every key but the decoder's gradients (compared a parameter at a time)
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        return {k: f.get_tensor(k) for k in f.keys() if not k.startswith("decoder.")}


def compare(a):
    ref = _load(a.files[0])
    image_rows = ref["image_rows"]
    text = np.setdiff1d(np.arange(ref["input_ids"].size), image_rows)
    names = sorted(k for k in ref if k.startswith("grad."))
    print(f"reference {os.path.basename(a.files[0])}: loss {float(ref['loss'][0]):+.6f}, {ref['input_ids'].size} rows, {image_rows.size} image rows, {len(names)} tower gradients")
    for path in a.files[1:]:
        t = _load(path)
        for key in ("input_ids", "image_rows", "scoring", "targets"):
            if not np.array_equal(t[key], ref[key]):
                sys.exit(f"{path}: {key} is not the reference's")
        if not all(k in t for k in names):  # (a host given its image rows has no tower gradients)
            print(f"{os.path.basename(path)}: loss {float(t['loss'][0]):+.6f} ({float(t['loss'][0]) - float(ref['loss'][0]):+.2e}); log-probabilities rel-L2 {_rel(t['log_probs'], ref['log_probs']):.3e}; "
                  f"adjoint rel-L2: image rows {_rel(t['adjoint'][image_rows], ref['adjoint'][image_rows]):.3e} (cos {_cos(t['adjoint'][image_rows], ref['adjoint'][image_rows]):.6f}), "
                  f"text rows {_rel(t['adjoint'][text], ref['adjoint'][text]):.3e} (cos {_cos(t['adjoint'][text], ref['adjoint'][text]):.6f}); no tower gradients")
            _compare_decoder(a.files[0], path, ref, t, text)
            continue
        all_ref = np.concatenate([ref[k].astype(np.float64).ravel() for k in names])
        all_got = np.concatenate([t[k].astype(np.float64).ravel() for k in names])
        print(f"{os.path.basename(path)}: loss {float(t['loss'][0]):+.6f} ({float(t['loss'][0]) - float(ref['loss'][0]):+.2e}); log-probabilities rel-L2 {_rel(t['log_probs'], ref['log_probs']):.3e}; "
              f"adjoint rel-L2: image rows {_rel(t['adjoint'][image_rows], ref['adjoint'][image_rows]):.3e} (cos {_cos(t['adjoint'][image_rows], ref['adjoint'][image_rows]):.6f}), "
              f"text rows {_rel(t['adjoint'][text], ref['adjoint'][text]):.3e}; tower gradients rel-L2 {_rel(all_got, all_ref):.3e} (cos {_cos(all_got, all_ref):.6f}, "
              f"norm {np.linalg.norm(all_got):.5e} / {np.linalg.norm(all_ref):.5e})")
        blocks = {}
        for k in names:
            part = k.split(".")
            key = ".".join(part[1:3]) if part[1] == "blocks" else part[1]
            blocks.setdefault(key, []).append(k)
        line = []
        for key in sorted(blocks, key=lambda s: (not s.startswith("blocks"), int(s.split(".")[1]) if s.startswith("blocks") else 0, s)):
            r = np.concatenate([ref[k].astype(np.float64).ravel() for k in blocks[key]])
            g = np.concatenate([t[k].astype(np.float64).ravel() for k in blocks[key]])
            line.append(f"{key} {_rel(g, r):.2e}")
        print("  by part: " + ", ".join(line))
        worst = sorted(((_rel(t[k], ref[k]), k) for k in names), reverse=True)[:5]
        print("  farthest: " + ", ".join(f"{k[5:]} {r:.2e}" for r, k in worst))
        _compare_decoder(a.files[0], path, ref, t, text)


def _compare_decoder(ref_path, path, ref, t, text):
    """The decoder layers' gradients both files have (read a parameter at a time), and the token embeddings' gradient
    of the text rows' adjoint."""
    from safetensors import safe_open

    ids = ref["input_ids"][text]
    tokens, at = np.unique(ids, return_inverse=True)

    def embedding(f):  # the rows' adjoint summed by token: the embedding table's gradient at the tokens the rows have
        g = np.zeros((tokens.size, f["adjoint"].shape[1]))
        np.add.at(g, at, f["adjoint"][text].astype(np.float64))
        return g
    e_ref, e_got = embedding(ref), embedding(t)
    print(f"  token embeddings (of the text rows' adjoint, {tokens.size} tokens): rel-L2 {_rel(e_got, e_ref):.3e} (cos {_cos(e_got, e_ref):.6f}, "
          f"norm {np.linalg.norm(e_got):.4e} / {np.linalg.norm(e_ref):.4e})")
    with safe_open(ref_path, "np") as fr, safe_open(path, "np") as ft:
        mine = set(ft.keys())
        names = sorted((k for k in fr.keys() if k.startswith("decoder.") and k in mine), key=lambda k: (int(k.split(".")[2]), k))
        if not names:
            return
        sums = {}  # a parameter's |ref|^2, |got|^2, got . ref, |got - ref|^2
        for k in names:
            r, g = fr.get_tensor(k).astype(np.float64).ravel(), ft.get_tensor(k).astype(np.float64).ravel()
            sums[k] = np.array([r @ r, g @ g, g @ r, float(((g - r) ** 2).sum())])

    def line(keys):
        rr, gg, gr, dd = sum(sums[k] for k in keys)
        return np.sqrt(dd / rr), gr / np.sqrt(rr * gg), np.sqrt(gg / rr)

    def part(k):
        return "mlp" if ".mlp." in k else "norms" if k.endswith("layernorm.weight") else "mixer"
    layers = {}
    for k in names:
        layers.setdefault(int(k.split(".")[2]), []).append(k)
    rel, cos, ratio = line(names)
    print(f"  decoder gradients of layers {','.join(str(i) for i in layers)}: rel-L2 {rel:.3e} (cos {cos:.6f}, norm ratio {ratio:.4f})")
    for i, keys in layers.items():
        rel, cos, ratio = line(keys)
        by = [f"{kind} {line([k for k in keys if part(k) == kind])[0]:.2e}" for kind in ("mixer", "mlp", "norms") if any(part(k) == kind for k in keys)]
        far = max(keys, key=lambda k: line([k])[0])
        print(f"    layer {i:2d} ({'attention' if any('self_attn' in k for k in keys) else 'deltanet'}): rel-L2 {rel:.3e} (cos {cos:.6f}, norm ratio {ratio:.4f}); "
              f"{', '.join(by)}; farthest {far[len('decoder.'):]} {line([far])[0]:.2e}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--model", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--trajectory", default="")
    e.add_argument("--rows", type=int, default=4096)
    e.add_argument("--devices", default="")
    e.add_argument("--profile", default="fp32_stream")
    e.add_argument("--chunk", type=int, default=256)
    e.add_argument("--layers", type=int, default=0)
    e.add_argument("--stride", type=int, default=0)
    e.add_argument("--image-rows", default="", help="a file whose image_embeds take the place of the native tower's image rows")
    e.add_argument("--decoder-grads", default="", help="decoder layers (comma separated) whose parameters' gradients the file has too")
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    engine(a) if a.what == "engine" else compare(a)


if __name__ == "__main__":
    main()
