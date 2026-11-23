"""The gradient of a trajectory's loss at its image rows and through the image tower, from the engine, written down
for a host's autograd to be read against. The tower's own backward is read against fp64 given an adjoint; this reads
the adjoint the decoder hands it, on the real model and a recorded trajectory.

  lm_tower_check.py engine --model DIR --run RUN [--trajectory NAME] [--rows 4096] [--devices 0,1] [--layers N] [--stride K] --out FILE
  lm_tower_check.py compare REFERENCE FILE [FILE ...]

engine: the trajectory's first --rows rows (ended on a text token), the loss -(1/N) sum log p(token) over the N
generated tokens among them (a REINFORCE term of advantage 1), scored by the update's forward (the fp32_stream
profile), its backward, the adjoint of every input row, and the native tower's backward from the image rows' part
(the pixel values rounded to bf16 first, as a trainer given bf16 pixel values computes). Without --trajectory: the
shortest of the run's trajectories with two images or more in those rows. --layers N: the decoder's first N layers
only, then its final norm and head (a host given the same --layers computes the same model): where along the depth
a distance grows. --stride K: the update's stride (the stream kept at every K-th layer, in host memory; less device
memory, the same bits).
The file (safetensors): input_ids [n], position_ids [4, n] (text, t, h, w), image_rows, pixel_values [patches,
inputs] fp32 (as the tower took them), image_grid_thw [images, 3], scoring (the rows whose next token was generated),
targets [n], loss [1], log_probs [scoring], adjoint [n, hidden] fp32, grad.<tower parameter> fp32 in its shape.
A host's file (tools/hosts/transformers/tower_grads_qwen3_5.py) has the same keys.

compare: every file against the reference (a host's fp32 run): the loss, the scored log-probabilities, the adjoint
of the image rows and of the text rows, the tower's gradients (all together, by block, the farthest parameters), as
rel-L2 and cosine. A run of a lower precision beside the engine (the host's own bf16 forms) is the scale a distance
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

    from flashrt_train import lm, lm_serve, lm_vision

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
    tower = lm_vision.Tower(a.model, devices[0] if devices else 0)
    images = tower.encode(frames, decoder.embed_dtype, "bf16")
    rows, _, count = lm_serve.prompt_rows(0, ids, 0, 0, image_token, decoder.hidden, lambda i: images[i])
    update = lm.Update(decoder, a.chunk, a.stride)
    targets = np.append(ids[1:], ids[-1])
    lp, _ = update.forward(rows, targets, None)
    w = np.float32(1.0 / scoring.size)
    dense = np.zeros(n, dtype=np.float32)
    dense[scoring] = w
    values = (w * np.exp(lp[scoring].astype(np.float64)) - w).astype(np.float32)  # (p - 1) / N at the sampled token
    update.backward(dense, scoring.astype(np.int32), targets[scoring], values, keep=False)
    adjoint = update.adjoint()
    image_rows = np.flatnonzero(ids == image_token)
    tower.vision.zero()
    tower.backward(frames, np.ascontiguousarray(adjoint[image_rows]), "bf16")
    pixels = lm_vision.round_bf16(np.concatenate([tower.processor.patches(f) for f in frames]))
    grids = np.asarray([[1, *tower.processor.grid(*f.shape[:2])] for f in frames], dtype=np.int64)
    out = {"input_ids": ids, "position_ids": np.concatenate([np.arange(n, dtype=np.int64)[None], rows.pos]), "image_rows": image_rows.astype(np.int64),
           "pixel_values": pixels.astype(np.float32), "image_grid_thw": grids, "scoring": scoring.astype(np.int64), "targets": targets,
           "loss": np.asarray([-float((w * lp[scoring].astype(np.float64)).sum())], dtype=np.float32), "log_probs": lp[scoring].astype(np.float32),
           "adjoint": adjoint}
    for name, shape in _visual_shapes(a.model).items():
        g = tower.vision.gradient(name)
        if g is not None:
            out["grad." + name] = g.reshape(shape)
    save_file(out, a.out, metadata={"source": "engine", "trajectory": os.path.basename(path), "profile": a.profile, "layers": str(a.layers)})
    print(f"{os.path.basename(path)}: the first {n} rows ({count} images, {image_rows.size} image rows, {scoring.size} generated tokens); loss {float(out['loss'][0]):+.6f}; "
          f"adjoint rms: image rows {float(np.sqrt((adjoint[image_rows] ** 2).mean())):.3e}, all rows {float(np.sqrt((adjoint ** 2).mean())):.3e}; "
          f"{sum(1 for k in out if k.startswith('grad.'))} tower gradients -> {a.out}", flush=True)


def _rel(x, ref):
    x, ref = x.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    d = float(np.linalg.norm(ref))
    return float(np.linalg.norm(x - ref)) / d if d else float("nan")


def _cos(x, ref):
    x, ref = x.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    return float(x @ ref) / max(float(np.linalg.norm(x) * np.linalg.norm(ref)), 1e-300)


def compare(a):
    from safetensors.numpy import load_file

    ref = load_file(a.files[0])
    image_rows = ref["image_rows"]
    text = np.setdiff1d(np.arange(ref["input_ids"].size), image_rows)
    names = sorted(k for k in ref if k.startswith("grad."))
    print(f"reference {os.path.basename(a.files[0])}: loss {float(ref['loss'][0]):+.6f}, {ref['input_ids'].size} rows, {image_rows.size} image rows, {len(names)} tower gradients")
    for path in a.files[1:]:
        t = load_file(path)
        for key in ("input_ids", "image_rows", "scoring", "targets"):
            if not np.array_equal(t[key], ref[key]):
                sys.exit(f"{path}: {key} is not the reference's")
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
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    engine(a) if a.what == "engine" else compare(a)


if __name__ == "__main__":
    main()
