"""An update's forward and backward over recorded trajectories, one at a time, without a host: what the forward scores
against what the rollout recorded, and how long each takes.

  lm_update_check.py --model DIR --run DIR [--devices 0,1] [--profile fp32_stream] [--chunk 256] [--stride 8]
                     [--limit 1] [--max-tokens 12000] [--min-tokens 0] [--vision native|host] [--pixel-dtype bf16] [--keep]
                     [--twice]

A trajectory of the loop (flashrt_train.lm_rl.rollout --heads k --save-frames) is given to lm.Update's forward
`--chunk` rows a call: the log-probabilities of its generated tokens and of the recorded heads' tokens are compared
with the recorded ones (the same bits with the run's tower). The loss's terms are made by flashrt_train.lm_rl.loss
with the trajectory alone in its batch and an advantage of one, and the backward runs through every layer; without
--keep each group of gradients is freed when it is whole and only its squares are counted (a model whose gradients
do not fit its devices). FRT_TRAIN_LM_UPDATE_REPORT=1 makes the library print the backward's time by kind of piece.

--stride k keeps the input of every k-th layer in host memory and computes each span of k layers again in the
backward (0: every boundary kept on the first device, which bounds --max-tokens by its memory).

--twice runs each trajectory's forward and backward a second time: the scores and the gradient's squares must be the
same bits (the devices run the shares at once; a race between them shows here first).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from flashrt_train import lm, lm_serve, lm_vision
from flashrt_train.lm_rl import loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--profile", default="fp32_stream")
    ap.add_argument("--devices", default="")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--min-tokens", type=int, default=0)
    ap.add_argument("--vision", default="native", choices=["native", "host"])
    ap.add_argument("--pixel-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--twice", action="store_true")
    a = ap.parse_args()
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    with open(os.path.join(a.model, "config.json")) as f:
        image_token = int(json.load(f)["image_token_id"])
    chosen = []
    for path in sorted(glob.glob(os.path.join(a.run, "trajectories", "*.npz")), key=lambda p: int(np.load(p)["ids"].size)):
        t = np.load(path)
        if "frames" in t and "head_ids" in t and a.min_tokens <= t["ids"].size <= a.max_tokens:
            chosen.append(path)
        if len(chosen) == a.limit:
            break
    if not chosen:
        sys.exit("no trajectory with frames and heads within the token bounds")
    if a.vision == "host":  # the host's libraries first: loaded after the decoder's they do not resolve
        import torch  # noqa: F401
    longest = max(int(np.load(p)["ids"].size) for p in chosen)
    decoder = lm.Decoder(a.model, 1, (longest + 16 + 255) // 256 * 256, a.profile, devices)
    if a.vision == "host":
        import torch
        from PIL import Image as Picture

        from flashrt_train.hosts.transformers.qwen3_5_vision import VisionTower

        host = VisionTower(a.model, device=f"cuda:{devices[0] if devices else 0}")
        pixels = torch.bfloat16 if a.pixel_dtype == "bf16" else torch.float32

        def encode(frames):
            return host.encode([Picture.fromarray(f) for f in frames], decoder.embed_dtype, pixels)
    else:
        tower = lm_vision.Tower(a.model, devices[0] if devices else 0)

        def encode(frames):
            return tower.encode(list(frames), decoder.embed_dtype, a.pixel_dtype)

    update = lm.Update(decoder, a.chunk, a.stride)
    print(f"profile {a.profile}, shares {decoder.shares}, tower {a.vision}, chunks of {a.chunk} rows, stride {a.stride}, "
          f"gradients {'kept' if a.keep else 'freed as settled'}")
    for path in chosen:
        t = np.load(path)
        ids, prompt, mask = t["ids"].astype(np.int64), int(t["prompt"]), t["mask"].astype(bool)
        images = encode(t["frames"])
        rows, _, _ = lm_serve.prompt_rows(0, ids, 0, 0, image_token, decoder.hidden, lambda i: images[i])
        generated = prompt + np.flatnonzero(mask)  # indices into ids; token j is scored by row j - 1
        scoring = generated - 1
        k = t["head_ids"].shape[1]
        at_ids = np.full((ids.size, k), -1, dtype=np.int64)
        at_ids[scoring] = t["head_ids"]
        targets = np.append(ids[1:], ids[-1])
        t0 = time.time()
        lp, lph = update.forward(rows, targets, at_ids)
        forward = time.time() - t0
        recorded, recorded_heads = t["log_probs"][mask], t["head_log_probs"]
        same = int((lp[scoring].view(np.uint32) == recorded.view(np.uint32)).sum())
        head_same = int((lph[scoring].view(np.uint32) == recorded_heads.view(np.uint32)).sum())
        terms = loss.head_terms(lp[scoring], lph[scoring], recorded, recorded_heads, ids[generated], t["head_ids"], np.ones(generated.size), generated.size)
        dense = np.zeros(ids.size, dtype=np.float32)
        dense[scoring] = terms.dense
        t0 = time.time()
        update.backward(dense, scoring[terms.rows], terms.tokens, terms.values, keep=a.keep)
        backward = time.time() - t0
        squares = update.squares()  # (and cleared)
        norm = float(np.sqrt(squares))
        given = np.abs(update.adjoint()[ids == image_token]).mean() if (ids == image_token).any() else 0.0
        print(f"{os.path.basename(path)}: {ids.size} rows, {len(images)} frames, {generated.size} generated; forward {forward:.1f} s ({ids.size / forward:.0f} rows/s): "
              f"log-probabilities {same} of {generated.size} the same bits, heads {head_same} of {recorded_heads.size}; loss {terms.loss:+.5f}; backward {backward:.1f} s "
              f"({ids.size / backward:.0f} rows/s); gradient norm {norm:.4f}; image rows' adjoint mean |.| {given:.3e}", flush=True)
        if a.keep:
            update.zero()
        if a.twice:
            first_squares = squares
            lp2, lph2 = update.forward(rows, targets, at_ids)
            update.backward(dense, scoring[terms.rows], terms.tokens, terms.values, keep=a.keep)
            again = update.squares()
            same = np.array_equal(lp2.view(np.uint32), lp.view(np.uint32)) and np.array_equal(lph2.view(np.uint32), lph.view(np.uint32)) and again == first_squares
            print(f"{'ok  ' if same else 'FAIL'}  twice: the scores and the gradient's squares the same bits ({again!r} against {first_squares!r})", flush=True)
            if a.keep:
                update.zero()


if __name__ == "__main__":
    main()
