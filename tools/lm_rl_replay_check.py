"""What the loop recorded (flashrt_train.lm.rl.rollout --heads k --save-frames) against the same trajectories given
again and scored, without a host: the forward an update runs over a trajectory.

  lm_rl_replay_check.py --model DIR --run DIR [--devices 0,1] [--profile fp32_stream] [--rows 256] [--limit 3]
                        [--max-tokens 40000] [--vision native|host] [--pixel-dtype bf16] [--save DIR]

A trajectory's tokens are given to an empty session `--rows` at a time, its frames through the image tower again,
and every row scored (Decoder.score): the log-probability of each generated token against the one its draw recorded,
and the log-probabilities at the recorded heads' tokens (Decoder.score_at) against the heads'. With the tower the
run used both are the same bits: a row's result is a function of the row and what its session holds. With another
tower (--vision) the differences are that tower's against the run's.

Next to them, what an update that centers its scores computes per generated token from the two heads: the sampler's
and the scored head masses, the tail ratio rho = (1 - q_mass) / (1 - p_mass), the residual q - rho p (zero when the
heads are the same bits) and the centering term sum(residual * log p).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve, vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_score_check import piece  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--profile", default="fp32_stream")
    ap.add_argument("--devices", default="")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=40000)
    ap.add_argument("--vision", default="native", choices=["native", "host"])
    ap.add_argument("--pixel-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--save", default="", help="a directory: every trajectory's scored log-probabilities of its generated tokens (and heads), by file name")
    a = ap.parse_args()
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    with open(os.path.join(a.model, "config.json")) as f:
        image_token = int(json.load(f)["image_token_id"])
    chosen = []
    for path in sorted(glob.glob(os.path.join(a.run, "trajectories", "*.npz"))):
        t = np.load(path)
        if "frames" in t and t["ids"].size <= a.max_tokens:
            chosen.append(path)
        if len(chosen) == a.limit:
            break
    if not chosen:
        sys.exit("no trajectory with frames within --max-tokens")
    longest = max(int(np.load(p)["ids"].size) for p in chosen)
    if a.vision == "host":  # the host's libraries first: loaded after the decoder's they do not resolve
        import torch  # noqa: F401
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
        tower = vision.Tower(a.model, devices[0] if devices else 0)

        def encode(frames):
            return tower.encode(list(frames), decoder.embed_dtype, a.pixel_dtype)

    recorded_with = "host"  # runs from before the loop had the native tower say nothing: theirs was the host's
    if os.path.exists(os.path.join(a.run, "summary.json")):
        with open(os.path.join(a.run, "summary.json")) as f:
            recorded_with = json.load(f).get("vision", "host")
    same_tower = recorded_with == a.vision
    print(f"profile {a.profile}, shares {decoder.shares}, tower {a.vision} (the run's: {recorded_with}), {len(chosen)} trajectories, {a.rows} rows a call")
    failures = 0
    for path in chosen:
        t = np.load(path)
        ids, prompt, mask, recorded = t["ids"].astype(np.int64), int(t["prompt"]), t["mask"].astype(bool), t["log_probs"]
        images = encode(t["frames"])
        decoder.reset(0)
        rows, _, _ = serve.prompt_rows(0, ids, 0, 0, image_token, decoder.hidden, lambda i: images[i])
        generated = prompt + np.flatnonzero(mask)  # indices into ids; token j is scored by row j - 1
        heads = "head_ids" in t
        k = t["head_ids"].shape[1] if heads else 0
        at_ids = np.full((ids.size, max(k, 1)), -1, dtype=np.int64)
        if heads:
            at_ids[generated - 1] = t["head_ids"]
        targets = np.append(ids[1:], ids[-1])
        scored = np.empty(ids.size, dtype=np.float32)
        scored_heads = np.empty((ids.size, max(k, 1)), dtype=np.float32)
        for lo in range(0, ids.size, a.rows):
            hi = min(ids.size, lo + a.rows)
            scored[lo:hi] = decoder.score([piece(rows, lo, hi)], targets[lo:hi])
            if heads and (at_ids[lo:hi] >= 0).any():
                scored_heads[lo:hi] = decoder.score_at(at_ids[lo:hi])
        lp, lq = scored[generated - 1], recorded[mask]
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            np.savez(os.path.join(a.save, os.path.basename(path)), log_probs=lp, recorded=lq, **({"head_log_probs": scored_heads[generated - 1]} if heads else {}))
        same = int((lp.view(np.uint32) == lq.view(np.uint32)).sum())
        d = np.abs(lp.astype(np.float64) - lq)
        line = f"{os.path.basename(path)}: {ids.size} rows, {len(images)} frames, {generated.size} generated; log-probabilities {same} of {generated.size} the same bits (mean |d| {d.mean():.5f}, max {d.max():.4f})"
        ok = same == generated.size
        if heads:
            ph, qh = scored_heads[generated - 1], t["head_log_probs"]
            head_same = int((ph.view(np.uint32) == qh.view(np.uint32)).sum())
            p, q = np.exp(ph.astype(np.float64)), np.exp(qh.astype(np.float64))
            p_mass, q_mass = p.sum(-1), q.sum(-1)
            rho = np.maximum(1 - q_mass, 1e-6) / np.maximum(1 - p_mass, 1e-6)
            residual = q - rho[:, None] * p
            centering = (residual * ph).sum(-1)
            line += (f"; heads {head_same} of {ph.size} the same bits (mean |d| {np.abs(ph.astype(np.float64) - qh).mean():.5f}); head mass sampler {q_mass.mean():.5f} "
                     f"scored {p_mass.mean():.5f}; rho - 1 mean |.| {np.abs(rho - 1).mean():.2e}; residual max |.| {np.abs(residual).max():.2e}; centering term mean |.| "
                     f"{np.abs(centering).mean():.2e}")
            ok = ok and head_same == ph.size
        if not same_tower:
            line = "note  " + line  # a run recorded with another tower: the reading is the towers' difference
        else:
            line = ("ok    " if ok else "FAIL  ") + line
            failures += not ok
        print(line, flush=True)
    print("all ok" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
