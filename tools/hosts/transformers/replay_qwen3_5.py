"""A recorded trajectory replayed through the serving path: the host's vision tower, the serving loop's position rule,
the binding and the native decoder, against the trainer's log-probabilities.

  replay_qwen3_5.py <checkpoint dir> <trajectory.safetensors> <pixels.pt> [--devices 0,1] [--profile fp32_stream]

<trajectory.safetensors>: input_ids [n], position_ids [4, n], image_rows, image_embeds [m, hidden] (what the trainer's
language model received), trainer_log_probs [n] (log p(token t+1 | <= t) at row t), generated [n] (token t+1 was
sampled). <pixels.pt>: a dict with multi_modal_inputs {pixel_values, image_grid_thw} of the same trajectory.
Reports: the tower's embeddings against the recorded ones, the rule's positions against the recorded ones, and the
decoder's log-probabilities of the sampled tokens against the trainer's. When <pixels.pt> is a rollout's record of the
trajectory (prompts, responses, response_mask, rollout_log_probs), also what the rollout recorded against the trainer's
and against this replay: a rollout served by this decoder from the same image rows recorded this replay's values.
"""
import argparse

import numpy as np
import torch
from safetensors.numpy import load_file

from flashrt_train import lm
from flashrt_train.lm import serve
from flashrt_train.hosts.transformers.qwen3_5_vision import VisionTower


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("trajectory")
    ap.add_argument("pixels")
    ap.add_argument("--devices", default="")
    ap.add_argument("--profile", default="fp32_stream")
    ap.add_argument("--rows", type=int, default=256)
    a = ap.parse_args()
    t = load_file(a.trajectory)
    ids = t["input_ids"].astype(np.int64)
    n = ids.size
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    decoder = lm.Decoder(a.checkpoint, 1, (n + 255) // 256 * 256, a.profile, devices)
    tower = VisionTower(a.checkpoint, device=f"cuda:{devices[0] if devices else 0}")
    record = torch.load(a.pixels, map_location="cpu", weights_only=False)
    mm = record["multi_modal_inputs"]
    images = tower.encode_pixels(mm["pixel_values"].float(), mm["image_grid_thw"], decoder.embed_dtype)
    got = np.concatenate([i.embeds for i in images]).astype(np.float32)
    want = t["image_embeds"].astype(np.float32)
    print(f"image rows: {got.shape[0]} of {len(images)} images; the tower's against the recorded: relative {np.linalg.norm(got - want) / np.linalg.norm(want):.3e}")
    rows, position, count = serve.prompt_rows(0, ids, 0, 0, tower.image_token, decoder.hidden, lambda i: images[i])
    recorded = t["position_ids"][-3:].astype(np.int64)
    print(f"positions: {int((rows.pos != recorded).sum())} of {rows.pos.size} differ from the recorded; {count} images placed")
    targets = np.append(ids[1:], ids[-1])
    out = np.empty(n, dtype=np.float32)
    for a0 in range(0, n, a.rows):
        b0 = min(n, a0 + a.rows)
        piece = lm.Rows(0, rows.ids[a0:b0], rows.pos[:, a0:b0])
        at = rows.embed_at[a0:b0]
        inside = at >= 0
        if inside.any():
            low, high = int(at[inside].min()), int(at[inside].max())
            piece.embeds, piece.embed_at = rows.embeds[low : high + 1], np.where(inside, at - low, -1).astype(np.int32)
        out[a0:b0] = decoder.score([piece], targets[a0:b0])
    sampled = t["generated"].astype(bool)
    d = np.abs(out[sampled] - t["trainer_log_probs"][sampled].astype(np.float32))
    print(f"engine - trainer     tokens {int(sampled.sum())}  mean |d| {d.mean():.5f}  p50 {np.median(d):.5f}  p99 {np.quantile(d, 0.99):.4f}  max {d.max():.3f}")
    if "rollout_log_probs" in record:
        n_prompt, n_response = int(record["prompts"].numel()), int(record["responses"].numel())
        mask = record["response_mask"][:n_response].bool().numpy()
        at = n_prompt - 1 + np.nonzero(mask)[0]  # the row whose target is response token j
        recorded_lp = record["rollout_log_probs"][:n_response].float().numpy()[mask]
        d = np.abs(recorded_lp - t["trainer_log_probs"][at].astype(np.float32))
        print(f"rollout - trainer    tokens {at.size}  mean |d| {d.mean():.5f}  p50 {np.median(d):.5f}  p99 {np.quantile(d, 0.99):.4f}  max {d.max():.3f}")
        d = np.abs(recorded_lp - out[at])
        print(f"rollout - this replay  tokens {at.size}  the same {int((d == 0).sum())}  mean |d| {d.mean():.5f}  p99 {np.quantile(d, 0.99):.4f}  max {d.max():.3f}")
        turn = np.nonzero(mask & ~np.concatenate([[False], mask[:-1]]))[0]  # a turn's first generated token
        per_turn = [float(np.abs(record["rollout_log_probs"][:n_response].float().numpy()[b:e][mask[b:e]] - out[n_prompt - 1 + b : n_prompt - 1 + e][mask[b:e]]).mean())
                    for b, e in zip(turn, list(turn[1:]) + [n_response])]
        print("  by turn, mean |d| rollout - replay: " + " ".join(f"{x:.4f}" for x in per_turn[:24]))


if __name__ == "__main__":
    main()
