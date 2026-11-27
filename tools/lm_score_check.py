"""What a rollout records against what a replay scores, on a checkpoint, without a host.

  lm_score_check.py <checkpoint dir> [--profile fp32_stream] [--devices 0,1] [--prompt 300] [--tokens 200]
                    [--drafts 3] [--rows 256] [--trajectory t.safetensors]

A stream is generated after a prompt (decode steps of one row, verify steps with the draft head's rows), the
log-probability of every sampled token recorded as a rollout records it. Then the prompt and the generated tokens are
given to an empty session `--rows` at a time and scored (Decoder.score), as whoever replays the rollout does: a
trainer's forward over the whole trajectory, or a check of what was recorded. The two must be the same bits: a row's
result is a function of the row and what its session holds, not of the call it is computed in. Run for a stream
alone and for two streams stepped together.

The prompt: random tokens around a run of an image token whose rows are random too; with --trajectory, the rows of a
recorded trajectory up to its first sampled token (input_ids, position_ids [4, n], image_rows, image_embeds
[m, hidden], generated [n]).
"""
import argparse
import sys

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve

IMAGE = 7


def synthetic(rng, decoder, length):
    h, w = 4, 6
    ids = [int(t) for t in rng.integers(8, decoder.vocab, length)]
    at = length // 3
    ids[at : at + h * w] = [IMAGE] * (h * w)
    values = rng.standard_normal((h * w, decoder.hidden)).astype(np.float32) * 0.05
    if decoder.embed_dtype == np.uint16:  # bf16 codes of the values
        bits = values.view(np.uint32)
        values = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.asarray(ids, dtype=np.int64), [serve.Image(values, (h, w))], IMAGE


def recorded(path, decoder):
    from safetensors.numpy import load_file

    t = load_file(path)
    first = int(np.nonzero(t["generated"].astype(bool))[0][0])  # row `first`'s target was sampled: the prompt ends with it
    ids = t["input_ids"].astype(np.int64)[: first + 1]
    image_rows = t["image_rows"].astype(np.int64)
    image_rows = image_rows[image_rows <= first]
    token = int(ids[image_rows[0]]) if image_rows.size else -1
    embeds = t["image_embeds"][: image_rows.size]
    embeds = embeds.astype(np.float32) if decoder.embed_dtype == np.float32 else embeds
    # the images: runs of the image token; their grids from the recorded positions (rows of a run share t)
    pos = t["position_ids"][-3:].astype(np.int64)
    images, at = [], 0
    while at < image_rows.size:
        end = at
        while end + 1 < image_rows.size and image_rows[end + 1] == image_rows[end] + 1:
            end += 1
        rows = image_rows[at : end + 1]
        grid = (int(pos[1, rows].max() - pos[1, rows].min() + 1), int(pos[2, rows].max() - pos[2, rows].min() + 1))
        images.append(serve.Image(embeds[at : end + 1], grid))
        at = end + 1
    return ids, images, token


def piece(rows, a, b):
    out = lm.Rows(rows.session, rows.ids[a:b], rows.pos[:, a:b])
    if rows.embed_at is None:
        return out
    at = rows.embed_at[a:b]
    inside = at >= 0
    if inside.any():
        low, high = int(at[inside].min()), int(at[inside].max())
        out.embeds, out.embed_at = rows.embeds[low : high + 1], np.where(inside, at - low, -1).astype(np.int32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--profile", default="fp32_stream")
    ap.add_argument("--devices", default="")
    ap.add_argument("--prompt", type=int, default=300)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--trajectory", default="")
    a = ap.parse_args()
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    rng = np.random.default_rng(5)
    length = a.prompt  # the prompt's length decides the sessions' size
    if a.trajectory:
        from safetensors.numpy import load_file

        length = int(np.nonzero(load_file(a.trajectory)["generated"].astype(bool))[0][0]) + 1
    max_len = (length + a.tokens + 16 + 255) // 256 * 256
    decoder = lm.Decoder(a.checkpoint, 4, max_len, a.profile, devices)
    drafts = a.drafts if decoder.has_draft_head else 0
    if drafts and decoder.shares > 1:
        decoder.set_draft_list(np.arange(decoder.vocab))
    ids, images, image_token = recorded(a.trajectory, decoder) if a.trajectory else synthetic(rng, decoder, length)
    print(f"profile {a.profile}, shares {decoder.shares}, prompt {ids.size} rows ({len(images)} images), {a.tokens} tokens a stream, drafts {drafts}, replay {a.rows} rows a call")
    failures = 0

    def rollout(sessions):
        """The streams of `sessions` after the prompt: (tokens, log-probabilities) each."""
        streams = []
        for s in sessions:
            decoder.reset(s)
            rows, position, _ = serve.prompt_rows(s, ids[:-1], 0, 0, image_token, decoder.hidden, lambda i: images[i])
            for at in range(0, ids.size - 1, a.rows):
                decoder.step([piece(rows, at, min(ids.size - 1, at + a.rows))], [])
            streams.append(lm.Stream(session=s, seed=1000 + s, next=int(ids[-1]), position=position))
        out = [([], []) for _ in sessions]
        while min(len(o[0]) for o in out) < a.tokens:
            for st, o in zip(streams, out):
                st.limit = max(a.tokens - len(o[0]), 1)
            decoder.step([], streams)
            for st, o in zip(streams, out):
                if len(o[0]) < a.tokens:
                    o[0].extend(st.tokens)
                    o[1].extend(st.log_probs)
            decoder.propose(streams, drafts)
        return [(np.asarray(t[: a.tokens], dtype=np.int64), np.asarray(lp[: a.tokens], dtype=np.float32)) for t, lp in out]

    def replay(session, tokens):
        """log p of the generated tokens, the trajectory given again to an empty session."""
        decoder.reset(session)
        whole = np.concatenate([ids, tokens])
        rows, _, _ = serve.prompt_rows(session, whole, 0, 0, image_token, decoder.hidden, lambda i: images[i])
        targets = np.append(whole[1:], whole[-1])
        out = np.empty(whole.size, dtype=np.float32)
        for at in range(0, whole.size, a.rows):
            to = min(whole.size, at + a.rows)
            out[at:to] = decoder.score([piece(rows, at, to)], targets[at:to])
        return out[ids.size - 1 : ids.size - 1 + tokens.size]

    for name, sessions in (("a stream alone", [0]), ("two streams together", [1, 2])):
        for s, (tokens, recorded_lp) in zip(sessions, rollout(sessions)):
            if (tokens == image_token).any():  # a replay would need an image for it: the stream up to there
                cut = int(np.flatnonzero(tokens == image_token)[0])
                tokens, recorded_lp = tokens[:cut], recorded_lp[:cut]
                if cut == 0:
                    print(f"note  {name}, session {s}: the stream's first token is the image token; not replayed")
                    continue
            scored = replay(3, tokens)
            same = int((scored.view(np.uint32) == recorded_lp.view(np.uint32)).sum())
            d = np.abs(scored - recorded_lp)
            ok = same == tokens.size
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'}  {name}, session {s}: recorded == replayed ({same} of {tokens.size} the same bits; mean |d| {d.mean():.5f}, max {d.max():.4f})")
    print("all ok" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
