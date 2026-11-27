"""The serving loop (flashrt_train/lm/serve.py) on a checkpoint, without a host: what it must hold whatever the model.

  lm_serve_check.py <checkpoint dir> [--profile fp32_stream] [--devices 0,1] [--turns 3] [--conversations 4]

Conversations of several turns are scripted from random tokens (with runs of an image token whose embeddings are
random too); every turn's prompt is the last prompt, the answer to it, and new tokens. They are served three ways:
  together   every conversation at once, drafts on, the prompts' rows in pieces next to the decode steps
  alone      one conversation after the other, no drafts
  fresh      every turn of a conversation from an empty server (the whole prompt given again)
and the answers (tokens and log-probabilities) must be the same, bit for bit: a row's result depends neither on what
it is batched with, nor on drafts, nor on how much of the prompt the session already held. It also checks that a
session holds exactly the rows the loop thinks it does, and that later turns were served from what the sessions held.
"""
import argparse
import sys

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve as lm_serve

IMAGE, STOP = 7, 3


def s_evictions(stats):
    return sum(s["evictions"] for s in stats)


def s_freed(stats):
    return sum(s["freed_for_room"] for s in stats)


def script(rng, vocab, hidden, dtype, conversations, turns, text_tokens=9):
    """Per conversation and turn: the tokens added after the previous answer, and the images in them."""
    out = []
    for _ in range(conversations):
        conv = []
        for _ in range(turns):
            text = lambda n: [int(t) for t in rng.integers(8, vocab, n)]
            h, w = int(rng.integers(1, 4)), int(rng.integers(1, 5))
            values = rng.standard_normal((h * w, hidden)).astype(np.float32) * 0.05
            if dtype == np.uint16:  # bf16 codes of the values
                bits = values.view(np.uint32)
                values = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            conv.append((text(int(rng.integers(3, text_tokens))) + [IMAGE] * (h * w) + text(int(rng.integers(2, text_tokens - 2))), lm_serve.Image(values, (h, w))))
        out.append(conv)
    return out


def serve(decoder, plan, order, drafts, budget, fresh=False, pooled=False):
    """Answers per conversation and turn. order: groups of conversations served together."""
    answers = {c: [] for c in range(len(plan))}
    stats = []
    for group in order:
        server = lm_serve.Server(decoder, IMAGE, drafts=drafts, prefill_rows=5, idle_prefill_rows=11)
        prompts = {c: [] for c in group}
        images = {c: [] for c in group}
        ended = set()  # conversations whose answer held the image token: a later prompt would have a placeholder too many
        for turn in range(len(plan[group[0]])):
            requests = {}
            for c in group:
                if c in ended:
                    continue
                added, image = plan[c][turn]
                prompts[c] = prompts[c] + added
                images[c] = images[c] + [image]
                if fresh:
                    server = lm_serve.Server(decoder, IMAGE, drafts=drafts, prefill_rows=5, idle_prefill_rows=11)
                    for s in range(decoder.max_sessions):
                        decoder.reset(s)
                requests[c] = server.submit(prompts[c], budget, stops=[STOP], image=lambda i, c=c: images[c][i], seed=1000 + c)
                if fresh:
                    while not requests[c].done:
                        server.tick()
            while not server.idle():
                server.tick()
            for c in group:
                if c not in requests:
                    continue
                r = requests[c]
                if IMAGE in r.tokens:
                    ended.add(c)
                answers[c].append((list(r.tokens), np.asarray(r.log_probs, dtype=np.float32).tobytes(), r.stop_reason, r.held, r.steps))
                prompts[c] = prompts[c] + r.tokens
                s = r.session
                # with a session per conversation the session still holds this conversation: its rows, exactly
                if decoder.max_sessions >= len(plan) and not pooled and (decoder.length(s.slot) != s.length or s.length != len(prompts[c]) - 1):
                    raise AssertionError(f"session {s.slot} holds {decoder.length(s.slot)} rows, the loop counts {s.length}, the conversation has {len(prompts[c])} tokens")
        stats.append(dict(server.stats))
    return answers, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--profile", default="fp32_stream")
    ap.add_argument("--devices", default="")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--conversations", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--budget", type=int, default=14)
    ap.add_argument("--text", type=int, default=9, help="the most text tokens before an image in a turn (long turns cross cache blocks)")
    ap.add_argument("--sessions", type=int, default=0, help="the decoder's sessions (default: one per conversation)")
    ap.add_argument("--pool-rows", type=int, default=0, help="the caches' rows over all sessions (default: every session full)")
    a = ap.parse_args()
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    decoder = lm.Decoder(a.checkpoint, a.sessions or a.conversations, a.max_len, a.profile, devices, pool_rows=a.pool_rows)
    if decoder.has_draft_head and decoder.shares > 1:
        decoder.set_draft_list(range(decoder.vocab))
    rng = np.random.default_rng(5)
    plan = script(rng, decoder.vocab, decoder.hidden, decoder.embed_dtype, a.conversations, a.turns, a.text)
    everyone = list(range(a.conversations))
    pooled = bool(a.pool_rows)
    together, stats = serve(decoder, plan, [everyone], 3, a.budget, pooled=pooled)
    for s in range(decoder.max_sessions):
        decoder.reset(s)
    alone, _ = serve(decoder, plan, [[c] for c in everyone], 0, a.budget, pooled=pooled)
    fresh, _ = serve(decoder, plan, [[c] for c in everyone], 3, a.budget, fresh=True, pooled=pooled)
    failures = 0

    def report(ok, text):
        nonlocal failures
        failures += not ok
        print(("ok    " if ok else "FAIL  ") + text)

    same = lambda x, y: sum(p[:3] != q[:3] for c in everyone for p, q in zip(x[c], y[c])) + sum(len(x[c]) != len(y[c]) for c in everyone)
    turns = sum(len(together[c]) for c in everyone)
    tokens = sum(len(t[0]) for c in everyone for t in together[c])
    report(same(together, alone) == 0, f"together with drafts == alone without ({turns} answers, {tokens} tokens; {same(together, alone)} answers differ)")
    report(same(together, fresh) == 0, f"served from what the session held == the whole prompt given again ({same(together, fresh)} answers differ)")
    held = [t[3] for c in everyone for t in together[c][1:]]
    if decoder.max_sessions >= a.conversations and not a.pool_rows:
        report(all(h > 0 for h in held), f"later turns found their session: rows held {min(held)}..{max(held)}")
    else:  # fewer sessions than conversations, or a small pool: sessions are given up between turns and their turns start over
        print(f"later turns: {sum(h > 0 for h in held)} of {len(held)} found their session ({s_evictions(stats)} taken over, {s_freed(stats)} given up for room)")
    steps = sum(t[4] for c in everyone for t in together[c])
    s = stats[0]
    print(f"together: {s['requests']} requests, {s['prompt_rows']} prompt rows of which {s['held_rows']} were held, {s['tokens']} tokens in {steps} stream steps "
          f"({tokens / max(steps, 1):.2f} a step), {s['steps']} calls; stop reasons {sorted({t[2] for c in everyone for t in together[c]})}")
    print("all ok" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
