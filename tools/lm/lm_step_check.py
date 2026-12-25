"""An update step on a small model, end to end through the Python path, without simulators: the decoder samples its
own trajectories, the update phase (flashrt_train.lm.rl.update) runs on them, and the step is read.

  lm_step_check.py --model DIR [--shares 1|2|4] [--lr 1e-4] [--tower] [--long | --file] [--state-dir DIR [--grad-host-bytes N]]

The trajectories: three groups of four, each trajectory two turns (a prompt, an answer, an injected turn, an
answer) with mixed rewards in every group, the sampler's top-8 heads kept; a fourth group of two with one reward
(the filter drops it). Checks:
  pool    the attention caches made again at half their size and back (Decoder.resize_pool): the same requests with
          the same seeds give the same tokens and log-probabilities, as bits; a resize while a session holds rows
          is refused
  scores  the update's forward gives the sampled tokens and the heads' tokens the sampler's log-probabilities, bits
  step    the kept groups and trajectories; after the step the batch's loss (residuals as they were) moves as the
          step's first-order prediction says, within 20% (a reading of the whole chain: gradients, the optimizer, the
          weights handed back). On a small model the change resolves at lr 1e-4; at 1e-5 and below it is partly or
          wholly below what the layers' bf16 outputs resolve and the ratio is printed, not judged.
--tower: a model with an image tower (config.json's vision_config and image_token_id; a small one can be made with
tools/hosts/transformers/dump_reference_lm_vision.py --make-tiny --out-hidden <the decoder's width> merged into a decoder's checkpoint):
every turn shows an image and the tower is trained too. --long: every trajectory takes the long path (stride 1, the
kept boundaries in a file, the caches made for the update). --file: every trajectory takes stride 2 with its kept
boundaries in a file (the place of a trajectory with a stride when a boundary directory is given). --host-stride:
every trajectory takes stride 2 with its kept boundaries in host memory (the place without a directory). --state-dir: the
optimizer's states in files there; --grad-host-bytes: the gradients' budget of host memory, the others in the state
files (the step's bits are printed: two runs that differ in the budget alone give the same).
--replicas N: the update in the batch's order (update_step_ordered) over N decoders of the same model and cut, each with
its tower, all on the first decoder's device (the devices are not the arithmetic): the step's bits printed are the
same for every N, one replica being the reference (tools/sandbox/gates.py compares 1 with 3). --steps K (with --replicas):
K steps in the batch's order on the same samples, each step's bits printed (the order starts again at every step).
--tower-helpers DEVICES (comma-separated; with --tower): every replica's tower with copies there that share its images
(lm.Vision, helpers); the step's bits are the same as without them. A trajectory's two images are one group of the
tower's backward unless FRT_TRAIN_LM_TOWER_GROUP=1 makes them two, which the copies share.
--copy DEVICES (a device for each share, comma-separated): after the step, a new decoder there (and a tower on the
first) takes the stepped weights with Decoder.copy_weights_from (and Vision.copy_parameters_from), as the loop's
sampler takes a trainer's; checked:
  copy    its answers to the pool's prompts (the same seeds) are the stepped decoder's as bits (tokens, log-probabilities,
          heads), and its tower's rows of the same frames the stepped tower's; a new decoder without the copy answers
          otherwise, and a new tower gives other rows of every frame (the step changed what the check compares)
"""
import argparse
import atexit
import json
import os
import shutil
import sys
import tempfile

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve, vision
from flashrt_train.lm.rl import update as update_mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shares", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tower", action="store_true")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--file", action="store_true")
    ap.add_argument("--host-stride", action="store_true", help="every trajectory at stride 2, its kept boundaries in host memory")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--grad-host-bytes", type=int, default=0, help="with --state-dir: the gradients' budget of host memory (the others in the state files)")
    ap.add_argument("--grad-device-bytes", default="", help="a share's device memory for the gradients of the parameters it alone holds (bytes a share, comma-separated)")
    ap.add_argument("--frozen-decoder", action="store_true", help="with --tower: the step moves the tower alone")
    ap.add_argument("--replicas", type=int, default=0, help="the update in the batch's order over so many decoders (0: the update without the order)")
    ap.add_argument("--share-devices", default="", help="the shares' devices, comma-separated (default: all on device 0); the step's bits are the same either way")
    ap.add_argument("--steps", type=int, default=1, help="with --replicas: so many steps in the batch's order, one after the other, on the same samples")
    ap.add_argument("--copy", default="", help="a device for each share: a new decoder there takes the stepped weights (Decoder.copy_weights_from), checked against the stepped one")
    ap.add_argument("--tower-helpers", default="", help="devices of the copies that share a tower's images (lm.Vision, helpers); the step's bits are the same")
    a = ap.parse_args()
    helpers = [int(d) for d in a.tower_helpers.split(",") if d]
    if a.share_devices:
        layout = [int(d) for d in a.share_devices.split(",")]
        if len(layout) != a.shares:
            ap.error("--share-devices: one device for each share")
    else:
        layout = [0] * a.shares if a.shares > 1 else []
    failures = 0

    def expect(ok: bool, text: str) -> None:
        nonlocal failures
        print(("ok    " if ok else "FAIL  ") + text, flush=True)
        failures += not ok

    with open(os.path.join(a.model, "config.json")) as f:
        image_token = int(json.load(f).get("image_token_id") or -1) if a.tower else -1
    dec = lm.Decoder(a.model, 4, 1024, "fp32_stream", layout)
    dec.set_heads(8)
    tower = vision.Tower(a.model, 0, helpers) if a.tower else None
    server = serve.Server(dec, image_token, drafts=0, seed=3)
    rng = np.random.default_rng(5)
    text_vocab = dec.vocab - 16 if a.tower else dec.vocab  # the prompts' text below the special tokens

    # pool
    prompts = [np.random.default_rng(k).integers(0, text_vocab, size=40 + 7 * k) for k in range(3)]

    def answers():
        out = []
        for k, ids in enumerate(prompts):
            r = server.submit(ids, 32, (), 1.0, seed=1000 + k)
            while not r.done:
                server.tick()
            out.append((list(r.tokens), np.asarray(r.log_probs, dtype=np.float32)))
        server.forget()
        return out

    pool = dec.free_rows()
    first = answers()
    r = server.submit(prompts[0], 4, (), 1.0, seed=1)
    while not r.done:
        server.tick()
    try:
        dec.resize_pool(pool // 2)
        refused = False
    except RuntimeError:
        refused = True
    server.forget()
    dec.resize_pool(pool // 2)
    small = answers()
    dec.resize_pool(pool)
    back = answers()
    def equal(x, y):
        return x[0] == y[0] and np.array_equal(x[1].view(np.uint32), y[1].view(np.uint32))

    same = all(equal(x, y) for x, y in zip(first, small)) and all(equal(x, y) for x, y in zip(first, back))
    expect(same and refused, f"pool: {pool} rows -> {pool // 2} -> {pool}, the answers the same bits ({same}); a resize with a session holding rows refused ({refused})")

    # the trajectories
    def answer(ids, n, encoded):
        for _ in range(50):  # an answer that samples the image token would read as an image: drawn again
            r = server.submit(ids, n, (), 1.0, image=(lambda i: encoded[i]) if encoded else None, seed=int(rng.integers(1 << 62)))
            while not r.done:
                server.tick()
            if image_token < 0 or image_token not in r.tokens:
                return r
        raise RuntimeError("every answer sampled the image token")

    samples = []
    for g in range(3):
        frames = [rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in range(2)] if tower else []
        encoded = tower.encode(frames, dec.embed_dtype, "fp32") if tower else []
        image_rows = encoded[0].embeds.shape[0] if tower else 0
        prompt = np.concatenate([rng.integers(0, text_vocab, size=12), np.full(image_rows, image_token), rng.integers(0, text_vocab, size=int(rng.integers(8, 40)))])
        rewards = rng.permutation([1.0, 1.0, 0.0, 0.0])
        for j in range(4):
            a1 = answer(prompt, int(rng.integers(10, 30)), encoded)
            injected = np.concatenate([rng.integers(0, text_vocab, size=4), np.full(image_rows, image_token), rng.integers(0, text_vocab, size=int(rng.integers(4, 12)))])
            ids2 = np.concatenate([prompt, a1.tokens, injected])
            a2 = answer(ids2, int(rng.integers(10, 30)), encoded)
            ids = np.concatenate([ids2, a2.tokens]).astype(np.int64)
            mask = np.concatenate([np.ones(len(a1.tokens)), np.zeros(injected.size), np.ones(len(a2.tokens))]).astype(bool)
            lps = np.concatenate([a1.log_probs, np.zeros(injected.size), a2.log_probs]).astype(np.float32)
            hid = np.concatenate([np.concatenate(a1.head_ids)[: len(a1.tokens)], np.concatenate(a2.head_ids)[: len(a2.tokens)]])
            hlp = np.concatenate([np.concatenate(a1.head_log_probs)[: len(a1.tokens)], np.concatenate(a2.head_log_probs)[: len(a2.tokens)]])
            samples.append(update_mod.Sample(ids=ids, prompt=prompt.size, mask=mask, log_probs=lps, head_ids=hid.astype(np.int64), head_log_probs=hlp,
                                             reward=float(rewards[j]), group=g, name=f"g{g}t{j}", frames=frames or None,
                                             # the loop's form: the image rows encoded again when the update reaches the trajectory
                                             images=(lambda f=frames: tower.encode(f, dec.embed_dtype, "fp32")) if tower else None))
    for j in range(2):  # a group without variance
        s0 = samples[0]
        samples.append(update_mod.Sample(**{**s0.__dict__, "reward": 1.0, "group": "same", "name": f"same{j}"}))
    server.forget()

    opt = lm.Optimizer(dec, state_dir=a.state_dir, grad_host_bytes=a.grad_host_bytes)
    for share, n in enumerate(int(x) for x in a.grad_device_bytes.split(",") if x):
        opt.set_grad_device_bytes(share, n)
    if tower:
        opt.add_vision(tower.vision)
    extra = {}
    if a.long or a.file:  # the boundaries' files: gone when the process ends
        boundaries = tempfile.mkdtemp(prefix="frt_lm_step_check_")
        atexit.register(shutil.rmtree, boundaries, ignore_errors=True)
        extra = dict(boundary_dir=boundaries, short_rows=0)
        if a.long:
            extra.update(long_rows=0, long_stride=1)
    elif a.host_stride:
        extra = dict(short_rows=0)
    if a.replicas > 0:
        if a.frozen_decoder:
            ap.error("--replicas trains the decoder")
        replicas = [update_mod.Replica(dec, tower)]
        for _ in range(a.replicas - 1):
            other = lm.Decoder(a.model, 4, 1024, "fp32_stream", layout)
            other.set_heads(8)
            replicas.append(update_mod.Replica(other, vision.Tower(a.model, 0, helpers) if a.tower else None))
            opt.add_replica(other, replicas[-1].tower.vision if a.tower else None)
        opt.set_ordered(True)
        out = update_mod.update_step_ordered(replicas, opt, samples, a.lr, image_token, chunk=32, stride=2, check=True, pixel_dtype="fp32",
                                             train_tower=tower is not None, **extra)
        print(f"note  the batch's order over {a.replicas} replicas: {out['seconds']}")
        for k in range(2, a.steps + 1):  # (after the first step the scores are no longer the sampler's: not judged)
            more = update_mod.update_step_ordered(replicas, opt, samples, a.lr, image_token, chunk=32, stride=2, check=False, pixel_dtype="fp32",
                                                  train_tower=tower is not None, **extra)
            print(f"note  step {k}'s bits: norm {more['norm']!r}, predicted {more['predicted']!r}, changed {more['changed']}, loss {more['loss']!r}")
    else:
        out = update_mod.update_step(dec, opt, samples, a.lr, image_token, chunk=32, stride=2, check=True, tower=tower, pixel_dtype="fp32",
                                     train_decoder=not a.frozen_decoder, **extra)
    expect(out["same_bits"] == out["compared"] and out["head_same_bits"] == out["head_compared"],
           f"scores: the sampled tokens {out['same_bits']} of {out['compared']}, the heads' {out['head_same_bits']} of {out['head_compared']} the sampler's bits")
    ratio = out["measured"] / out["predicted"] if out["predicted"] else float("nan")
    text = (f"step: {out['kept']} of {out['samples']} trajectories in {out['kept_groups']} of {out['groups']} groups; lr {a.lr:g}, norm {out['norm']:.4f}, "
            f"{out['parameters']} states, {out['changed']} weights changed; the loss {out['loss']:+.6e} -> {out['loss_after']:+.6e}: change {out['measured']:+.4e}, "
            f"predicted {out['predicted']:+.4e} (ratio {ratio:.3f}; the tower's part {out['predicted_tower']:+.4e}, {out['changed_tower']} weights)")
    in_host, in_file = opt.grad_placement()
    print(f"note  the step's bits: norm {out['norm']!r}, predicted {out['predicted']!r}, changed {out['changed']}, loss after {out['loss_after']!r}; "
          f"the gradients {in_host} B in host memory, {in_file} B in the file" + (f", {opt.grad_device_used()} B in device memory" if a.grad_device_bytes else ""))
    if a.copy:
        target = [int(d) for d in a.copy.split(",")]
        if len(target) != a.shares:
            ap.error("--copy: one device for each share")

        def made():
            d = lm.Decoder(a.model, 4, 1024, "fp32_stream", target if a.shares > 1 else target)
            d.set_heads(8)
            return d, (vision.Tower(a.model, target[0]) if a.tower else None)

        def replies(d) -> list:
            sv = serve.Server(d, image_token, drafts=0, seed=3)
            out = []
            for k, ids in enumerate(prompts):
                r = sv.submit(ids, 32, (), 1.0, seed=2000 + k)
                while not r.done:
                    sv.tick()
                out.append((list(r.tokens), np.asarray(r.log_probs, dtype=np.float32).view(np.uint32).tobytes(),
                            np.concatenate(r.head_log_probs).astype(np.float32).view(np.uint32).tobytes()))
            sv.forget()
            return out

        server.forget()
        stepped = replies(dec)
        copied, copied_tower = made()
        copied.copy_weights_from(dec)
        if tower:
            copied_tower.vision.copy_parameters_from(tower.vision)
        same = replies(copied) == stepped
        untouched, untouched_tower = made()
        differ = replies(untouched) != stepped
        rows_same = rows_moved = True
        if tower:
            frames = [np.random.default_rng(9).integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in range(2)]
            mine = tower.encode(frames, dec.embed_dtype, "fp32")
            theirs = copied_tower.encode(frames, dec.embed_dtype, "fp32")
            before = untouched_tower.encode(frames, dec.embed_dtype, "fp32")
            rows_same = all(np.array_equal(np.asarray(x.embeds).view(np.uint8), np.asarray(y.embeds).view(np.uint8)) for x, y in zip(mine, theirs))
            rows_moved = all(not np.array_equal(np.asarray(x.embeds).view(np.uint8), np.asarray(y.embeds).view(np.uint8)) for x, y in zip(mine, before))
        expect(same and differ and rows_same and rows_moved, f"copy: a decoder on {target} after copy_weights_from answers as the stepped one ({same}); without the copy it does not "
                                              f"({differ}); its tower's rows the stepped tower's ({rows_same}), of every frame others than before the step ({rows_moved})")
    if a.frozen_decoder:
        print("note  " + text + " (the tower alone)")
    elif a.lr >= 1e-4:
        expect(out["kept"] == 12 and out["kept_groups"] == 3 and out["measured"] < 0 and out["predicted"] < 0 and abs(ratio - 1.0) <= 0.2, text)
    else:
        print("note  " + text + " (not judged at this lr)")
    print(f"{failures} FAILED" if failures else "all ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
