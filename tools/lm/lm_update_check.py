"""An update's forward and backward over recorded trajectories, one at a time, without a host: what the forward scores
against what the rollout recorded, and how long each takes.

  lm_update_check.py --model DIR --run DIR [--devices 0,1] [--profile fp32_stream] [--chunk 256] [--stride 8]
                     [--limit 1] [--max-tokens 12000] [--min-tokens 0] [--vision native|host] [--pixel-dtype bf16] [--keep]
                     [--twice] [--step [--lr 1e-6] [--state-dir DIR [--grad-host-gb G]] [--group-by all|index] [--rewards 1,0,...]]
                     [--long-rows 40000 --long-stride 2 --boundary-dir DIR] [--ab "VAR=a,VAR2=b;VAR=c" --rounds 2]

A trajectory of the loop (flashrt_train.lm.rl.rollout --heads k --save-frames) is given to lm.Update's forward
`--chunk` rows a call: the log-probabilities of its generated tokens and of the recorded heads' tokens are compared
with the recorded ones (the same bits with the run's tower). The loss's terms are made by flashrt_train.lm.rl.loss
with the trajectory alone in its batch and an advantage of one, and the backward runs through every layer; without
--keep each group of gradients is freed when it is whole and only its squares are counted (a model whose gradients
do not fit its devices). FRT_TRAIN_LM_UPDATE_REPORT=1 makes the library print the backward's time by kind of piece.

--stride k keeps the input of every k-th layer in host memory and computes each span of k layers again in the
backward (0: every boundary kept on the first device, which bounds --max-tokens by its memory). A trajectory of more
than --long-rows rows takes --long-stride instead; with --boundary-dir the kept boundaries of every trajectory with a
stride go to a file there (as flashrt_train.lm.rl.update places them).

--twice runs each trajectory's forward and backward a second time: the scores and the gradient's squares must be the
same bits (the devices run the shares at once; a race between them shows here first).

--step makes the chosen trajectories one batch of an update step instead (flashrt_train.lm.rl.update: advantages
within groups of --group-by, every trajectory one group with all, the episode's with index; the optimizer's step,
its states in --state-dir or host memory; --grad-host-gb: the gradients' budget of host memory, the others in the
state files), scores the batch again after the step and prints the loss's change next
to the step's first-order prediction. --rewards gives the chosen trajectories (in their order, shortest first) other
rewards than their success: a check of the step's arithmetic on trajectories whose groups would have no variance.
With the native tower the step trains it too (its backward from the image rows' adjoint), unless --frozen-tower.

--ab runs each chosen trajectory's forward and backward once per variant and round in this one process (the model
and the images loaded once): a variant is a comma-separated list of environment settings, the variants separated
by ';', set before an update is made (the update reads its switches then). The rounds alternate the variants. A
variant's FRT_TRAIN_LM_CHECK_STRIDE gives the trajectory its stride (the gradient does not depend on it).
"""
import argparse
import glob
import json
import os
import sys
import threading
import time

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve, vision
from flashrt_train.lm.rl import loss, update as update_step


def ab(a, decoder, first, rows, targets, at_ids, ids, prompt, mask, t, name):
    """The trajectory's forward and backward once per variant and round (see --ab)."""
    variants = [dict(kv.split("=", 1) for kv in v.split(",") if kv) for v in a.ab.split(";")]
    generated = prompt + np.flatnonzero(mask)
    scoring = generated - 1
    def made():  # an update for the trajectory's length, its switches read now
        u = lm.Update(decoder, a.chunk, a.stride)
        if os.environ.get("FRT_TRAIN_LM_CHECK_STRIDE"):
            u.set_stride(int(os.environ["FRT_TRAIN_LM_CHECK_STRIDE"]))
        elif ids.size > a.long_rows:
            u.set_stride(a.longest_stride if ids.size > a.longest_rows else a.long_stride)
        if a.boundary_dir and u.stride > 0:
            u.set_boundary_dir(a.boundary_dir)
        return u

    ref = made()
    lp, lph = ref.forward(rows, targets, at_ids)
    ref.close()
    recorded, recorded_heads = t["log_probs"][mask], t["head_log_probs"]
    terms = loss.head_terms(lp[scoring], lph[scoring], recorded, recorded_heads, ids[generated], t["head_ids"], np.ones(generated.size), generated.size)
    dense = np.zeros(ids.size, dtype=np.float32)
    dense[scoring] = terms.dense
    for round_ in range(1, a.rounds + 1):
        for v in variants:
            os.environ.update(v)
            update = made()
            t0 = time.time()
            lp2, lph2 = update.forward(rows, targets, at_ids)
            t1 = time.time()
            update.backward(dense, scoring[terms.rows], terms.tokens, terms.values, keep=False)
            t2 = time.time()
            squares = update.squares()
            same = np.array_equal(lp2.view(np.uint32), lp.view(np.uint32)) and np.array_equal(lph2.view(np.uint32), lph.view(np.uint32))
            print(f"AB round {round_} {','.join(f'{k}={x}' for k, x in v.items()) or 'default'}: {name} {ids.size} rows, stride {update.stride}; forward {t1 - t0:.2f} s, "
                  f"backward {t2 - t1:.2f} s ({ids.size / (t2 - t1):.0f} rows/s); squares {squares!r}; scores the same bits {same}", flush=True)
            update.close()
            for k in v:
                os.environ.pop(k, None)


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
    ap.add_argument("--step", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--grad-host-gb", type=float, default=0.0, help="with --state-dir: the gradients' budget of host memory (0: none, all of them there)")
    ap.add_argument("--grad-device-gb", default="", help="a share's device memory for the gradients of the parameters it alone holds (GB a share, comma-separated, e.g. 0,16; the same bits); default none")
    ap.add_argument("--group-by", default="all", choices=["all", "index"])
    ap.add_argument("--rewards", default=None)
    ap.add_argument("--frozen-tower", action="store_true")
    ap.add_argument("--long-rows", type=int, default=40000)
    ap.add_argument("--long-stride", type=int, default=2)
    ap.add_argument("--boundary-dir", default=None)
    ap.add_argument("--short-rows", type=int, default=0, help="--step: a trajectory of at most so many rows takes stride 0 (0: none)")
    ap.add_argument("--ab", default=None)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--longest-rows", type=int, default=100000)
    ap.add_argument("--longest-stride", type=int, default=1)
    ap.add_argument("--ordered", action="store_true", help="--step in the batch's order (update.update_step_ordered); with --replica-devices over several replicas")
    ap.add_argument("--replica-devices", default="", help="--ordered: more replicas' devices (each one device or two, replicas separated by ';', e.g. 2,3;4,5)")
    a = ap.parse_args()
    if a.replica_devices and not (a.ordered and a.step and a.vision == "native"):
        ap.error("--replica-devices: replicas of an --ordered --step with the native tower")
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
        tower = vision.Tower(a.model, devices[0] if devices else 0)

        def encode(frames):
            return tower.encode(list(frames), decoder.embed_dtype, a.pixel_dtype)

    if a.step:
        t0 = time.time()
        optimizer = lm.Optimizer(decoder, state_dir=a.state_dir, grad_host_bytes=max(int(a.grad_host_gb * 1e9), 1) if a.grad_host_gb > 0 else 0)
        for share, gb in enumerate(float(x) for x in a.grad_device_gb.split(",") if x):
            optimizer.set_grad_device_bytes(share, int(gb * 1e9))
        trained_tower = tower if a.vision == "native" and not a.frozen_tower else None
        if trained_tower is not None:
            optimizer.add_vision(trained_tower.vision)
        replicas = [update_step.Replica(decoder, tower if a.vision == "native" else None)]
        if a.replica_devices:  # the other replicas, loaded at once (a thread each)
            layouts = [[int(d) for d in part.split(",")] for part in a.replica_devices.split(";") if part.strip()]
            made = [None] * len(layouts)

            def load(k):
                d = lm.Decoder(a.model, 1, decoder.max_len, a.profile, layouts[k])
                made[k] = update_step.Replica(d, vision.Tower(a.model, layouts[k][0]))

            threads = [threading.Thread(target=load, args=(k,)) for k in range(len(layouts))]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if any(m is None for m in made):
                sys.exit("a replica did not load")
            for r in made:
                optimizer.add_replica(r.decoder, r.tower.vision if trained_tower is not None else None)
            replicas += made
        if a.ordered:
            optimizer.set_ordered(True)
        print(f"profile {a.profile}, shares {decoder.shares}, tower {a.vision}, chunks of {a.chunk} rows, stride {a.stride}; optimizer ready after "
              f"{time.time() - t0:.0f} s, states {'in ' + a.state_dir if a.state_dir else 'in host memory'}", flush=True)
        samples = []
        given = [float(x) for x in a.rewards.split(",")] if a.rewards else None
        if given is not None and len(given) != len(chosen):
            sys.exit(f"--rewards gives {len(given)} rewards for {len(chosen)} trajectories")
        for k, path in enumerate(chosen):
            t = np.load(path)
            images = encode(t["frames"])
            name = os.path.basename(path)
            samples.append(update_step.Sample(ids=t["ids"].astype(np.int64), prompt=int(t["prompt"]), mask=t["mask"].astype(bool), log_probs=t["log_probs"],
                                              head_ids=t["head_ids"].astype(np.int64), head_log_probs=t["head_log_probs"],
                                              reward=given[k] if given is not None else float(t["success"]),
                                              group=0 if a.group_by == "all" else int(name.split("_")[0]), image=lambda i, e=images: e[i], name=name,
                                              frames=list(t["frames"])))
        if a.ordered:
            out = update_step.update_step_ordered(replicas, optimizer, samples, a.lr, image_token, a.chunk, a.stride, check=True, log=lambda text: print(text, flush=True),
                                                  pixel_dtype=a.pixel_dtype, long_rows=a.long_rows, long_stride=a.long_stride, boundary_dir=a.boundary_dir,
                                                  short_rows=a.short_rows, longest_rows=a.longest_rows, longest_stride=a.longest_stride,
                                                  train_tower=trained_tower is not None)
        else:
            out = update_step.update_step(decoder, optimizer, samples, a.lr, image_token, a.chunk, a.stride, check=True, log=lambda text: print(text, flush=True),
                                          tower=trained_tower, pixel_dtype=a.pixel_dtype, long_rows=a.long_rows, long_stride=a.long_stride, boundary_dir=a.boundary_dir,
                                          short_rows=a.short_rows, longest_rows=a.longest_rows, longest_stride=a.longest_stride)
        in_host, in_file = optimizer.grad_placement()
        out["grad_bytes"] = {"host": in_host, "file": in_file, **({"device": optimizer.grad_device_used()} if a.grad_device_gb else {})}
        print("STEP " + json.dumps(out), flush=True)
        if "measured" in out:
            print(f"the batch's loss {out['loss']:+.6e} -> {out['loss_after']:+.6e}: change {out['measured']:+.4e}, the step's first-order prediction "
                  f"{out['predicted']:+.4e} (ratio {out['measured'] / out['predicted'] if out['predicted'] else float('nan'):.3f}; the tower's part {out['predicted_tower']:+.4e}); "
                  f"{out['changed']} weights changed; "
                  f"the sampler's bits {out['same_bits']} of {out['compared']}, heads {out['head_same_bits']} of {out['head_compared']}", flush=True)
        return
    update = lm.Update(decoder, a.chunk, a.stride)
    print(f"profile {a.profile}, shares {decoder.shares}, tower {a.vision}, chunks of {a.chunk} rows, stride {a.stride}, "
          f"gradients {'kept' if a.keep else 'freed as settled'}")
    for path in chosen:
        t = np.load(path)
        ids, prompt, mask = t["ids"].astype(np.int64), int(t["prompt"]), t["mask"].astype(bool)
        long = ids.size > a.long_rows
        want = (a.longest_stride if ids.size > a.longest_rows else a.long_stride) if long else a.stride
        if want != update.stride:
            update.set_stride(want)
        where = a.boundary_dir if want > 0 and a.boundary_dir else ""
        if where != update._where:
            update.set_boundary_dir(where)
        images = encode(t["frames"])
        rows, _, _ = serve.prompt_rows(0, ids, 0, 0, image_token, decoder.hidden, lambda i: images[i])
        generated = prompt + np.flatnonzero(mask)  # indices into ids; token j is scored by row j - 1
        scoring = generated - 1
        k = t["head_ids"].shape[1]
        at_ids = np.full((ids.size, k), -1, dtype=np.int64)
        at_ids[scoring] = t["head_ids"]
        targets = np.append(ids[1:], ids[-1])
        if a.ab:
            ab(a, decoder, update, rows, targets, at_ids, ids, prompt, mask, t, os.path.basename(path))
            continue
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
        print(f"{os.path.basename(path)}: {ids.size} rows, stride {update.stride}{', boundaries in a file' if update._where else ''}, {len(images)} frames, "
              f"{generated.size} generated; forward {forward:.1f} s ({ids.size / forward:.0f} rows/s): "
              f"log-probabilities {same} of {generated.size} the same bits, heads {head_same} of {recorded_heads.size}; loss {terms.loss:+.5f}; backward {backward:.1f} s "
              f"({ids.size / backward:.0f} rows/s); gradient norm {norm:.4f} (squares {squares!r}); image rows' adjoint mean |.| {given:.3e}", flush=True)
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
