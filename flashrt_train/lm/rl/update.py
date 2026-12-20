"""A step's update, on the decoder the trajectories were sampled with: the loss of the step's batch (loss.py), its
gradient through the decoder trajectory by trajectory (lm.Update: the rollout's own forward, then the backward layer
by layer), every gradient handed to the optimizer as it is settled, then the optimizer's step, which rewrites the
weights the decoder computes with.

    samples -> advantages within their groups, the groups without variance dropped
            -> per trajectory: forward (its log-probabilities and the sampler's head's, scored again), the loss's
               terms, backward; with a tower, the adjoint of the image rows back through it (its gradients
               accumulate on its device)
            -> optimizer step
            [-> check: the kept trajectories scored again after the step; the loss's change against the step's
                first-order prediction, which the optimizer counts (the gradients times the change of the weights)]

The update takes the decoder's sessions: every one is reset first, and whoever serves requests on the decoder forgets
what its sessions held (serve.Server.forget) before and after. For its time the attention caches are made for the
longest trajectory alone (the rollout's are made again after it): a long trajectory's update needs that memory. The
stride follows a trajectory's length (the bits do not): up to short_rows rows every boundary of the stream stays on
the device and no span is computed again (stride 0); longer, the stride `stride`; longer than long_rows, long_stride,
and longer than longest_rows, longest_stride (the device holds 2 stride + 1 boundaries); with a boundary_dir the
kept boundaries of every trajectory with a stride go to a file there (staged through pinned memory, written and read
back beside the computation; host memory otherwise, copied at the computation's pace).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from flashrt_train import lm
from flashrt_train.lm import serve
from flashrt_train.lm.rl import loss


@dataclass
class Sample:
    """What the update needs of a trajectory. ids: every token; mask: of the tokens after the first prompt, whether the
    model generated them; log_probs: the sampler's log-probabilities of those tokens (generated ones' read); head_ids /
    head_log_probs [generated, k]: the sampler's heads; image(i): the rows of the trajectory's i-th image as the rollout
    gave them, or images(): all of them at once (the tower called again when the update needs them: the same bits, and
    no image rows held between the rollout and the update); frames: the images themselves [h, w, 3] uint8, for the
    tower's backward."""

    ids: np.ndarray
    prompt: int
    mask: np.ndarray
    log_probs: np.ndarray
    head_ids: np.ndarray
    head_log_probs: np.ndarray
    reward: float
    group: Any
    image: Optional[Callable[[int], np.ndarray]] = None
    name: str = ""
    frames: Optional[Sequence[np.ndarray]] = None
    images: Optional[Callable[[], list]] = None

    @property
    def generated(self) -> np.ndarray:  # indices into ids
        return self.prompt + np.flatnonzero(self.mask)


def _rows_of(decoder: lm.Decoder, s: Sample, image_token: int):
    image = s.image
    if image is None and s.images is not None:
        encoded = s.images()
        image = lambda i: encoded[i]  # noqa: E731
    rows, _, _ = serve.prompt_rows(0, s.ids, 0, 0, image_token, decoder.hidden, image)
    generated = s.generated
    scoring = generated - 1  # token j is scored by row j - 1
    at_ids = np.full((s.ids.size, s.head_ids.shape[1]), -1, dtype=np.int64)
    at_ids[scoring] = s.head_ids
    targets = np.append(s.ids[1:], s.ids[-1])
    return rows, targets, at_ids, generated, scoring


def kept_mixer_outputs(decoder: lm.Decoder, stride: int) -> int:
    """The attention layers whose mixer output an update's forward keeps beside the kept boundaries at a stride, in a
    file or in host memory (Update's mix_kept): those that end a span of `stride` layers, but the model's last."""
    with open(os.path.join(decoder.model_dir, "config.json")) as f:
        config = json.load(f)
    text = config.get("text_config", config)
    layers = decoder.layers
    every = int(text.get("full_attention_interval") or 4)
    types = text.get("layer_types") or ["full_attention" if (i + 1) % every == 0 else "linear_attention" for i in range(layers)]
    return sum(1 for i in range(layers - 1) if types[i] == "full_attention" and (i + 1) % stride == 0)


def update_step(decoder: lm.Decoder, optimizer: lm.Optimizer, samples: Sequence[Sample], lr: float, image_token: int, chunk: int = 256, stride: int = 8,
                check: bool = False, log: Callable[[str], None] = print, tower=None, pixel_dtype: str = "bf16", long_rows: int = 40000, long_stride: int = 2,
                boundary_dir: Optional[str] = None, short_rows: int = 12000, longest_rows: int = 100000, longest_stride: int = 1,
                train_decoder: bool = True) -> dict:
    """One update with the batch of samples. tower: the image tower (vision.Tower) whose parameters the optimizer
    trains too (Optimizer.add_vision), given its samples' frames as the rollout gave them (pixel_dtype). Returns what
    it measured (see the keys)."""
    began = time.time()
    rewards = np.asarray([s.reward for s in samples], dtype=np.float64)
    index = {g: k for k, g in enumerate(dict.fromkeys(s.group for s in samples))}
    groups = np.asarray([index[s.group] for s in samples], dtype=np.int64)
    advantages = loss.advantages(rewards, groups)
    kept_groups = set(loss.groups_with_variance(rewards, groups).tolist())
    kept = [i for i in range(len(samples)) if groups[i] in kept_groups]
    tokens = int(sum(samples[i].generated.size for i in kept))  # N: the batch's generated tokens
    out: dict = {"samples": len(samples), "groups": int(np.unique(groups).size), "kept_groups": len(kept_groups), "kept": len(kept), "tokens": tokens,
                 "rows": int(sum(samples[i].ids.size for i in kept)), "reward_mean": float(rewards.mean()) if rewards.size else 0.0}
    if not kept:
        out.update(skipped="no group with variance", seconds=round(time.time() - began, 1))
        return out
    for session in range(decoder.max_sessions):
        decoder.reset(session)
    pool = decoder.free_rows()  # every session empty: the caches' size
    need = (max(samples[i].ids.size for i in kept) + 16 + 255) // 256 * 256
    resized = pool > 2 * need
    update = None
    try:
        if resized:
            decoder.resize_pool(need)
        update = lm.Update(decoder, chunk, stride)
        if train_decoder:  # (off: the decoder's gradients are not handed over, the step moves the tower alone; checks)
            update.set_optimizer(optimizer)

        def fit(s: Sample) -> None:  # the stride and the boundaries' place for the trajectory's length
            long = s.ids.size > long_rows
            want = 0 if s.ids.size <= short_rows else (longest_stride if s.ids.size > longest_rows else long_stride) if long else stride
            if want != update.stride:
                update.set_stride(want)
            where = boundary_dir if want > 0 and boundary_dir else ""
            if where != update._where:
                update.set_boundary_dir(where)

        seconds = {"forward": 0.0, "backward": 0.0, "tower": 0.0}
        loss_before, same, compared, head_same, head_compared, kl = 0.0, 0, 0, 0, 0, 0.0
        terms_of = {}
        for i in kept:
            s = samples[i]
            fit(s)
            rows, targets, at_ids, generated, scoring = _rows_of(decoder, s, image_token)
            t0 = time.time()
            lp, lph = update.forward(rows, targets, at_ids)
            t1 = time.time()
            recorded = np.asarray(s.log_probs, dtype=np.float32)[np.flatnonzero(s.mask)]
            same += int((lp[scoring].view(np.uint32) == recorded.view(np.uint32)).sum())
            head_same += int((lph[scoring].view(np.uint32) == np.asarray(s.head_log_probs, dtype=np.float32).view(np.uint32)).sum())
            compared += generated.size
            head_compared += s.head_log_probs.size
            terms = loss.head_terms(lp[scoring], lph[scoring], recorded, s.head_log_probs, s.ids[generated], s.head_ids, np.full(generated.size, advantages[i]), tokens)
            terms_of[i] = terms
            loss_before += terms.loss
            kl += terms.kl * generated.size
            dense = np.zeros(s.ids.size, dtype=np.float32)
            dense[scoring] = terms.dense
            t2 = time.time()
            update.backward(dense, scoring[terms.rows], terms.tokens, terms.values, keep=False)
            t3 = time.time()
            if tower is not None and s.frames:
                image_rows = np.flatnonzero(s.ids == image_token)
                tower.backward(s.frames, update.adjoint_rows(image_rows), pixel_dtype)
            t4 = time.time()
            seconds["forward"] += t1 - t0
            seconds["backward"] += t3 - t2
            seconds["tower"] += t4 - t3
            log(f"  {s.name or i}: {s.ids.size} rows, {generated.size} generated, advantage {advantages[i]:+.4f}; forward {t1 - t0:.1f} s, backward {t3 - t2:.1f} s; "
                f"the sampler's log-probabilities {int((lp[scoring].view(np.uint32) == recorded.view(np.uint32)).sum())} of {generated.size} the same bits")
        t0 = time.time()
        result = optimizer.step(lr)
        seconds["step"] = time.time() - t0
        out.update(loss=loss_before, kl=kl / max(tokens, 1), norm=result["norm"], coefficient=result["coefficient"],
                   skipped=result["skipped"], parameters=result["parameters"], predicted=result["predicted"], changed=result["changed"],
                   predicted_tower=result["predicted_tower"], changed_tower=result["changed_tower"],
                   same_bits=same, compared=compared, head_same_bits=head_same, head_compared=head_compared)
        if check:
            t0 = time.time()
            loss_after = 0.0
            for session in range(decoder.max_sessions):
                decoder.reset(session)
            for i in kept:
                s = samples[i]
                if tower is not None and s.frames:  # the image rows from the tower as the step left it
                    images = tower.encode(s.frames, decoder.embed_dtype, pixel_dtype)
                    s = Sample(**{**s.__dict__, "image": lambda k, e=images: e[k]})
                fit(s)
                rows, targets, at_ids, generated, scoring = _rows_of(decoder, s, image_token)
                lp, lph = update.forward(rows, targets, at_ids)
                loss_after += loss.frozen_loss(terms_of[i], lp[scoring], lph[scoring])
            seconds["check"] = time.time() - t0
            out.update(loss_after=loss_after, measured=loss_after - loss_before)
    finally:  # the decoder as the rollout wants it, whatever happened
        if update is not None:
            update.close()
        for session in range(decoder.max_sessions):
            decoder.reset(session)
        if resized:
            decoder.resize_pool(pool)
    out["seconds"] = {k: round(v, 1) for k, v in seconds.items()}
    out["seconds"]["total"] = round(time.time() - began, 1)
    return out


@dataclass
class Replica:
    """A decoder an update runs trajectories on and its tower: what encodes the trajectories' images again for that
    decoder and, when the optimizer trains the tower, takes the image rows' adjoint back through it."""

    decoder: lm.Decoder
    tower: Any = None  # vision.Tower


@dataclass
class Joining:
    """A replica that joins an update when `ready` is set: a sampler whose batch is over, holding the weights the update
    computes its gradients at. prepare() first (its server forgets what its sessions held); it then takes the next free
    places as the others do. It is one of the optimizer's replicas (the step writes its weights too), so the step waits
    for `ready` whether it joined or not: whoever sets it must set it however the batch ends."""

    replica: Replica
    ready: threading.Event
    prepare: Callable[[], None] = lambda: None


def batch_order(samples: Sequence[Sample], kept: Sequence[int]) -> list[int]:
    """The batch's order of the kept trajectories: by rows, the shortest first (of equal ones the earlier). The order
    the gradients are added in, whatever replicas compute them; replicas taking the next place when free then hand a
    parameter's gradients nearly in that order already (a shorter trajectory goes through the layers sooner)."""
    return sorted(kept, key=lambda i: (samples[i].ids.size, i))


def update_step_ordered(replicas: Sequence[Replica], optimizer: lm.Optimizer, samples: Sequence[Sample], lr: float, image_token: int, chunk: int = 256,
                        stride: int = 8, check: bool = False, log: Callable[[str], None] = print, pixel_dtype: str = "bf16", long_rows: int = 40000,
                        long_stride: int = 2, boundary_dir: Optional[str] = None, short_rows: int = 12000, longest_rows: int = 100000,
                        longest_stride: int = 1, train_tower: bool = True, boundary_host_bytes: int = 0, joining: Sequence[Joining] = ()) -> dict:
    """update_step over replicas at once, in the batch's order (batch_order): the optimizer (its replicas added, the
    order set) adds a parameter's gradients place by place, so the step is the same bits on any number of replicas, one
    replica running every place in turn being the reference. A replica takes the next place when it is free; its tower
    encodes that trajectory's frames again (the bits the rollout's tower gave: the same weights) and, with train_tower,
    takes the image rows' adjoint back; the tower's gradients are handed over at the trajectory's place. Each
    replica's boundaries go to a directory of its own under boundary_dir; with boundary_host_bytes a trajectory's kept
    boundaries stay in host memory instead when they fit what the trajectories in flight leave of that budget (the
    same bits either place).

    With the tower trained, a replica's tower works on a thread of its own (FRT_TRAIN_LM_TOWER_BEHIND=0: in the
    replica's thread): the next trajectory's frames encoded, then this one's image rows' adjoint back through the tower,
    its gradients taken at its place and the place ended, while the replica's decoder runs the next trajectory: the same
    calls in the same order on the tower (its weights do not change within a step), so the same bits.

    `joining` (Joining): replicas that take places from when they are ready on (the batch's order makes it the same
    bits however many run and when); the step waits until each is ready. They are not in the check's scoring pass."""
    began = time.time()
    rewards = np.asarray([s.reward for s in samples], dtype=np.float64)
    index = {g: k for k, g in enumerate(dict.fromkeys(s.group for s in samples))}
    groups = np.asarray([index[s.group] for s in samples], dtype=np.int64)
    advantages = loss.advantages(rewards, groups)
    kept_groups = set(loss.groups_with_variance(rewards, groups).tolist())
    kept = [i for i in range(len(samples)) if groups[i] in kept_groups]
    tokens = int(sum(samples[i].generated.size for i in kept))
    out: dict = {"samples": len(samples), "groups": int(np.unique(groups).size), "kept_groups": len(kept_groups), "kept": len(kept), "tokens": tokens,
                 "rows": int(sum(samples[i].ids.size for i in kept)), "reward_mean": float(rewards.mean()) if rewards.size else 0.0, "replicas": len(replicas)}
    if not kept:
        out.update(skipped="no group with variance", seconds=round(time.time() - began, 1))
        return out
    regular = len(replicas)
    replicas = list(replicas) + [j.replica for j in joining]  # (the joining ones after the others: their k from `regular` on)
    if train_tower and any(r.tower is None for r in replicas):
        raise ValueError("update_step_ordered: training the tower takes every replica's tower")
    order = batch_order(samples, kept)
    decoder_layers, hidden = replicas[0].decoder.layers, replicas[0].decoder.hidden
    mixes = {}  # by stride: the attention layers whose mixer output the forward keeps too
    need = (max(samples[i].ids.size for i in kept) + 16 + 255) // 256 * 256
    behind = os.environ.get("FRT_TRAIN_LM_TOWER_BEHIND", "1") != "0"
    pools: list[Optional[int]] = [None] * len(replicas)
    updates: list[Optional[lm.Update]] = [None] * len(replicas)
    joined_at: dict[int, float] = {}  # by k: when a joining replica took its first place, from the passes' start
    lock = threading.Lock()
    taken = [0]  # the next place a free replica takes
    failed: list[BaseException] = []
    record: dict[int, dict] = {}  # by place

    def encode(r: Replica, s: Sample):
        return r.tower.encode(s.frames, r.decoder.embed_dtype, pixel_dtype) if s.frames is not None and r.tower is not None else None

    def rows_of(r: Replica, s: Sample, encoded=None):
        if encoded is None:
            encoded = encode(r, s)
        if encoded is not None:  # the replica's own tower: the rollout's bits, from its frames
            s = Sample(**{**s.__dict__, "image": lambda k, e=encoded: e[k], "images": None})
        return _rows_of(r.decoder, s, image_token)

    in_host = [0]  # bytes of kept boundaries in host memory, the trajectories in flight

    def fit(u: lm.Update, s: Sample, where: str) -> int:
        """The stride and the boundaries' place for the trajectory; returns the host memory it took of the budget. With
        a budget, the boundaries stay in host memory when they fit at the trajectory's stride, or at twice it (fewer
        boundaries, a span computed again more: the same bits; not past longest_rows), and go to the file otherwise."""
        long = s.ids.size > long_rows
        want = 0 if s.ids.size <= short_rows else (longest_stride if s.ids.size > longest_rows else long_stride) if long else stride
        place = where if want > 0 and where else ""
        reserved = 0
        if place and boundary_host_bytes > 0:  # every k-th layer's input and the output, fp32 rows of the stream's width
            with lock:  # (twice the stride only below longest_rows: the longest's spans then take more device memory than it has)
                for k in (want, 2 * want) if s.ids.size <= longest_rows else (want,):
                    if k not in mixes:
                        mixes[k] = kept_mixer_outputs(replicas[0].decoder, k)
                    need = ((decoder_layers // k + 2) * 4 + mixes[k] * 2) * int(s.ids.size) * hidden  # (fp32 boundaries, bf16 mixer outputs)
                    if in_host[0] + need <= boundary_host_bytes:
                        in_host[0] += need
                        reserved, place, want = need, "", k
                        break
        if want != u.stride:
            u.set_stride(want)
        if place != u._where:
            u.set_boundary_dir(place)
        return reserved

    def give_back(reserved: int) -> None:
        if reserved:
            with lock:
                in_host[0] -= reserved

    def backward_of(k, r, u, s, i, place, lp, lph, generated, scoring, t0, t1, tower_thread=None) -> Optional[Future]:
        """A trajectory's loss terms, backward (at its place), and the tower's part (on tower_thread when given: its
        future); its record."""
        recorded = np.asarray(s.log_probs, dtype=np.float32)[np.flatnonzero(s.mask)]
        same = int((lp[scoring].view(np.uint32) == recorded.view(np.uint32)).sum())
        head_same = int((lph[scoring].view(np.uint32) == np.asarray(s.head_log_probs, dtype=np.float32).view(np.uint32)).sum())
        terms = loss.head_terms(lp[scoring], lph[scoring], recorded, s.head_log_probs, s.ids[generated], s.head_ids, np.full(generated.size, advantages[i]),
                                tokens)
        dense = np.zeros(s.ids.size, dtype=np.float32)
        dense[scoring] = terms.dense
        u.set_place(place)
        t2 = time.time()
        u.backward(dense, scoring[terms.rows], terms.tokens, terms.values, keep=False)
        t3 = time.time()
        adjoint = u.adjoint_rows(np.flatnonzero(s.ids == image_token)) if train_tower and s.frames else None  # (before the next backward)
        with lock:
            record[place] = {"terms": terms, "loss": terms.loss, "kl": terms.kl * generated.size, "same": same, "compared": int(generated.size),
                             "head_same": head_same, "head_compared": int(s.head_log_probs.size), "forward": t1 - t0, "backward": t3 - t2, "tower": 0.0, "replica": k}
        log(f"  [{place}] replica {k} {s.name or i}: {s.ids.size} rows, {generated.size} generated, advantage {advantages[i]:+.4f}; forward {t1 - t0:.1f} s, "
            f"backward {t3 - t2:.1f} s; the sampler's log-probabilities {same} of {generated.size} the same bits")

        def ending() -> None:  # the tower's part and the place's end, in the places' order
            t4 = time.time()
            try:
                if adjoint is not None:
                    r.tower.backward(s.frames, adjoint, pixel_dtype)
                    optimizer.take_tower(r.tower.vision, place)
                optimizer.end_place(place)
            except BaseException as e:  # the replicas stop waiting for this place's turns
                with lock:
                    failed.append(e)
                optimizer.abort()
                raise
            with lock:
                record[place]["tower"] = time.time() - t4

        if tower_thread is None:
            ending()
            return None
        return tower_thread.submit(ending)

    def run(k: int, scoring_only: bool) -> None:
        r, u = replicas[k], updates[k]
        where = os.path.join(boundary_dir, f"replica{k}") if boundary_dir else ""
        if where:
            os.makedirs(where, exist_ok=True)
        # the tower's thread: the next trajectory's encode, then this one's tower part (FIFO: the tower's calls in order)
        tower_thread = ThreadPoolExecutor(1, thread_name_prefix=f"update-tower{k}") if behind and train_tower and not scoring_only else None
        endings: list[Future] = []

        def claim() -> Optional[int]:
            with lock:
                if failed or taken[0] >= len(order):
                    return None
                taken[0] += 1
                return taken[0] - 1

        try:
            place = claim()
            encoded = tower_thread.submit(encode, r, samples[order[place]]) if tower_thread is not None and place is not None else None
            while place is not None:
                i = order[place]
                s = samples[i]
                held = fit(u, s, where)
                try:
                    rows, targets, at_ids, generated, scoring = rows_of(r, s, encoded.result() if encoded is not None else None)
                    t0 = time.time()
                    lp, lph = u.forward(rows, targets, at_ids)
                    t1 = time.time()
                    if scoring_only:
                        with lock:
                            record[place]["after"] = loss.frozen_loss(record[place]["terms"], lp[scoring], lph[scoring])
                        place = claim()
                        continue
                    if tower_thread is not None:  # the next place now: its encode queued before this one's tower part
                        following = claim()
                        if following is not None:
                            encoded = tower_thread.submit(encode, r, samples[order[following]])
                    ended = backward_of(k, r, u, s, i, place, lp, lph, generated, scoring, t0, t1, tower_thread)
                    if ended is not None:
                        endings.append(ended)
                    place = following if tower_thread is not None else claim()
                finally:
                    give_back(held)
            for ended in endings:
                ended.result()
        except BaseException as e:  # the others stop at their next place, and stop waiting for this one's turns
            with lock:
                failed.append(e)
            if not scoring_only:
                optimizer.abort()
        finally:
            if tower_thread is not None:
                tower_thread.shutdown(wait=True)

    def set_up(k: int) -> None:  # the replica's decoder for the update: its sessions reset, the pool for the longest
        d = replicas[k].decoder
        for session in range(d.max_sessions):
            d.reset(session)
        pool = d.free_rows()
        if pool > 2 * need:
            d.resize_pool(need)
            pools[k] = pool
        updates[k] = lm.Update(d, chunk, stride)
        updates[k].set_optimizer(optimizer)

    def over() -> bool:
        with lock:
            return bool(failed) or taken[0] >= len(order)

    def join(k: int, t0: float) -> None:  # a joining replica: once it is ready, the places left (none left: it stays out)
        j = joining[k - regular]
        while not j.ready.wait(0.5):
            if over():
                return
        if over():
            return
        try:
            j.prepare()
            set_up(k)
        except BaseException as e:  # (as a failing place: the others stop)
            with lock:
                failed.append(e)
            optimizer.abort()
            return
        joined_at[k] = time.time() - t0
        run(k, False)

    def all_replicas(scoring_only: bool) -> float:
        t0 = time.time()
        taken[0] = 0
        threads = [threading.Thread(target=run, args=(k, scoring_only), name=f"update-replica{k}") for k in range(regular)]
        if not scoring_only:
            threads += [threading.Thread(target=join, args=(k, t0), name=f"update-joining{k}") for k in range(regular, len(replicas))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if failed:
            raise failed[0]
        return time.time() - t0

    try:
        for k in range(regular):
            set_up(k)
        seconds = {"passes": all_replicas(False)}
        if joining:  # the step writes their weights too: each one's batch over first
            t0 = time.time()
            for j in joining:
                j.ready.wait()
            seconds["joining_waited"] = time.time() - t0
            out["joined"] = {"replicas": len(joined_at), "places": sum(1 for p in record.values() if p["replica"] >= regular),
                             "at": {str(k): round(v, 1) for k, v in sorted(joined_at.items())}}
        places = range(len(order))
        for key in ("forward", "backward", "tower"):
            seconds[key] = sum(record[p][key] for p in places)
        t0 = time.time()
        result = optimizer.step(lr)
        seconds["step"] = time.time() - t0
        loss_before = 0.0
        kl = 0.0
        for p in places:  # (in the batch's order: the same sums whatever the replicas)
            loss_before += record[p]["loss"]
            kl += record[p]["kl"]
        out.update(loss=loss_before, kl=kl / max(tokens, 1), norm=result["norm"], coefficient=result["coefficient"], skipped=result["skipped"],
                   parameters=result["parameters"], predicted=result["predicted"], changed=result["changed"], predicted_tower=result["predicted_tower"],
                   changed_tower=result["changed_tower"], same_bits=sum(record[p]["same"] for p in places), compared=sum(record[p]["compared"] for p in places),
                   head_same_bits=sum(record[p]["head_same"] for p in places), head_compared=sum(record[p]["head_compared"] for p in places))
        if check:
            for r in replicas[:regular]:
                for session in range(r.decoder.max_sessions):
                    r.decoder.reset(session)
            seconds["check"] = all_replicas(True)
            loss_after = 0.0
            for p in places:
                loss_after += record[p]["after"]
            out.update(loss_after=loss_after, measured=loss_after - loss_before)
    finally:  # every decoder as the rollout wants it, whatever happened (a joining one only if it joined: else it samples still)
        for k, r in enumerate(replicas):
            if k >= regular and updates[k] is None:
                continue
            if updates[k] is not None:
                updates[k].close()
            for session in range(r.decoder.max_sessions):
                r.decoder.reset(session)
            if pools[k] is not None:
                r.decoder.resize_pool(pools[k])
    out["seconds"] = {k: round(v, 1) for k, v in seconds.items()}
    out["seconds"]["total"] = round(time.time() - began, 1)
    return out
