"""Training a robot-use policy on its own rollouts with PEAR's recipe (GRPO groups, DAPO's filter of the groups
without variance, REINFORCE on the sampled tokens with score centering over the sampler's head, AdamW with the
global norm clipped), as one loop on one decoder:

    collect   groups of --n trajectories of the step's --groups episodes (rollout.Collector, the sampler's heads
              kept, the image rows kept for the update)
    update    the batch's loss and its gradient through the decoder, the optimizer's step (update.update_step),
              which rewrites the decoder's weights
    and again: the next step's rollouts run the updated policy.

The rollouts and the update compute with the same decoder: the update's forward gives the sampled tokens the
sampler's own bits, so the score centering's residuals are zero and nothing is scored twice for an "old" policy.

    python -m flashrt_train.lm.rl.train <the loop's options, rollout.py> --heads 32 --n 8 --groups 8 --steps 1 \\
        [--lr 1e-6] [--state-dir DIR] [--check] [--save DIR]

A step writes one line to <run>/train.jsonl (and prints it after STEP). The episodes of a step are the file's next
--groups, from the first, around. --update-from RUN makes the first step's batch the trajectories of an earlier run
(saved with --save-frames) instead of new rollouts: that step's update again, on the same decoder and devices.

--pipeline on (the fixed-version pipeline): the first replica of --devices samples, the others train, at once. Step
k's update (batch k, from the weights w_{k-1} to w_k) runs while batch k + 1 is sampled with the weights the sampler
holds, w_{k-1}; when both are over the sampler takes w_k (Decoder.copy_weights_from, the tower's too). Batch 1 is
sampled alone first, with the checkpoint's weights. So batch k is sampled with w_{k-2} (w_0 for the first two) and
trained from w_{k-1}: one version behind from the second step on (the loss as it is: no importance weights, the score
centering against the sampler's recorded heads), and which weights a batch is sampled with is fixed by its step, not
by which side ends first: a run's bits are those of --pipeline serial, the same steps one after the other.

--join on (the default with the pipeline): the sampler is one of the optimizer's replicas too, and once its batch is
over it takes the update's next places beside the trainers (it holds w_{k-1}, the weights the update computes its
gradients at; the batch's order makes it the same bits however many replicas run and when). The step then writes its
weights as the trainers' (no copy after it), so the step waits for its batch to be over. --join off: the trainers alone,
the weights copied to the sampler after the step.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np

from flashrt_train import lm
from flashrt_train.lm.rl import rollout, update


def host_room() -> int:
    """Bytes of memory this process may still take: the host's available memory, and under a memory cgroup (v2) its
    limit less what it holds that the kernel cannot reclaim (the other processes of the container count)."""
    room = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    room = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        if limit != "max":
            stat = {}
            with open("/sys/fs/cgroup/memory.stat") as f:
                for line in f:
                    key, value = line.split()
                    stat[key] = int(value)
            held = sum(stat.get(k, 0) for k in ("anon", "shmem", "kernel_stack", "pagetables", "slab_unreclaimable", "sock", "percpu"))
            room = int(limit) - held if room is None else min(room, int(limit) - held)
    except (OSError, ValueError):
        pass
    if room is None:
        raise RuntimeError("--grad-host-gb auto: no MemAvailable in /proc/meminfo")
    return room


def sample_of(t: rollout.Trajectory, encode) -> update.Sample:
    """The update's view of a trajectory; its image rows encoded again when the update reaches it (encode: the
    collector's, the rollout's tower and pixels: the same bits)."""
    return update.Sample(ids=np.asarray(t.ids, dtype=np.int64), prompt=t.prompt, mask=np.asarray(t.mask, dtype=bool), log_probs=np.asarray(t.log_probs, dtype=np.float32),
                         head_ids=np.concatenate(t.head_ids).astype(np.int64), head_log_probs=np.concatenate(t.head_log_probs).astype(np.float32),
                         reward=float(t.success), group=t.group, images=lambda f=list(t.frames): encode(f), name=f"{t.index}/{t.uid[:8]}",
                         frames=[np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3) for h, w, data in t.frames])


def saved_samples(run: str, encode, tag) -> tuple[list[update.Sample], list[dict]]:
    """A run's trajectories (saved with --save-frames) as a step's batch, in the order the loop's batch has (each one's
    place in its step's list; the records of a run made before they had it: as they ended): what sample_of makes of
    them, the frames read from the files (the bits the rollout gave the tower). The groups are the episodes (a step's
    episodes are distinct). Also the run's records."""
    with open(os.path.join(run, "episodes.jsonl")) as f:
        records = [json.loads(line) for line in f]
    records.sort(key=lambda r: (r.get("step") or 0, r.get("place") or 0))
    samples = []
    for r in records:
        if r["end_reason"] == "lost":
            continue
        path = os.path.join(run, "trajectories", f"{r['index']:05d}_{r['uid'][:8]}.npz")
        t = np.load(path)
        if "head_ids" not in t:
            continue
        if "frames" not in t:
            raise SystemExit(f"{path}: no frames (the run's rollouts were not saved with --save-frames)")
        frames = list(t["frames"])
        raw = [(int(x.shape[0]), int(x.shape[1]), x.tobytes()) for x in frames]
        samples.append(update.Sample(ids=t["ids"].astype(np.int64), prompt=int(t["prompt"]), mask=t["mask"].astype(bool), log_probs=t["log_probs"].astype(np.float32),
                                     head_ids=t["head_ids"].astype(np.int64), head_log_probs=t["head_log_probs"].astype(np.float32), reward=float(t["success"]),
                                     group=(tag, r["index"]), images=lambda f=raw: encode(f), name=f"{r['index']}/{r['uid'][:8]}", frames=frames))
    return samples, records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rollout.add_arguments(p)
    p.add_argument("--groups", type=int, default=8, help="episodes a step, a group of --n trajectories each")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--state-dir", default=None, help="the optimizer's masters and moments in files there (a local disk) instead of host memory")
    p.add_argument("--chunk", type=int, default=256, help="rows of an update call")
    p.add_argument("--stride", type=int, default=8, help="layers of a span the update computes again (the stream kept at every k-th layer: in host memory, or with --boundary-dir in a file)")
    p.add_argument("--check", action="store_true", help="after a step, score its batch again: the loss's change against the step's first-order prediction")
    p.add_argument("--save", default=None, help="a directory: the masters as a checkpoint there after the last step")
    p.add_argument("--frozen-tower", action="store_true", help="the image tower not trained (it is with --vision native otherwise, as the recipe trains it)")
    p.add_argument("--long-rows", type=int, default=40000, help="a trajectory of more rows takes --long-stride")
    p.add_argument("--long-stride", type=int, default=2)
    p.add_argument("--short-rows", type=int, default=12000, help="a trajectory of at most so many rows keeps every boundary on the device (stride 0)")
    p.add_argument("--longest-rows", type=int, default=100000, help="a trajectory of more rows takes --longest-stride")
    p.add_argument("--longest-stride", type=int, default=1)
    p.add_argument("--boundary-dir", default=None, help="a directory on a local disk for the kept boundaries of every trajectory with a stride")
    p.add_argument("--update-from", default=None, help="a run of the loop's whose rollouts were saved with --save-frames: the first step's batch is its "
                   "trajectories, in its batch's order, and the step makes no rollouts of its own (a step's update again, without its sampling)")
    p.add_argument("--grad-host-gb", default=None,
                   help="the accumulated gradients' budget of host memory (GB; with --state-dir), the others in the state files; 'auto': at every step's "
                        "update, the memory this process may still take less --grad-host-reserve-gb. Default: every gradient in host memory")
    p.add_argument("--grad-device-gb", default="", help="a share's device memory for the gradients of the parameters it alone holds (GB a share, comma-separated, e.g. 0,16; the same bits); default none")
    p.add_argument("--grad-host-reserve-gb", type=float, default=32.0, help="with --grad-host-gb auto: the memory left for the update's other arrays and the "
                                                                              "machine's other processes")
    p.add_argument("--boundary-host-gb", type=float, default=0.0, help="the update in the batch's order with --boundary-dir: host memory the kept "
                   "boundaries of the trajectories in flight may take (a trajectory's that fit stay there, the others go to the files)")
    p.add_argument("--ordered", action="store_true", help="the update in the batch's order (update.update_step_ordered) on one replica too: the "
                   "reference of several (with several replicas, --devices 0,1;2,3, it always is)")
    p.add_argument("--pipeline", choices=("off", "on", "serial"), default="off",
                   help="on: the first replica samples while the others train (the fixed-version pipeline, above); serial: the same steps one "
                        "after the other (its reference)")
    p.add_argument("--join", choices=("on", "off"), default="on", help="with --pipeline: the sampler takes the update's places beside the trainers once its "
                   "batch is over (the same bits; above)")
    a = p.parse_args()
    if a.pipeline != "off":
        if len(rollout.devices_of(a.devices)) < 2:
            p.error("--pipeline: a replica that samples and one that trains (--devices A;B)")
        if a.update_from or a.grad_host_gb is not None or a.grad_device_gb:
            p.error("--pipeline: no --update-from, --grad-host-gb or --grad-device-gb (its update is in the batch's order)")
        if a.vision != "native":
            p.error("--pipeline: the native tower (--vision native), which the sampler takes the trainer's weights of")
        return pipeline(p, a)
    if a.grad_host_gb is not None and not a.state_dir:
        p.error("--grad-host-gb needs --state-dir (the gradients past the budget go to the state files)")
    if a.heads <= 0:
        p.error("the update centers its scores over the sampler's head: --heads k")
    if a.n < 2:
        p.error("a group of one has no variance: --n 2 or more")
    ordered = a.ordered or len(rollout.devices_of(a.devices)) > 1
    if ordered and (a.grad_host_gb is not None or a.grad_device_gb):
        p.error("the update in the batch's order keeps the gradients in host memory: no --grad-host-gb or --grad-device-gb")
    collector = rollout.Collector(a, keep_images=True)
    decoder = collector.decoder
    t0 = time.time()
    fixed = a.grad_host_gb is not None and a.grad_host_gb != "auto"
    optimizer = lm.Optimizer(decoder, state_dir=a.state_dir, grad_host_bytes=int(float(a.grad_host_gb) * 1e9) if fixed else 0)
    for share, gb in enumerate(float(x) for x in a.grad_device_gb.split(",") if x):
        optimizer.set_grad_device_bytes(share, int(gb * 1e9))
    tower = None if a.frozen_tower else collector.tower
    if tower is not None:
        optimizer.add_vision(tower.vision)
    elif not a.frozen_tower:
        print("note: the host's tower (--vision host) is not trained", flush=True)
    for lane in collector.lanes[1:]:  # the other replicas: their weights written by every step, their gradients added in order
        optimizer.add_replica(lane.decoder, lane.tower.vision if tower is not None else None)
    if ordered:
        optimizer.set_ordered(True)
    replicas = [update.Replica(lane.decoder, lane.tower) for lane in collector.lanes]
    print(f"optimizer ready after {time.time() - t0:.0f} s (states {'in ' + a.state_dir if a.state_dir else 'in host memory'}; the tower "
          f"{'trained' if tower is not None else 'frozen'}; {len(replicas)} replica(s){', the batch in its order' if ordered else ''})", flush=True)
    log = open(os.path.join(a.run, "train.jsonl"), "a")
    at = 0
    try:
        for step in range(1, a.steps + 1):
            episodes = [(at + g) % len(collector.episodes) for g in range(a.groups)]
            at += a.groups
            t0 = time.time()
            collector.started = t0
            if step == 1 and a.update_from:
                samples, records = saved_samples(a.update_from, collector.encode, tag=step)
                trajectories = []
                ended = {"trajectories": len(records), "success": sum(int(r["success"]) for r in records),
                         "end_reasons": {k: sum(1 for r in records if r["end_reason"] == k) for k in ("env", "parse", "budget", "lost")},
                         "collect_seconds": 0.0, "generated": int(sum(r["generated"] for r in records)), "update_from": a.update_from}
                print(f"step {step}: {len(records)} trajectories of {a.update_from} (no rollouts), {ended['success']} succeeded; the update of {len(samples)}", flush=True)
            else:
                trajectories = collector.collect(collector.trajectories(episodes, tag=step))
                collected = time.time() - t0
                samples = [sample_of(t, collector.encode) for t in trajectories if t.end_reason != "lost" and t.head_ids]
                ended = {"trajectories": len(trajectories), "success": sum(int(t.success) for t in trajectories),
                         "end_reasons": {r: sum(1 for t in trajectories if t.end_reason == r) for r in ("env", "parse", "budget", "lost")},
                         "collect_seconds": round(collected, 1), "generated": int(sum(sum(t.mask) for t in trajectories))}
                print(f"step {step}: {len(trajectories)} trajectories in {collected:.0f} s, {ended['success']} succeeded; the update of {len(samples)}", flush=True)
            collector.forget()  # the update takes the sessions
            if a.grad_host_gb == "auto":
                room = host_room()
                budget = max(int(room - a.grad_host_reserve_gb * 1e9), 1)
                optimizer.set_grad_host_bytes(budget)
                print(f"the gradients' budget of host memory {budget / 1e9:.1f} GB (room {room / 1e9:.1f} GB, reserve {a.grad_host_reserve_gb:.0f} GB)", flush=True)
            if ordered:
                stats = update.update_step_ordered(replicas, optimizer, samples, a.lr, collector.chat.image_pad, a.chunk, a.stride, check=a.check,
                                                   log=lambda text: print(text, flush=True), pixel_dtype=a.pixel_dtype, long_rows=a.long_rows,
                                                   long_stride=a.long_stride, boundary_dir=a.boundary_dir, short_rows=a.short_rows, longest_rows=a.longest_rows,
                                                   longest_stride=a.longest_stride, train_tower=tower is not None,
                                                   boundary_host_bytes=int(a.boundary_host_gb * 1e9))
            else:
                stats = update.update_step(decoder, optimizer, samples, a.lr, collector.chat.image_pad, a.chunk, a.stride, check=a.check,
                                           log=lambda text: print(text, flush=True), tower=tower, pixel_dtype=a.pixel_dtype, long_rows=a.long_rows,
                                           long_stride=a.long_stride, boundary_dir=a.boundary_dir, short_rows=a.short_rows, longest_rows=a.longest_rows,
                                           longest_stride=a.longest_stride)
            collector.forget()  # the weights changed
            in_host, in_file = optimizer.grad_placement()
            stats["grad_bytes"] = {"host": in_host, "file": in_file, **({"device": optimizer.grad_device_used()} if a.grad_device_gb else {})}
            for t in trajectories:
                t.frames = []
            record = {"step": step, "episodes": episodes, **ended, **stats}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print("STEP " + json.dumps(record), flush=True)
        if a.save:
            t0 = time.time()
            optimizer.save(a.save)
            print(f"saved the masters to {a.save} in {time.time() - t0:.0f} s", flush=True)
    finally:
        collector.close()
        log.close()


def pipeline(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """--pipeline on | serial (the module's text)."""
    if a.heads <= 0:
        p.error("the update centers its scores over the sampler's head: --heads k")
    if a.n < 2:
        p.error("a group of one has no variance: --n 2 or more")
    collector = rollout.Collector(a, keep_images=True, samplers=1)
    samplers, trainers = collector.samplers, collector.lanes[len(collector.samplers):]
    lead = trainers[0]
    t0 = time.time()
    optimizer = lm.Optimizer(lead.decoder, state_dir=a.state_dir)
    tower = None if a.frozen_tower else lead.tower
    if tower is not None:
        optimizer.add_vision(tower.vision)
    join = a.join == "on"
    for lane in trainers[1:] + (samplers if join else []):
        optimizer.add_replica(lane.decoder, lane.tower.vision if tower is not None else None)
    optimizer.set_ordered(True)
    replicas = [update.Replica(lane.decoder, lane.tower) for lane in trainers]
    print(f"optimizer ready after {time.time() - t0:.0f} s (states {'in ' + a.state_dir if a.state_dir else 'in host memory'}; the tower "
          f"{'trained' if tower is not None else 'frozen'}; the pipeline {a.pipeline}: {len(samplers)} replica samples, {len(trainers)} train"
          f"{', the sampler joins the update when its batch is over' if join else ''})", flush=True)
    log = open(os.path.join(a.run, "train.jsonl"), "a")

    def sample(step: int) -> dict:
        """Batch `step`, on the sampler with the weights it holds."""
        episodes = [((step - 1) * a.groups + g) % len(collector.episodes) for g in range(a.groups)]
        t = time.time()
        collector.started = t
        trajectories = collector.collect(collector.trajectories(episodes, tag=step))
        seconds = time.time() - t
        print(f"batch {step}: {len(trajectories)} trajectories in {seconds:.0f} s, {sum(int(x.success) for x in trajectories)} succeeded", flush=True)
        return {"episodes": episodes, "trajectories": trajectories, "trajectories_count": len(trajectories),
                "success": sum(int(x.success) for x in trajectories),
                "end_reasons": {r: sum(1 for x in trajectories if x.end_reason == r) for r in ("env", "parse", "budget", "lost")},
                "collect_seconds": round(seconds, 1), "generated": int(sum(sum(x.mask) for x in trajectories)), "ended_at": time.time()}

    def handover() -> float:
        """The sampler takes the trainer's weights (the step's; joining, the step wrote them), and forgets what its
        sessions held."""
        t = time.time()
        for lane in samplers:
            if not join:
                lane.decoder.copy_weights_from(lead.decoder)
                if tower is not None:
                    lane.tower.vision.copy_parameters_from(tower.vision)
            lane.server.forget()
        return time.time() - t

    try:
        batch = sample(1)
        for step in range(1, a.steps + 1):
            slot = time.time()
            nxt: dict = {}
            ready = threading.Event()  # the sampler's batch over (or none to sample): it may join the update

            def sample_next(k=step + 1) -> None:
                try:
                    nxt["batch"] = sample(k)
                except BaseException as e:  # noqa: BLE001 (raised after the update)
                    nxt["failed"] = e
                finally:
                    ready.set()

            sampler = None
            if step < a.steps:
                if a.pipeline == "serial":
                    sample_next()
                else:
                    sampler = threading.Thread(target=sample_next, name="sampler")
                    sampler.start()
            else:
                ready.set()
            joining = [update.Joining(update.Replica(lane.decoder, lane.tower), ready, lane.server.forget) for lane in samplers] if join else []
            samples = [sample_of(t, lead.encode) for t in batch["trajectories"] if t.end_reason != "lost" and t.head_ids]
            print(f"step {step}: the update of {len(samples)} of batch {step} ({batch['success']} of {batch['trajectories_count']} succeeded)", flush=True)
            for lane in trainers:
                lane.server.forget()
            began = time.time()
            stats = update.update_step_ordered(replicas, optimizer, samples, a.lr, collector.chat.image_pad, a.chunk, a.stride, check=a.check,
                                               log=lambda text: print(text, flush=True), pixel_dtype=a.pixel_dtype, long_rows=a.long_rows,
                                               long_stride=a.long_stride, boundary_dir=a.boundary_dir, short_rows=a.short_rows, longest_rows=a.longest_rows,
                                               longest_stride=a.longest_stride, train_tower=tower is not None,
                                               boundary_host_bytes=int(a.boundary_host_gb * 1e9), joining=joining)
            updated = time.time()
            if sampler is not None:
                sampler.join()
            joined = time.time()
            if "failed" in nxt:
                raise nxt["failed"]
            copied = handover()
            for t in batch["trajectories"]:
                t.frames = []
            ended = {k: v for k, v in batch.items() if k not in ("trajectories", "ended_at", "trajectories_count")}
            ended["trajectories"] = batch["trajectories_count"]
            timing = {"slot": round(time.time() - slot, 1), "update": round(updated - began, 1), "handover": round(copied, 2),
                      **({"joined": stats.pop("joined")} if "joined" in stats else {})}
            if "batch" in nxt:
                timing["next_batch"] = nxt["batch"]["collect_seconds"]
                timing["trainer_waited"] = round(joined - updated, 1) if a.pipeline == "on" else 0.0
                timing["sampler_waited"] = round(max(0.0, updated - nxt["batch"]["ended_at"]), 1) if a.pipeline == "on" else 0.0
            record = {"step": step, **ended, **stats, "pipeline": {"mode": a.pipeline, "sampled_with": max(step - 2, 0), "trained_from": step - 1, **timing}}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print("STEP " + json.dumps(record), flush=True)
            batch = nxt.get("batch")
        if a.save:
            t0 = time.time()
            optimizer.save(a.save)
            print(f"saved the masters to {a.save} in {time.time() - t0:.0f} s", flush=True)
    finally:
        collector.close()
        log.close()


if __name__ == "__main__":
    main()
