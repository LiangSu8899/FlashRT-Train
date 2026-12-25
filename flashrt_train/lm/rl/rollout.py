"""Episodes of a robot-use policy in simulation, as one loop: the native decoder's sessions on one side, a pool of
simulator processes on the other, and between them the conversation (chat.py, protocol.py). No trainer framework, no
actor system, no configuration language: a loop that

    starts trajectories while sessions are free,
    takes the simulators' replies and turns each into the next user turn (its frames' rows computed on a thread
    beside the loop, whose steps go on meanwhile),
    makes one call of the decoder (a step of every answer in progress, a piece of the prompts not yet held),
    takes the finished answers, reads their action and hands it to a simulator,

and writes, per trajectory, what an update needs: the tokens, which of them the model generated, and the
log-probabilities they were sampled with. A trajectory's episode is stateless on the simulator's side: every call
replays its native actions, so a lost call restarts the trajectory and nothing else.

    python -m flashrt_train.lm.rl.rollout --model DIR --episodes FILE --run DIR --family-root DIR \\
        --sim-python PY --libero-mesa DIR --libero-config DIR [--devices 0,1] [--sessions 6] ...

The image rows come from the native tower and the processor written out in numpy (flashrt_train/lm/vision.py);
--vision host computes them with the family's tower from transformers instead, for comparisons.

The loop is a Collector (the simulators, the decoder and its server, made once); collect() runs a list of
trajectories to their ends and can be called again, with the decoder's weights changed in between (train.py).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import numpy as np

from flashrt_train.lm.rl import protocol
from flashrt_train.lm.rl.chat import THINK_END, Chat
from flashrt_train.lm.rl.sims import EpisodeLost, Sims, libero_variables

MAX_RESTARTS = 2  # of a trajectory whose simulator call was lost: a third lost run in a row fails it
DRAFT_ROOM = 16   # rows a step's drafts may take past a session's last token


def episodes_of(path: str) -> tuple[str, str, list[dict[str, Any]]]:
    """An episode file's env class, the key its tasks are grouped by, and its episodes: every combination of the
    values its ``env`` gives each key ("a-b,c" for integers)."""
    with open(path) as f:
        spec = json.load(f)

    def values(v):
        if not isinstance(v, str):
            return list(v)
        out: list[int] = []
        for part in v.split(","):
            if "-" in part:
                first, last = part.split("-")
                out.extend(range(int(first), int(last) + 1))
            elif part.strip():
                out.append(int(part))
        return out

    episodes = []
    for product in spec["env"] if isinstance(spec["env"], list) else [spec["env"]]:
        keys = list(product)
        for combination in itertools.product(*[values(v) for v in product.values()]):
            episodes.append(dict(zip(keys, combination)))
    return spec["env_class"], spec["data_source"], episodes


@dataclass(eq=False)
class Trajectory:
    index: int  # of its episode in the run
    env_args: dict[str, Any]
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    # the conversation: every token, and for the tokens after the first prompt whether the model generated them (1) or
    # the loop injected them (0), with the log-probability a generated token was sampled with
    ids: list[int] = field(default_factory=list)
    prompt: int = 0  # tokens of the first prompt
    mask: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    closed: bool = False  # the last answer ended with its own closing marker
    head_ids: list[Any] = field(default_factory=list)  # per answer, [its tokens, k]: the sampler's heads
    head_log_probs: list[Any] = field(default_factory=list)
    frames: list[tuple[int, int, bytes]] = field(default_factory=list)  # every frame shown, in order
    embeds: dict[int, Any] = field(default_factory=dict)
    # the episode
    task: str = ""
    history: list[list[float]] = field(default_factory=list)  # the native actions executed
    chunks: int = 0  # the model's actions carried out
    chunk_rewards: list[float] = field(default_factory=list)
    done: bool = False
    success: bool = False
    end_reason: Optional[str] = None  # env | parse | budget | lost
    restarts: int = 0
    turns: list[dict[str, Any]] = field(default_factory=list)
    started: float = 0.0
    group: Any = None  # the group its update compares it within (the trajectories of one episode in one step)
    seed_key: Any = None  # (the step's tag, its place in the step's list): what its draws' seed is made from
    # in flight
    sim: Any = None  # the future of a simulator call
    action: Any = None  # the action that call carries out (None: the initial observation)
    asked: float = 0.0
    looking: Any = None  # the future of the new frames' rows
    request: Any = None

    def reset(self) -> None:
        self.uid = uuid.uuid4().hex
        self.ids, self.prompt, self.mask, self.log_probs, self.frames, self.embeds = [], 0, [], [], [], {}
        self.head_ids, self.head_log_probs = [], []
        self.history, self.chunks, self.chunk_rewards, self.done, self.success, self.turns = [], 0, [], False, False, []


def add_arguments(p: argparse.ArgumentParser) -> None:
    """The loop's options (rollout.py's and train.py's)."""
    p.add_argument("--model", required=True, help="the checkpoint directory")
    p.add_argument("--episodes", required=True, help="an episode file")
    p.add_argument("--run", required=True, help="the run directory")
    p.add_argument("--family-root", required=True, help="the environment family's repository root (its package on the simulators' path)")
    p.add_argument("--sim-python", required=True, help="the simulator's Python")
    p.add_argument("--libero-mesa", required=True)
    p.add_argument("--libero-config", required=True)
    p.add_argument("--sims", type=int, default=16, help="simulator processes")
    p.add_argument("--devices", default="0", help="the replicas' devices: one device, or two for a model in two shares; replicas separated by ';' (0,1;2,3)")
    p.add_argument("--profile", default="fp32_stream")
    p.add_argument("--sessions", type=int, default=6, help="trajectories generating at once, on each replica")
    p.add_argument("--extra-sessions", type=int, default=10, help="sessions kept beyond them")
    p.add_argument("--start-order", choices=("longest", "given"), default="longest", help="with one sampling replica, which of a step's trajectories "
                   "start first: longest, those of the tasks that generated most when they last ran; given, the list's order (the same bits)")
    p.add_argument("--n", type=int, default=1, help="trajectories per episode (a group)")
    p.add_argument("--max-prompt", type=int, default=4096)
    p.add_argument("--response-budget", type=int, default=160000, help="tokens of an episode after its first prompt")
    p.add_argument("--pool-rows", type=int, default=1_000_000)
    p.add_argument("--drafts", type=int, default=3)
    p.add_argument("--draft-list", default=None, help="a safetensors file with ``ids``")
    p.add_argument("--prefill-rows", type=int, default=256)
    p.add_argument("--pixel-dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--vision", default="native", choices=["native", "host"])
    p.add_argument("--tower-devices", default="all", choices=["all", "first"], help="the devices of a replica that its image tower works on: "
                   "all of them, each with a copy of the tower, or its first (the same bits)")
    p.add_argument("--tower-behind", default="on", choices=["on", "off"], help="new frames go through the tower on a thread beside the loop, "
                   "the steps of the answers in progress going on; off: between the steps (the same bits)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats-seconds", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=0, help="only the first episodes of the file (0: all)")
    p.add_argument("--save-frames", action="store_true", help="keep every frame with its trajectory")
    p.add_argument("--heads", type=int, default=0, help="keep the sampler's k most probable tokens per generated token (an update that centers its scores reads them)")


def devices_of(spec: str) -> list[list[int]]:
    """--devices: replicas separated by ';', each one device or its shares' devices (two or four) separated by ','."""
    layouts = [[int(d) for d in part.split(",") if d.strip()] for part in spec.split(";") if part.strip()]
    if not layouts or any(len(x) not in (1, 2, 4) for x in layouts):
        raise ValueError(f"--devices {spec!r}: replicas separated by ';', each of one, two or four devices")
    return layouts


def trajectory_seed(base: int, tag: Any, ordinal: int, restarts: int) -> int:
    """The seed of a trajectory's draws: from the run's seed, the step's tag, the trajectory's place in its step's list
    and its restarts (splitmix64 of their mix), whatever replica or session runs it, and whatever process (the tag by
    its text's CRC-32: Python's own hash of a string is salted per process)."""
    x = (int(base) * 0x9E3779B97F4A7C15 + zlib.crc32(str(tag).encode()) * 0xBF58476D1CE4E5B9 + ordinal * 0x94D049BB133111EB + restarts) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def task_lengths(ended: Iterable[tuple[str, int]]) -> dict[str, float]:
    """The mean of the tokens generated, per task, of ended trajectories' (task, tokens generated)."""
    tokens: dict[str, list[int]] = {}
    for task, generated in ended:
        tokens.setdefault(task, []).append(generated)
    return {task: sum(each) / len(each) for task, each in tokens.items()}


class Lane:
    """One replica's part of the loop: its decoder, the server over it, its tower (or the host's), the trajectories it
    is running. A lane is run by one thread at a time (the decoder's rule); ``looker``, when it has one, is the one
    thread that calls ``encode`` (the tower's rule) while trajectories run."""

    def __init__(self, index: int, decoder, server, encode, tower, looker: Optional[ThreadPoolExecutor] = None) -> None:
        self.index, self.decoder, self.server, self.encode, self.tower, self.looker = index, decoder, server, encode, tower, looker
        self.active: list[Trajectory] = []
        self.outside = {"sim_wait": 0.0, "idle": 0.0}


class Collector:
    """The simulators, the replicas (lanes: a decoder, its server and tower each) and the loop that runs trajectories
    on them: one lane runs in the caller's thread; several run a thread each, taking the next trajectory of the list
    when a session is free, over one pool of simulators. A trajectory's draws are seeded by the trajectory
    (trajectory_seed), so the tokens it gets do not depend on the lane or the session that runs it. ``keep_images``: a
    finished trajectory keeps its frames (what an update gives the tower, and a decoder encoded again); its image rows
    are let go when it ends either way. ``decoder``, ``server``, ``encode`` and ``tower`` are the first lane's.
    ``samplers``: the lanes that run trajectories are the first so many (default all); the others are made for an
    update alone (one session, caches for one trajectory: a trainer of the fixed-version pipeline, train.py)."""

    def __init__(self, a: argparse.Namespace, keep_images: bool = False, samplers: Optional[int] = None) -> None:
        self.a = a
        self.keep_images = keep_images
        os.makedirs(a.run, exist_ok=True)
        os.makedirs(os.path.join(a.run, "trajectories"), exist_ok=True)
        self.env_class, self.source_key, self.episodes = episodes_of(a.episodes)
        if a.limit:
            self.episodes = self.episodes[: a.limit]
        began = time.time()
        self.chat = Chat(a.model)
        self.sims = Sims(a.sims, a.sim_python, self.env_class, a.family_root, libero_variables(a.libero_mesa, a.libero_config), os.path.join(a.run, "sim"))
        self.facts = self.sims.facts
        self.cameras = self.facts["cameras"]
        self.tasks = self.sims.tasks(self.episodes)
        self.lengths: dict[str, float] = {}  # per task, what its trajectories generated in the last collect() that ran it
        print(f"{len(self.episodes)} episodes x {a.n}; {a.sims} simulators ready after {time.time() - began:.0f} s", flush=True)

        from flashrt_train import lm
        from flashrt_train.lm import serve, vision

        if a.vision == "host":  # the host's libraries first: loaded after the decoder's they do not resolve
            import torch  # noqa: F401
        layouts = devices_of(a.devices)
        if a.vision == "host" and len(layouts) > 1:
            raise ValueError("--vision host is a comparison of one replica")
        self.max_len = (a.max_prompt + a.response_budget + 255) // 256 * 256
        sessions = a.sessions + a.extra_sessions
        draft_ids = None
        if a.draft_list and a.drafts > 0:
            from safetensors.numpy import load_file

            draft_ids = load_file(a.draft_list)["ids"]

        samples = len(layouts) if samplers is None else samplers
        if not 1 <= samples <= len(layouts):
            raise ValueError(f"{samplers} sampling replicas of {len(layouts)}")

        def make(index: int, devices: list[int]) -> Lane:
            trains = index >= samples  # a trainer's decoder: the update's one session, caches for one trajectory
            decoder = lm.Decoder(a.model, 1 if trains else sessions, self.max_len, a.profile, devices if len(devices) > 1 else devices,
                                 pool_rows=self.max_len if trains else min(a.pool_rows, sessions * self.max_len))
            if a.vision == "host":  # the family's tower from transformers, for comparisons with the native one
                from flashrt_train.hosts.transformers.qwen3_5_vision import VisionTower
                import torch
                from PIL import Image as Picture

                host_tower = VisionTower(a.model, device=f"cuda:{devices[0]}")
                host_pixels = torch.bfloat16 if a.pixel_dtype == "bf16" else torch.float32

                def encode(frames):
                    return host_tower.encode([Picture.frombytes("RGB", (w, h), data) for h, w, data in frames], decoder.embed_dtype, host_pixels)
                tower = None
            else:
                tower = vision.Tower(a.model, devices[0], devices[1:] if a.tower_devices == "all" else ())

                def encode(frames):
                    return tower.encode([np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3) for h, w, data in frames], decoder.embed_dtype, a.pixel_dtype)
            if draft_ids is not None and decoder.has_draft_head:
                decoder.set_draft_list(draft_ids)
            if a.heads:
                decoder.set_heads(a.heads)
            server = serve.Server(decoder, self.chat.image_pad, drafts=a.drafts, prefill_rows=a.prefill_rows, seed=a.seed)
            looker = ThreadPoolExecutor(1, thread_name_prefix=f"look{index}") if tower is not None and a.tower_behind == "on" and not trains else None
            return Lane(index, decoder, server, encode, tower, looker)

        if len(layouts) == 1:
            self.lanes = [make(0, layouts[0])]
        else:  # (a decoder's load is a thread's work: the replicas load at once)
            made: list[Any] = [None] * len(layouts)

            def load(k: int) -> None:
                try:
                    made[k] = make(k, layouts[k])
                except BaseException as e:  # noqa: BLE001
                    made[k] = e

            threads = [threading.Thread(target=load, args=(k,)) for k in range(len(layouts))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for m in made:
                if isinstance(m, BaseException):
                    raise m
            self.lanes = made
        self.samplers = self.lanes[:samples]
        first = self.lanes[0]
        self.decoder, self.server, self.encode, self.tower = first.decoder, first.server, first.encode, first.tower
        print(f"{len(self.lanes)} replica(s) ({a.devices}) ready after {time.time() - began:.0f} s", flush=True)
        print(f"decoder ready after {time.time() - began:.0f} s", flush=True)
        self.lock = threading.Lock()  # the shared lists, logs and counters, between the lanes' threads
        self.episodes_log = open(os.path.join(a.run, "episodes.jsonl"), "a")
        self.stats_path = os.path.join(a.run, "flashrt_stats.jsonl")
        self.outside = {"sim_wait": 0.0, "idle": 0.0}
        self.started = time.time()  # of the first collect()
        self.active: list[Trajectory] = []
        self.finished: list[Trajectory] = []  # of the last collect(), as they ended
        self.waiting: list[Trajectory] = []

    def close(self) -> None:
        self.sims.close()
        self.episodes_log.close()

    def forget(self) -> None:
        """Every lane's server forgets what its sessions held (an update takes the sessions; new weights)."""
        for lane in self.lanes:
            lane.server.forget()

    def trajectories(self, episodes: list[int], tag: Any = None) -> list[Trajectory]:
        """``n`` new trajectories of each of the episodes (indices into the file's), a group each: (tag, the episode's
        place in the list)."""
        out = [Trajectory(index, self.episodes[index], group=(tag, g)) for g, index in enumerate(episodes) for _ in range(self.a.n)]
        for ordinal, t in enumerate(out):
            t.seed_key = (tag, ordinal)
        return out

    # ---- a trajectory's events --------------------------------------------------------------------------------
    def _image_of(self, lane: Lane, t: Trajectory):
        def image(index: int):
            if index not in t.embeds:  # the frames from this one on, in one call of the tower
                for offset, encoded in enumerate(lane.encode(t.frames[index:])):
                    t.embeds[index + offset] = encoded
            return t.embeds[index]

        return image

    def _ask(self, t: Trajectory, action: Any) -> None:
        t.action, t.asked = action, time.time()
        t.sim = self.sims.submit(t.env_args, list(t.history), action)

    def _look(self, lane: Lane, t: Trajectory) -> None:
        """The answer to what the trajectory was just shown: asked for once the new frames' rows are there."""
        if lane.looker is None:  # (the server asks for them when it starts on the prompt: _image_of)
            self._generate(lane, t)
        else:
            t.looking = lane.looker.submit(lane.encode, t.frames[len(t.embeds):])

    def _seen(self, lane: Lane, t: Trajectory) -> None:
        looked, t.looking = t.looking, None
        for encoded in looked.result():
            t.embeds[len(t.embeds)] = encoded
        self._generate(lane, t)

    def _generate(self, lane: Lane, t: Trajectory) -> None:
        budget = self.a.response_budget - len(t.mask)
        room = self.max_len - len(t.ids) - DRAFT_ROOM
        tag, ordinal = t.seed_key if t.seed_key is not None else (None, t.index)
        seed = trajectory_seed(self.a.seed, tag, ordinal, t.restarts)
        t.request = lane.server.submit(np.asarray(t.ids, dtype=np.int64), max(1, min(budget, room)), self.chat.stops, self.a.temperature, self._image_of(lane, t),
                                       seed=seed, tag=t)

    def _end(self, lane: Lane, t: Trajectory, reason: str) -> None:
        a = self.a
        t.end_reason = reason
        lane.active.remove(t)
        record = {
            "index": t.index, "env": t.env_args, "task": t.task, self.source_key: t.env_args.get(self.source_key), "uid": t.uid,
            "success": t.success, "done": t.done, "end_reason": reason, "num_chunks": t.chunks, "executed_steps": len(t.history),
            "tokens": len(t.ids), "generated": int(sum(t.mask)), "turns": len(t.turns), "restarts": t.restarts,
            "seconds": round(time.time() - t.started, 1), "ended": round(time.time() - self.started, 1), "replica": lane.index,
            "step": t.seed_key[0] if t.seed_key is not None else None, "place": t.seed_key[1] if t.seed_key is not None else None,
        }
        arrays = {
            "ids": np.asarray(t.ids, dtype=np.int64), "prompt": np.int64(t.prompt), "mask": np.asarray(t.mask, dtype=np.uint8),
            "log_probs": np.asarray(t.log_probs, dtype=np.float32), "chunk_rewards": np.asarray(t.chunk_rewards, dtype=np.float32),
            "history": np.asarray(t.history, dtype=np.float64).reshape(len(t.history), -1) if t.history else np.zeros((0, 0)),  # (none: ended before its first action)
            "success": np.bool_(t.success),
        }
        if t.head_ids:  # of the generated tokens, in order
            arrays["head_ids"] = np.concatenate(t.head_ids)
            arrays["head_log_probs"] = np.concatenate(t.head_log_probs)
        if a.save_frames and t.frames:
            arrays["frames"] = np.stack([np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3) for h, w, data in t.frames])
        np.savez(os.path.join(a.run, "trajectories", f"{t.index:05d}_{t.uid[:8]}.npz"), **arrays)
        t.embeds = {}
        if not self.keep_images:
            t.frames = []
        with self.lock:
            self.finished.append(t)
            self.episodes_log.write(json.dumps(record) + "\n")
            self.episodes_log.flush()
        print(f"EPISODE_END {json.dumps(record)}", flush=True)

    def _lost(self, lane: Lane, t: Trajectory, exc: BaseException) -> None:
        if t.restarts == MAX_RESTARTS:
            print(f"TRAJECTORY_LOST index={t.index} env={t.env_args}: {exc}", flush=True)
            self._end(lane, t, "lost")
            return
        t.restarts += 1
        print(f"TRAJECTORY_RESTART index={t.index} env={t.env_args} restart={t.restarts}: {exc}", flush=True)
        t.reset()
        self._ask(t, None)

    def _observed(self, lane: Lane, t: Trajectory, result: dict[str, Any]) -> None:
        """A simulator's reply: the episode's first observation, or what the last action did."""
        a, chat, facts = self.a, self.chat, self.facts
        first = t.action is None
        if not first:
            t.history.extend(result["actions"])
            t.chunk_rewards.append(float(sum(result["rewards"])))
            t.chunks += 1
            t.done = bool(result["done"])
            t.success = t.done and sum(result["rewards"]) > 0.0
            t.turns[-1]["sim_seconds"] = round(time.time() - t.asked, 2)
            t.turns[-1]["executed"] = len(result["actions"])
            if t.done:
                self._end(lane, t, "env")
                return
        text = protocol.turn_text(result["state"], facts["reminder"])
        sizes = [(h, w) for h, w, _ in result["images"]]
        if first:
            t.task = result["task"]
            system = protocol.system_prompt(facts["system_prompt"], result["environment"], result["instruction"])
            t.ids = chat.first_prompt(system, text, self.cameras, sizes)
            t.prompt = len(t.ids)
            if t.prompt > a.max_prompt:
                raise ValueError(f"a first prompt of {t.prompt} tokens exceeds --max-prompt {a.max_prompt}")
        else:
            turn = chat.next_turn(text, self.cameras, sizes, t.closed)
            if len(t.mask) + len(turn) >= a.response_budget:  # the turn does not fit: nothing of it is kept
                self._end(lane, t, "budget")
                return
            t.ids += turn
            t.mask += [0] * len(turn)
            t.log_probs += [0.0] * len(turn)
        t.frames += [tuple(frame) for frame in result["images"]]
        self._look(lane, t)

    def _answered(self, lane: Lane, t: Trajectory, request) -> None:
        a, chat = self.a, self.chat
        # the stop token is the answer's last token, sampled like the others (the host's loop keeps it so too)
        tokens, log_probs = list(request.tokens), list(request.log_probs)
        stopped = request.stop_reason == "stop"
        t.closed = stopped and tokens[-1] == chat.im_end
        t.ids += tokens
        t.mask += [1] * len(tokens)
        t.log_probs += [float(x) for x in log_probs]
        if request.head_ids:
            t.head_ids.append(np.concatenate(request.head_ids)[: len(tokens)])
            t.head_log_probs.append(np.concatenate(request.head_log_probs)[: len(tokens)])
        t.turns.append({"tokens": len(tokens), "steps": request.steps, "drafted": request.drafted, "held": request.held, "stop": request.stop_reason})
        t.request = None
        if len(t.mask) >= a.response_budget:
            self._end(lane, t, "budget")
            return
        try:
            action = protocol.action_of(chat.decode(tokens[:-1] if stopped else tokens), THINK_END, self.facts["schema"])
        except protocol.NoAction as exc:
            print(f"PARSE_FAILURE index={t.index} env={t.env_args} error={str(exc)!r}", flush=True)
            self._end(lane, t, "parse")
            return
        self._ask(t, action)

    # ---- the loop ----------------------------------------------------------------------------------------------
    def _run(self, lane: Lane) -> None:
        """A lane's loop: trajectories from the shared list while its sessions allow, until the list and the lane are
        empty."""
        a, server, decoder, sims = self.a, lane.server, lane.decoder, self.sims
        last_stats = time.time()
        while True:
            with self.lock:
                while self.waiting and len(lane.active) < a.sessions:
                    t = self.waiting.pop()
                    t.started = time.time()
                    lane.active.append(t)
                    self._ask(t, None)
                if self.failed or (not self.waiting and not lane.active):
                    return
            for t in [t for t in lane.active if t.sim is not None and t.sim.done()]:
                future, t.sim = t.sim, None
                try:
                    result = future.result()
                except EpisodeLost as exc:
                    self._lost(lane, t, exc)
                    continue
                self._observed(lane, t, result)
            for t in [t for t in lane.active if t.looking is not None and t.looking.done()]:
                self._seen(lane, t)
            if server.idle():
                tick = time.time()
                time.sleep(0.002)
                lane.outside["sim_wait" if lane.active else "idle"] += time.time() - tick
            else:
                for request in server.tick():
                    self._answered(lane, request.tag, request)
            if time.time() - last_stats >= a.stats_seconds:
                last_stats = time.time()
                record = {"time": round(last_stats, 1), "replica": lane.index, **server.stats, **decoder.times(), "decoding": len(server.decoding),
                          "filling": len(server.filling), "waiting": len(server.waiting), "sessions": sum(1 for s in server.sessions if s.length),
                          "active": len(lane.active), "at_simulator": sum(1 for t in lane.active if t.sim is not None),
                          "at_tower": sum(1 for t in lane.active if t.looking is not None), "sim_calls": sims.calls,
                          "sim_seconds": round(sims.seconds, 1), "no_request_seconds": round(lane.outside["sim_wait"], 1)}
                with self.lock:
                    with open(self.stats_path, "a") as f:
                        f.write(json.dumps(record) + "\n")

    def start_order(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        """The trajectories as they start. A batch is over when its last trajectory is, and one that runs to its
        budget takes most of the batch's time: started when a first one's session is free, it is what the batch waits
        for. So with --start-order longest those of the tasks that generated most when they last ran start first (a
        task not run yet counts as the mean of the others; equal ones in the given order). Of several lanes the first
        fills all its sessions from the list's front, which would give it the long ones: the given order there."""
        if self.a.start_order == "given" or len(self.samplers) > 1 or not self.lengths:
            return list(trajectories)
        unknown = sum(self.lengths.values()) / len(self.lengths)
        return sorted(trajectories, key=lambda t: -self.lengths.get(self.tasks[t.index], unknown))

    def collect(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        """Runs the trajectories to their ends, at most ``sessions`` at once on each lane, started in start_order's
        order; returns them in the given order, not as they ended: which of two ends first is the simulators' pace,
        and a step's sums follow the batch's order (two trajectories of the same rows are added in it,
        update.batch_order). A trajectory's tokens depend on neither (trajectory_seed)."""
        self.waiting = list(reversed(self.start_order(trajectories)))  # popped from the end
        self.finished = []
        self.failed: list[BaseException] = []

        def run(lane: Lane) -> None:
            try:
                self._run(lane)
            except BaseException as e:  # noqa: BLE001 (the other lanes stop at their next turn of the loop)
                with self.lock:
                    self.failed.append(e)

        try:
            if len(self.samplers) == 1:
                self._run(self.samplers[0])
            else:
                threads = [threading.Thread(target=run, args=(lane,), name=f"lane{lane.index}") for lane in self.samplers]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                if self.failed:
                    raise self.failed[0]
        except BaseException:
            for lane in self.samplers:
                for t in lane.active:  # what a later collect() must not find running
                    if t.request is not None:
                        lane.server.abort(t.request)
                    if t.looking is not None and not t.looking.cancel():
                        t.looking.exception()  # (over: the tower is free)
                lane.active = []
            self.waiting = []
            raise
        self.outside = {k: sum(lane.outside[k] for lane in self.samplers) for k in ("sim_wait", "idle")}
        self.lengths.update(task_lengths((t.task, sum(t.mask)) for t in self.finished if t.end_reason != "lost"))
        place = {id(t): k for k, t in enumerate(trajectories)}
        return sorted(self.finished, key=lambda t: place[id(t)])

    def summary(self, finished: list[Trajectory], seconds: float) -> dict[str, Any]:
        by_task: dict[str, list[int]] = {}
        for t in sorted(finished, key=lambda t: t.index):
            by_task.setdefault(t.task, []).append(int(t.success))
        times = [lane.decoder.times() for lane in self.samplers]
        summary = {
            "episodes": len(finished), "success": sum(int(t.success) for t in finished), "seconds": round(seconds, 1),
            "by_task": {task: "".join(str(v) for v in values) for task, values in sorted(by_task.items())},
            "end_reasons": {reason: sum(1 for t in finished if t.end_reason == reason) for reason in ("env", "parse", "budget", "lost")},
            "tokens": int(sum(lane.server.stats["tokens"] for lane in self.lanes)), "requests": int(sum(lane.server.stats["requests"] for lane in self.lanes)),
            **{k: (sum(t[k] for t in times) if isinstance(times[0][k], (int, float)) else times[0][k]) for k in times[0]},
            "sim_calls": self.sims.calls, "sim_seconds": round(self.sims.seconds, 1), "no_request_seconds": round(self.outside["sim_wait"], 1),
            "replicas": len(self.lanes),
        }
        summary["vision"], summary["pixel_dtype"] = self.a.vision, self.a.pixel_dtype  # what a replay must use to see the same bits
        return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    a = p.parse_args()
    collector = Collector(a)
    try:
        loop_started = time.time()
        collector.started = loop_started
        finished = collector.collect(collector.trajectories(list(range(len(collector.episodes)))))
    finally:
        collector.sims.close()
    summary = collector.summary(finished, time.time() - loop_started)
    with open(os.path.join(a.run, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
