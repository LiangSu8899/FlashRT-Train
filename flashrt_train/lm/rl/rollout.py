"""Episodes of a robot-use policy in simulation, as one loop: the native decoder's sessions on one side, a pool of
simulator processes on the other, and between them the conversation (chat.py, protocol.py). No trainer framework, no
actor system, no configuration language: a single thread that

    starts trajectories while sessions are free,
    takes the simulators' replies and turns each into the next user turn,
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
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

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
    # in flight
    sim: Any = None  # the future of a simulator call
    action: Any = None  # the action that call carries out (None: the initial observation)
    asked: float = 0.0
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
    p.add_argument("--devices", default="0", help="one device, or two for a model in two shares")
    p.add_argument("--profile", default="fp32_stream")
    p.add_argument("--sessions", type=int, default=6, help="trajectories generating at once")
    p.add_argument("--extra-sessions", type=int, default=10, help="sessions kept beyond them")
    p.add_argument("--n", type=int, default=1, help="trajectories per episode (a group)")
    p.add_argument("--max-prompt", type=int, default=4096)
    p.add_argument("--response-budget", type=int, default=160000, help="tokens of an episode after its first prompt")
    p.add_argument("--pool-rows", type=int, default=1_000_000)
    p.add_argument("--drafts", type=int, default=3)
    p.add_argument("--draft-list", default=None, help="a safetensors file with ``ids``")
    p.add_argument("--prefill-rows", type=int, default=256)
    p.add_argument("--pixel-dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--vision", default="native", choices=["native", "host"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats-seconds", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=0, help="only the first episodes of the file (0: all)")
    p.add_argument("--save-frames", action="store_true", help="keep every frame with its trajectory")
    p.add_argument("--heads", type=int, default=0, help="keep the sampler's k most probable tokens per generated token (an update that centers its scores reads them)")


class Collector:
    """The simulators, the decoder and its server, and the loop that runs trajectories on them. ``keep_images``: a
    finished trajectory keeps its frames (``frames``: what an update gives the tower, and the decoder encoded again);
    its image rows are let go when it ends either way."""

    def __init__(self, a: argparse.Namespace, keep_images: bool = False) -> None:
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
        print(f"{len(self.episodes)} episodes x {a.n}; {a.sims} simulators ready after {time.time() - began:.0f} s", flush=True)

        from flashrt_train import lm
        from flashrt_train.lm import serve, vision

        if a.vision == "host":  # the host's libraries first: loaded after the decoder's they do not resolve
            import torch  # noqa: F401
        devices = [int(d) for d in a.devices.split(",")]
        self.max_len = (a.max_prompt + a.response_budget + 255) // 256 * 256
        sessions = a.sessions + a.extra_sessions
        self.decoder = decoder = lm.Decoder(a.model, sessions, self.max_len, a.profile, devices if len(devices) > 1 else [],
                                            pool_rows=min(a.pool_rows, sessions * self.max_len))
        if a.vision == "host":  # the family's tower from transformers, for comparisons with the native one
            from flashrt_train.hosts.transformers.qwen3_5_vision import VisionTower
            import torch
            from PIL import Image as Picture

            host_tower = VisionTower(a.model, device=f"cuda:{devices[0]}")
            host_pixels = torch.bfloat16 if a.pixel_dtype == "bf16" else torch.float32

            def encode(frames):
                return host_tower.encode([Picture.frombytes("RGB", (w, h), data) for h, w, data in frames], decoder.embed_dtype, host_pixels)
        else:
            tower = vision.Tower(a.model, devices[0])

            def encode(frames):
                return tower.encode([np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3) for h, w, data in frames], decoder.embed_dtype, a.pixel_dtype)
        self.encode = encode
        self.tower = tower if a.vision == "native" else None  # the native tower: what an update can train
        if a.draft_list and decoder.has_draft_head and a.drafts > 0:
            from safetensors.numpy import load_file

            decoder.set_draft_list(load_file(a.draft_list)["ids"])
        if a.heads:
            decoder.set_heads(a.heads)
        self.server = serve.Server(decoder, self.chat.image_pad, drafts=a.drafts, prefill_rows=a.prefill_rows, seed=a.seed)
        print(f"decoder ready after {time.time() - began:.0f} s", flush=True)
        self.episodes_log = open(os.path.join(a.run, "episodes.jsonl"), "a")
        self.stats_path = os.path.join(a.run, "flashrt_stats.jsonl")
        self.outside = {"sim_wait": 0.0, "idle": 0.0}
        self.started = time.time()  # of the first collect()
        self.active: list[Trajectory] = []
        self.finished: list[Trajectory] = []  # of the last collect()

    def close(self) -> None:
        self.sims.close()
        self.episodes_log.close()

    def trajectories(self, episodes: list[int], tag: Any = None) -> list[Trajectory]:
        """``n`` new trajectories of each of the episodes (indices into the file's), a group each: (tag, the episode's
        place in the list)."""
        return [Trajectory(index, self.episodes[index], group=(tag, g)) for g, index in enumerate(episodes) for _ in range(self.a.n)]

    # ---- a trajectory's events --------------------------------------------------------------------------------
    def _image_of(self, t: Trajectory):
        def image(index: int):
            if index not in t.embeds:  # the frames from this one on, in one call of the tower
                for offset, encoded in enumerate(self.encode(t.frames[index:])):
                    t.embeds[index + offset] = encoded
            return t.embeds[index]

        return image

    def _ask(self, t: Trajectory, action: Any) -> None:
        t.action, t.asked = action, time.time()
        t.sim = self.sims.submit(t.env_args, list(t.history), action)

    def _generate(self, t: Trajectory) -> None:
        budget = self.a.response_budget - len(t.mask)
        room = self.max_len - len(t.ids) - DRAFT_ROOM
        t.request = self.server.submit(np.asarray(t.ids, dtype=np.int64), max(1, min(budget, room)), self.chat.stops, self.a.temperature, self._image_of(t), tag=t)

    def _end(self, t: Trajectory, reason: str) -> None:
        a = self.a
        t.end_reason = reason
        self.active.remove(t)
        self.finished.append(t)
        record = {
            "index": t.index, "env": t.env_args, "task": t.task, self.source_key: t.env_args.get(self.source_key), "uid": t.uid,
            "success": t.success, "done": t.done, "end_reason": reason, "num_chunks": t.chunks, "executed_steps": len(t.history),
            "tokens": len(t.ids), "generated": int(sum(t.mask)), "turns": len(t.turns), "restarts": t.restarts,
            "seconds": round(time.time() - t.started, 1), "ended": round(time.time() - self.started, 1),
        }
        self.episodes_log.write(json.dumps(record) + "\n")
        self.episodes_log.flush()
        arrays = {
            "ids": np.asarray(t.ids, dtype=np.int64), "prompt": np.int64(t.prompt), "mask": np.asarray(t.mask, dtype=np.uint8),
            "log_probs": np.asarray(t.log_probs, dtype=np.float32), "chunk_rewards": np.asarray(t.chunk_rewards, dtype=np.float32),
            "history": np.asarray(t.history, dtype=np.float64).reshape(len(t.history), -1), "success": np.bool_(t.success),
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
        print(f"EPISODE_END {json.dumps(record)}", flush=True)

    def _lost(self, t: Trajectory, exc: BaseException) -> None:
        if t.restarts == MAX_RESTARTS:
            print(f"TRAJECTORY_LOST index={t.index} env={t.env_args}: {exc}", flush=True)
            self._end(t, "lost")
            return
        t.restarts += 1
        print(f"TRAJECTORY_RESTART index={t.index} env={t.env_args} restart={t.restarts}: {exc}", flush=True)
        t.reset()
        self._ask(t, None)

    def _observed(self, t: Trajectory, result: dict[str, Any]) -> None:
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
                self._end(t, "env")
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
                self._end(t, "budget")
                return
            t.ids += turn
            t.mask += [0] * len(turn)
            t.log_probs += [0.0] * len(turn)
        t.frames += [tuple(frame) for frame in result["images"]]
        self._generate(t)

    def _answered(self, t: Trajectory, request) -> None:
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
            self._end(t, "budget")
            return
        try:
            action = protocol.action_of(chat.decode(tokens[:-1] if stopped else tokens), THINK_END, self.facts["schema"])
        except protocol.NoAction as exc:
            print(f"PARSE_FAILURE index={t.index} env={t.env_args} error={str(exc)!r}", flush=True)
            self._end(t, "parse")
            return
        self._ask(t, action)

    # ---- the loop ----------------------------------------------------------------------------------------------
    def collect(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        """Runs the trajectories to their ends, at most ``sessions`` at once, in their order; returns them as they
        ended."""
        a, server, sims, decoder = self.a, self.server, self.sims, self.decoder
        waiting = list(reversed(trajectories))  # popped from the end: the given order
        self.finished = []
        last_stats = time.time()
        try:
            while waiting or self.active:
                while waiting and len(self.active) < a.sessions:
                    t = waiting.pop()
                    t.started = time.time()
                    self.active.append(t)
                    self._ask(t, None)
                for t in [t for t in self.active if t.sim is not None and t.sim.done()]:
                    future, t.sim = t.sim, None
                    try:
                        result = future.result()
                    except EpisodeLost as exc:
                        self._lost(t, exc)
                        continue
                    self._observed(t, result)
                if server.idle():
                    tick = time.time()
                    time.sleep(0.002)
                    self.outside["sim_wait" if self.active else "idle"] += time.time() - tick
                else:
                    for request in server.tick():
                        self._answered(request.tag, request)
                if time.time() - last_stats >= a.stats_seconds:
                    last_stats = time.time()
                    record = {"time": round(last_stats, 1), "replica": 0, **server.stats, **decoder.times(), "decoding": len(server.decoding),
                              "filling": len(server.filling), "waiting": len(server.waiting), "sessions": sum(1 for s in server.sessions if s.length),
                              "active": len(self.active), "at_simulator": sum(1 for t in self.active if t.sim is not None), "sim_calls": sims.calls,
                              "sim_seconds": round(sims.seconds, 1), "no_request_seconds": round(self.outside["sim_wait"], 1)}
                    with open(self.stats_path, "a") as f:
                        f.write(json.dumps(record) + "\n")
        except BaseException:
            for t in self.active:  # what a later collect() must not find running
                if t.request is not None:
                    server.abort(t.request)
            self.active = []
            raise
        return list(self.finished)

    def summary(self, finished: list[Trajectory], seconds: float) -> dict[str, Any]:
        by_task: dict[str, list[int]] = {}
        for t in sorted(finished, key=lambda t: t.index):
            by_task.setdefault(t.task, []).append(int(t.success))
        summary = {
            "episodes": len(finished), "success": sum(int(t.success) for t in finished), "seconds": round(seconds, 1),
            "by_task": {task: "".join(str(v) for v in values) for task, values in sorted(by_task.items())},
            "end_reasons": {reason: sum(1 for t in finished if t.end_reason == reason) for reason in ("env", "parse", "budget", "lost")},
            "tokens": int(self.server.stats["tokens"]), "requests": int(self.server.stats["requests"]), **{k: v for k, v in self.decoder.times().items()},
            "sim_calls": self.sims.calls, "sim_seconds": round(self.sims.seconds, 1), "no_request_seconds": round(self.outside["sim_wait"], 1),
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
