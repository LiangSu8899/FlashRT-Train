"""verl rollout replicas served by the native decoder: ``actor_rollout_ref.rollout.name=flashrt``.

Importing this module registers the replica (``VERL_USE_EXTERNAL_MODULES=flashrt_train.hosts.verl.replica``, as
verl loads its plugins). A replica is one server actor on the replica's devices: one device holds the whole model, two
hold a share each (``tensor_model_parallel_size`` 1 or 2). The actor answers verl's token-in-token-out call

    generate(prompt_ids, sampling_params, request_id, image_data) -> TokenOutput

from a serving loop (flashrt_train/lm/serve.py) that runs on a thread of its own: every call carries the whole
conversation, the loop finds the session that holds its beginning and computes what is new. The adapter holds no
arithmetic of the language model; an image's embeddings are the host's (the family's vision tower from transformers,
flashrt_train/hosts/transformers).

Settings, under ``rollout.custom.flashrt`` (all optional):
    lib             libflashrt_train.so (else FRT_TRAIN_LIB)
    profile         "fp32_stream" (default) | "bf16"
    max_len         rows a session can hold (default: max_model_len; a multiple of 256)
    pool_rows       rows all sessions hold together: the attention caches' size (default: 1,000,000, at most
                    sessions x max_len). A session takes cache blocks as it grows; sessions between turns are given up,
                    the least recently used first, when a call needs room
    extra_sessions  sessions beyond max_num_seqs, kept for conversations between their turns (default 4)
    drafts          drafts a step (default 3; 0: no draft head)
    draft_list      a safetensors file with ``ids``: the tokens the draft head proposes from
    draft_window    rows of a session the draft head's attention looks at (default: all)
    pixel_dtype     "bf16" | "fp32": the image processor's pixel values are rounded to it before the vision tower. Set
                    it to the trainer's ``data.pixel_dtype``: the trainer computes from the pixel values its
                    trajectories carry, and those are stored in that dtype (default: as the processor gives them)
    prefill_rows    prompt rows given next to a decode step (default 256)
    stats           a file the server appends its counters to, one JSON line every ``stats_seconds`` (default 30)
What it does not do yet: top_p / top_k sampling, the sampler's top-k heads, weight updates from a trainer, sleep.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from typing import Any, Optional

import numpy as np
import ray

from verl.checkpoint_engine.base import CheckpointEngineWorker
from verl.single_controller.ray import RayClassWithInitArgs
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.rollout import base as rollout_base
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.replica import RolloutReplica, RolloutReplicaRegistry, TokenOutput

NAME = "flashrt"


class FlashRTServer:
    """One replica's server: the decoder, the host's vision tower and the serving loop, on the replica's devices."""

    def __init__(self, config, model_config, rollout_mode, workers, replica_rank: int, node_rank: int, gpus_per_node: int,
                 nnodes: int, cuda_visible_devices: str) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        self.config = omega_conf_to_dataclass(config)
        self.model_config = model_config
        self.replica_rank, self.node_rank = replica_rank, node_rank
        self.devices = list(range(len(cuda_visible_devices.split(","))))
        if len(self.devices) > 2:
            raise ValueError(f"a flashrt replica holds one or two devices, not {len(self.devices)}")
        custom = dict((self.config.get("custom") or {}).get("flashrt") or {})
        self.settings = custom
        if custom.get("lib"):
            os.environ["FRT_TRAIN_LIB"] = str(custom["lib"])
        self.global_steps = None
        self._address = ray.util.get_node_ip_address().strip("[]")
        self._inbox: queue.Queue = queue.Queue()
        self._wake = threading.Event()
        self._running = True
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._failure: Optional[BaseException] = None
        self._paused = False
        self._active = 0

    # ---- start ---------------------------------------------------------------------------------------------------
    async def launch_server(self, **_: Any) -> None:
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._serve, name="flashrt-serve", daemon=True)
        self._thread.start()
        while not self._ready.is_set():
            await asyncio.sleep(0.5)
        if self._failure is not None:
            raise RuntimeError(f"the flashrt server did not start: {self._failure!r}")

    def get_server_address(self):
        return self._address, 0  # no HTTP endpoint: verl reaches the server through its actor handle

    def get_rollout_config(self):
        return self.config

    def _build(self):
        from flashrt_train import lm
        from flashrt_train.lm import serve
        from flashrt_train.hosts.transformers.qwen3_5_vision import VisionTower

        s, config = self.settings, self.config
        path = self.model_config.local_path if getattr(self.model_config, "local_path", None) else self.model_config.path
        max_len = int(s.get("max_len") or int(config.max_model_len))
        max_len = (max_len + 255) // 256 * 256
        sessions = int(config.max_num_seqs) + int(s.get("extra_sessions", 4))
        pool_rows = min(int(s.get("pool_rows", 1_000_000)), sessions * max_len)
        self.decoder = lm.Decoder(path, sessions, max_len, str(s.get("profile", "fp32_stream")), self.devices if len(self.devices) > 1 else [],
                                  pool_rows=pool_rows)
        self.tower = VisionTower(path, device="cuda:0")
        pixel_dtype = s.get("pixel_dtype")
        if pixel_dtype not in (None, "bf16", "bfloat16", "fp32", "float32"):
            raise ValueError(f"rollout.custom.flashrt.pixel_dtype: bf16 or fp32, not {pixel_dtype!r}")
        import torch

        self.pixel_dtype = None if pixel_dtype is None else (torch.bfloat16 if str(pixel_dtype).startswith("bf") else torch.float32)
        drafts = int(s.get("drafts", 3))
        if s.get("draft_list") and self.decoder.has_draft_head and drafts > 0:
            from safetensors.numpy import load_file

            self.decoder.set_draft_list(load_file(str(s["draft_list"]))["ids"])
        elif self.decoder.has_draft_head and self.decoder.shares > 1 and drafts > 0:
            raise ValueError("a model in two shares drafts from a list: set rollout.custom.flashrt.draft_list")
        if s.get("draft_window") is not None:
            self.decoder.set_draft_window(int(s["draft_window"]))
        self.server = serve.Server(self.decoder, self.tower.image_token, drafts=drafts, prefill_rows=int(s.get("prefill_rows", 256)),
                                      seed=int(getattr(config, "seed", 0) or 0) + self.replica_rank)
        generation = getattr(self.model_config, "generation_config", None)
        eos = getattr(generation, "eos_token_id", None) if generation is not None else None
        if eos is None:
            with open(os.path.join(path, "generation_config.json")) as f:
                eos = json.load(f)["eos_token_id"]
        self.eos = [int(t) for t in (eos if isinstance(eos, (list, tuple)) else [eos])]
        self.max_len = max_len

    # ---- the serving thread ------------------------------------------------------------------------------------
    def _serve(self) -> None:
        try:
            self._build()
        except BaseException as exc:  # noqa: BLE001 the actor reports it
            self._failure = exc
            self._ready.set()
            return
        self._ready.set()
        stats_path, every = self.settings.get("stats"), float(self.settings.get("stats_seconds", 30))
        last = time.time()
        pending = {}
        while self._running:
            while True:
                try:
                    item = self._inbox.get_nowait()
                except queue.Empty:
                    break
                future, kwargs = item
                try:
                    pictures = kwargs.pop("pictures")
                    cache = {}

                    def image(index, pictures=pictures, cache=cache):
                        if index not in cache:  # the pictures from this one on, in one call of the tower
                            for offset, encoded in enumerate(self.tower.encode(pictures[index:], self.decoder.embed_dtype, self.pixel_dtype)):
                                cache[index + offset] = encoded
                        return cache[index]

                    request = self.server.submit(image=image if pictures else None, **kwargs)
                    pending[id(request)] = (request, future)
                except BaseException as exc:  # noqa: BLE001 the caller gets it
                    self._loop.call_soon_threadsafe(self._fail, future, exc)
            if self.server.idle():
                self._wake.wait(0.05)
                self._wake.clear()
            else:
                try:
                    finished = self.server.tick()
                except BaseException as exc:  # noqa: BLE001 every request in flight fails with it
                    for request, future in pending.values():
                        self._loop.call_soon_threadsafe(self._fail, future, exc)
                    pending.clear()
                    self._failure = exc
                    self._running = False
                    break
                for request in finished:
                    _, future = pending.pop(id(request))
                    self._loop.call_soon_threadsafe(self._done, future, request)
            if stats_path and time.time() - last >= every:
                last = time.time()
                record = {"time": round(last, 1), "replica": self.replica_rank, **self.server.stats, **self.decoder.times(),
                          "decoding": len(self.server.decoding), "filling": len(self.server.filling), "waiting": len(self.server.waiting),
                          "sessions": sum(1 for x in self.server.sessions if x.length)}
                with open(stats_path, "a") as f:
                    f.write(json.dumps(record) + "\n")

    @staticmethod
    def _done(future: asyncio.Future, request) -> None:
        if not future.done():
            future.set_result(request)

    @staticmethod
    def _fail(future: asyncio.Future, exc: BaseException) -> None:
        if not future.done():
            future.set_exception(exc)

    # ---- verl's calls ------------------------------------------------------------------------------------------
    async def generate(self, prompt_ids: list[int], sampling_params: dict[str, Any], request_id: str,
                       image_data: Optional[list[Any]] = None, video_data: Optional[list[Any]] = None,
                       audio_data: Optional[list[Any]] = None, mm_processor_kwargs: Optional[dict[str, Any]] = None,
                       priority: int = 0, **_: Any) -> TokenOutput:
        if video_data or audio_data:
            raise NotImplementedError("flashrt replicas take images only")
        if self._failure is not None:
            raise RuntimeError(f"the flashrt server has failed: {self._failure!r}")
        ids = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        params = dict(sampling_params)
        room = self.max_len - int(ids.size) - 16  # a step's drafts are rows past the last token
        if room < 1:
            raise ValueError(f"a prompt of {ids.size} tokens leaves no room in a session of {self.max_len} rows (rollout.custom.flashrt.max_len)")
        if "max_tokens" in params:
            budget = params.pop("max_tokens")
        elif "max_new_tokens" in params:
            budget = params.pop("max_new_tokens")
        else:
            budget = min(self.config.response_length, self.config.prompt_length + self.config.response_length - int(ids.size))
        budget = max(1, min(int(budget), room))
        temperature = float(params.get("temperature", 1.0))
        top_p, top_k = params.get("top_p", 1.0), params.get("top_k", -1)
        if (top_p is not None and float(top_p) < 1.0) or (top_k is not None and int(top_k) > 0):
            raise NotImplementedError("flashrt replicas sample the whole distribution: top_p 1.0, no top_k")
        if temperature <= 0.0:
            raise NotImplementedError("flashrt replicas sample: temperature > 0")
        stops = [] if params.get("ignore_eos", self.config.get("ignore_eos", False)) else list(self.eos)
        stops += [int(t) for t in (params.get("stop_token_ids") or [])]
        extra = {"global_steps": self.global_steps}
        while self._paused:  # between abort_all_requests and resume_generation
            await asyncio.sleep(0.05)
        future = asyncio.get_running_loop().create_future()
        self._inbox.put((future, dict(ids=ids, max_tokens=budget, stops=stops, temperature=temperature, pictures=list(image_data or []))))
        self._wake.set()
        self._active += 1
        try:
            request = await future
        finally:
            self._active -= 1
        extra["num_cached_tokens"] = int(request.held)
        extra["spec_num_draft_tokens"] = int(request.drafted)
        extra["spec_num_accepted_tokens"] = int(len(request.tokens) - request.steps)
        extra["spec_num_verify_steps"] = int(request.steps)
        stop_reason = "aborted" if request.stop_reason == "aborted" else "completed"
        wants = params.get("logprobs", False)
        return TokenOutput(token_ids=[int(t) for t in request.tokens], log_probs=[float(x) for x in request.log_probs] if wants else None,
                           stop_reason=stop_reason, num_preempted=0, extra_fields=extra)

    async def set_global_steps(self, global_steps: int) -> None:
        self.global_steps = global_steps

    async def wait_for_requests_to_drain(self) -> None:
        while self._active:
            await asyncio.sleep(0.05)

    async def abort_all_requests(self, reset_prefix_cache: bool = True, reject_request: bool = False) -> dict[str, Any]:
        self._paused = True  # requests in flight finish their turn; new ones wait for resume_generation
        return {"aborted_count": 0, "request_ids": []}

    async def abort_request(self, request_id: str, reset_prefix_cache: bool = True) -> dict[str, Any]:
        return {"aborted": False, "request_id": request_id, "error": "flashrt replicas finish the turns they started"}

    async def resume_generation(self) -> None:
        self._paused = False

    async def resume_engine_generation(self) -> None:
        self._paused = False

    async def open_submission_gate(self) -> None:
        self._paused = False

    async def wake_up(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def sleep(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def clear_kv_cache(self) -> None:
        return None  # a session is found by its tokens: one that no prompt extends is taken over when a slot is needed

    async def release_kv_cache(self) -> None:
        return None

    async def resume_kv_cache(self) -> None:
        return None

    async def start_profile(self, **kwargs: Any) -> None:
        return None

    async def stop_profile(self) -> None:
        return None


class ServerAdapter(BaseRollout):
    """What verl's worker on each of a replica's devices holds of its rollout engine: the weight updates of a trainer.
    A flashrt replica serves the checkpoint it loaded; a trainer's updates are not taken yet."""

    def __init__(self, config, model_config, device_mesh=None, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, model_config, device_mesh)

    async def resume(self, tags: list[str]) -> None:
        return None

    async def release(self) -> None:
        return None

    async def update_weights(self, weights, wire_format: str = "named_tensors", **kwargs: Any) -> None:
        raise NotImplementedError("flashrt replicas do not take a trainer's weight updates yet")


class FlashRTWorker(CheckpointEngineWorker):
    """verl's device-holding worker; the class lives here so that a worker's process imports this module, and with
    it the registrations below."""


class FlashRTReplica(RolloutReplica):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(FlashRTServer)

    def get_ray_class_with_init_args(self) -> RayClassWithInitArgs:
        return RayClassWithInitArgs(cls=ray.remote(FlashRTWorker), rollout_config=self.config, model_config=self.model_config,
                                    replica_rank=self.replica_rank)

    async def launch_servers(self) -> None:
        if self.nnodes != 1:
            raise NotImplementedError("a flashrt replica lives on one node")
        from verl.utils.device import get_resource_name

        infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (ray.get_runtime_context().get_node_id(), ray.get_runtime_context().get_accelerator_ids()[get_resource_name()][0])
                )
                for worker in self.workers
            ]
        )
        node_id = infos[0][0]
        devices = ",".join(info[1] for info in infos)
        server = self.server_class.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
            name=f"flashrt_server_{self.replica_rank}_0{self.name_suffix}",
            max_concurrency=self.max_concurrency,
        ).remote(
            config=self.config,
            model_config=self.model_config,
            rollout_mode=self.rollout_mode,
            workers=self.workers,
            replica_rank=self.replica_rank,
            node_rank=0,
            gpus_per_node=self.gpus_per_replica_node,
            nnodes=1,
            cuda_visible_devices=devices,
        )
        self.servers.append(server)
        await server.launch_server.remote()
        address, _ = await server.get_server_address.remote()
        self._server_handle = server
        self._server_address = f"{address}:flashrt-{self.replica_rank}"

    async def sleep(self) -> None:
        await self.servers[0].wait_for_requests_to_drain.remote()

    async def abort_all_requests(self, reject_request: bool = False) -> dict[str, Any]:
        results = await asyncio.gather(*[server.abort_all_requests.remote(reject_request=reject_request) for server in self.servers])
        return {"aborted_count": sum(r.get("aborted_count", 0) for r in results), "request_ids": [], "server_results": results}

    async def release_kv_cache(self) -> None:
        await self.servers[0].wait_for_requests_to_drain.remote()


RolloutReplicaRegistry.register(NAME, lambda: FlashRTReplica)
rollout_base._ROLLOUT_REGISTRY[(NAME, "async")] = f"{__name__}.ServerAdapter"
