"""pi0.5 on LIBERO through FlashRT-Train's policy schedule: the environments, the observation, the sampler's schedule.

The trainer's process (this file) holds the policy; every environment is a process of the simulator's own Python
(libero_env_server.py), since the simulator pins a numerical stack the trainer does not share. The observation follows
openpi's LIBERO policy as RLinf's `pi05_libero` configures it: the agent view and the wrist view, the third camera
absent, the task text as the prompt (no state in it), actions unnormalized by the checkpoint's quantile statistics.
"""

import json
import os
import pathlib
import runpy
import subprocess

import numpy as np
import torch

import pipes

ACTION_DIM, ENV_ACTION_DIM = 32, 7
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


class Tasks:
    """A LIBERO suite's task names and initial states, read from its files (the simulator package is not imported here)."""

    def __init__(self, libero_root, suite):
        root = pathlib.Path(libero_root) / "libero" / "libero"
        self.suite = suite
        self.names = runpy.run_path(str(root / "benchmark" / "libero_suite_task_map.py"))["libero_task_map"][suite]
        self._init_dir = root / "init_files" / suite

    def init_states(self, task):
        states = torch.load(self._init_dir / (self.names[task] + ".pruned_init"), weights_only=False)
        return np.asarray(states, dtype=np.float64)


class EnvPool:
    """N simulator processes; commands go to all (or some) of them at once and the replies are gathered in order."""

    def __init__(self, n, python, libero_config, egl_device=0, server=None, log=None):
        server = server or str(pathlib.Path(__file__).with_name("libero_env_server.py"))
        env = dict(os.environ, LIBERO_CONFIG_PATH=str(libero_config), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                   MUJOCO_EGL_DEVICE_ID=str(egl_device), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES"):
            env.pop(k, None)
        self._log = open(log, "ab") if log else subprocess.DEVNULL  # the simulator's own output (it warns on every start)
        self.procs = [subprocess.Popen([python, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env)
                      for _ in range(n)]
        self.n = n

    def _call(self, ids, headers, arrays=None):
        for k, i in enumerate(ids):
            pipes.send(self.procs[i].stdin, headers[k], arrays[k] if arrays else None)
        return [pipes.recv(self.procs[i].stdout) for i in ids]

    def make(self, suite, task_name, seed=0, ids=None):
        ids = list(range(self.n)) if ids is None else ids
        replies = self._call(ids, [{"cmd": "make", "suite": suite, "task": task_name, "seed": seed + i} for i in ids])
        return replies[0][0]["language"]

    def reset(self, ids, init_states):
        return self._call(ids, [{"cmd": "reset"}] * len(ids), [{"init_state": s} for s in init_states])

    def step(self, ids, actions):
        return self._call(ids, [{"cmd": "step"}] * len(ids), [{"actions": np.asarray(a, dtype=np.float32)} for a in actions])

    def close(self):
        for p in self.procs:
            try:
                pipes.send(p.stdin, {"cmd": "close"})
                p.wait(timeout=20)
            except Exception:
                p.kill()


def flow_schedule(steps, noise_level=0.0):
    """Times and per-step coefficients of x' = a x + b v + s eps on `steps` uniform steps from t = 1 to 0.

    noise_level 0 is the Euler step (a = 1, b = -1/steps, s = 0). Otherwise the flow-SDE transition of RLinf's
    `sample_mean_var`: with x0 = x - v t and x1 = x + v (1 - t), the mean is x0 (1 - (t - d)) + x1 ((t - d) - sigma^2 d / (2 t))
    and the std sqrt(d) sigma, sigma = noise_level sqrt(t / (1 - t)) (the first step's denominator taken at the second time).
    """
    t = np.linspace(1.0, 1.0 / steps, steps, dtype=np.float32)
    t_next = np.concatenate([t[1:], np.zeros(1, dtype=np.float32)])
    d = (t - t_next).astype(np.float32)
    if noise_level == 0.0:
        return t, np.ones(steps, dtype=np.float32), (-d).astype(np.float32), None
    den = np.where(t == 1.0, t[1], t)
    sigma = (noise_level * np.sqrt(t / (1.0 - den))).astype(np.float32)
    w0 = 1.0 - (t - d)
    w1 = (t - d) - sigma * sigma * d / (2.0 * t)
    a = (w0 + w1).astype(np.float32)
    b = ((1.0 - t) * w1 - t * w0).astype(np.float32)
    return t, a, b, (np.sqrt(d) * sigma).astype(np.float32)


class Policy:
    """The checkpoint behind the trainer's policy schedule, with the LIBERO observation and action conventions."""

    def __init__(self, checkpoint_dir, *, tokenizer=None, text_tokens=64, horizon=10, trainable=False, arena_gib=24.0, device=0,
                 graph=False, trainer_kwargs=None):
        import sentencepiece
        from flashrt_train.native import Trainer

        checkpoint_dir = pathlib.Path(checkpoint_dir)
        stats = json.loads((checkpoint_dir / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").read_text())["norm_stats"]["actions"]
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.text_tokens, self.horizon = text_tokens, horizon
        self.device = torch.device("cuda", device)
        # PaliGemma's SentencePiece model (openpi caches it under ~/.cache/openpi/big_vision)
        tokenizer = tokenizer or os.path.expanduser("~/.cache/openpi/big_vision/paligemma_tokenizer.model")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self._tokens = {}
        kwargs = dict(objective="policy", gemm_algo="invariant", text_tokens=text_tokens, suffix_len=horizon, frozen=["paligemma."],
                      optimizer=trainable, max_grad_norm=1.0, device=device, arena_bytes=int(arena_gib * (1 << 30)))
        kwargs.update(trainer_kwargs or {})
        self.trainer = Trainer(str(checkpoint_dir / "model.safetensors"), **kwargs)
        if graph:
            self.trainer.set_policy_graph(True)

    def tokens(self, prompts):
        rows, masks = [], []
        for p in prompts:
            if p not in self._tokens:  # openpi's prompt without a state: bos, the cleaned text, a newline
                ids = self.tokenizer.encode(p.strip().replace("_", " ").replace("\n", " "), add_bos=True) + self.tokenizer.encode("\n")
                if len(ids) > self.text_tokens:
                    raise ValueError(f"prompt of {len(ids)} tokens does not fit {self.text_tokens} text columns")
                tok, mask = np.zeros(self.text_tokens, dtype=np.int64), np.zeros(self.text_tokens, dtype=np.uint8)
                tok[: len(ids)], mask[: len(ids)] = ids, 1
                self._tokens[p] = (tok, mask)
            rows.append(self._tokens[p][0])
            masks.append(self._tokens[p][1])
        return torch.from_numpy(np.stack(rows)).to(self.device), np.stack(masks)

    def images(self, observations):
        """Three bf16 [B, 3, 224, 224] in [-1, 1] (agent view, wrist view, a blank third) and the cameras' masks."""
        def cam(key):
            x = torch.from_numpy(np.stack([o[key] for o in observations])).to(self.device)
            return (x.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(torch.bfloat16).contiguous()

        base, wrist = cam("image"), cam("wrist_image")
        blank = torch.full_like(base, -1.0)
        return [base, wrist, blank], np.tile(np.asarray([[1, 1, 0]], dtype=np.uint8), (len(observations), 1))

    def prefix(self, observations, prompts):
        images, cameras = self.images(observations)
        tokens, masks = self.tokens(prompts)
        self.trainer.policy_prefix(images, tokens, masks, image_masks=cameras)
        return {"images": images, "tokens": tokens, "masks": masks, "cameras": cameras}

    def sample(self, batch, schedule, generator=None, trace=False):
        """A rollout against the kept prefix: (raw actions f32 [B, horizon, 32], trace or None)."""
        t, a, b, s = schedule
        steps = len(t)
        noise = torch.randn(batch, self.horizon, ACTION_DIM, device=self.device, generator=generator)
        eps = torch.randn(steps, batch, self.horizon, ACTION_DIM, device=self.device, generator=generator) if s is not None else None
        actions = torch.empty_like(noise)
        tx = torch.empty(steps, batch, self.horizon, ACTION_DIM, device=self.device) if trace else None
        tv = torch.empty_like(tx) if trace else None
        self.trainer.policy_sample_schedule(noise, actions, times=t, a=a, b=b, sigma=s, step_noise=eps, trace_x=tx, trace_v=tv)
        return actions, ({"x": tx, "v": tv, "noise": noise, "eps": eps} if trace else None)

    def env_actions(self, raw):
        """The simulator's actions [B, horizon, 7] from the model's normalized output (the checkpoint's quantile statistics)."""
        x = raw[..., :ENV_ACTION_DIM].float().cpu().numpy()
        return (x + 1.0) / 2.0 * (self.q99 - self.q01 + 1e-6) + self.q01
