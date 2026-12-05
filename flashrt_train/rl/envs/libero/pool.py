"""LIBERO environments as processes of the simulator's own Python, and a suite's files.

The trainer's process holds the policy; every environment is a process of the simulator's Python (server.py), since
the simulator pins a numerical stack the trainer does not share. Commands go to some or all of them at once and the
replies are gathered in order.
"""

import os
import pathlib
import pickle
import runpy
import subprocess
import zipfile

import numpy as np

from . import wire

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


class _ArrayUnpickler(pickle.Unpickler):
    """Unpickles a numpy array and nothing else."""

    _ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
                ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"an initial-state file holds an array, not {module}.{name}")
        return super().find_class(module, name)


def read_init_states(path) -> np.ndarray:
    """A suite's initial states of one task: the simulator's package saves them as a pickled numpy array inside the
    archive its tensor framework writes; the array is read from the archive directly."""
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        with archive.open(name) as f:
            states = _ArrayUnpickler(f).load()
    if not isinstance(states, np.ndarray):
        raise ValueError(f"{path}: not an array of initial states")
    return np.asarray(states, dtype=np.float64)


class Tasks:
    """A LIBERO suite's task names and initial states, read from its files (the simulator package is not imported here)."""

    def __init__(self, libero_root, suite):
        root = pathlib.Path(libero_root) / "libero" / "libero"
        self.suite = suite
        self.names = runpy.run_path(str(root / "benchmark" / "libero_suite_task_map.py"))["libero_task_map"][suite]
        self._init_dir = root / "init_files" / suite
        self._bddl_dir = root / "bddl_files" / suite

    def language(self, task):
        """The task's instruction, as its problem file states it (what a made environment returns as `language`)."""
        text = (self._bddl_dir / (self.names[task] + ".bddl")).read_text()
        start = text.index("(:language") + len("(:language")
        return " ".join(text[start:text.index(")", start)].split())

    def init_states(self, task):
        return read_init_states(self._init_dir / (self.names[task] + ".pruned_init"))


class EnvPool:
    """N simulator processes; commands go to all (or some) of them at once and the replies are gathered in order."""

    def __init__(self, n, python, libero_config, egl_device=0, server=None, log=None, first=0):
        server = server or str(pathlib.Path(__file__).with_name("server.py"))
        env = dict(os.environ, LIBERO_CONFIG_PATH=str(libero_config), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                   MUJOCO_EGL_DEVICE_ID=str(egl_device), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES"):
            env.pop(k, None)
        self._log = open(log, "ab") if log else subprocess.DEVNULL  # the simulator's own output (it warns on every start)
        self.procs = [subprocess.Popen([python, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env)
                      for _ in range(n)]
        self.n = n
        self.first = first  # where this pool's environments start among a group's: an environment's seed goes with its name there

    def _reply(self, i):
        """An environment's reply. A simulator that failed says why before it ends (server.py); the reason is raised
        here, with the environment's name among the group's."""
        try:
            head, arrays = wire.recv(self.procs[i].stdout)
        except EOFError:
            raise RuntimeError(f"environment {self.first + i}: its simulator ended without a reply") from None
        if "error" in head:
            raise RuntimeError(f"environment {self.first + i}: {head['error']}")
        return head, arrays

    def _call(self, ids, headers, arrays=None):
        for k, i in enumerate(ids):
            wire.send(self.procs[i].stdin, headers[k], arrays[k] if arrays else None)
        return [self._reply(i) for i in ids]

    def make(self, suite, task_name, seed=0, ids=None):
        ids = list(range(self.n)) if ids is None else ids
        replies = self._call(ids, [{"cmd": "make", "suite": suite, "task": task_name, "seed": seed + self.first + i} for i in ids])
        return replies[0][0]["language"]

    def reset(self, ids, init_states, scene_seeds=None):
        """Each environment to its initial state. With `scene_seeds`, the simulator's own draws while it rebuilds the
        scene are those seeds', so an initial state reset twice is the same scene twice; without, they follow the
        simulator's generator from wherever earlier resets left it."""
        heads = [{"cmd": "reset"} if scene_seeds is None else {"cmd": "reset", "scene_seed": int(seed)} for seed in (scene_seeds or ids)]
        return self._call(ids, heads, [{"init_state": s} for s in init_states])

    def step(self, ids, actions, record=False):
        """Each environment runs its chunk. With `record` a reply also carries the views after every step of the chunk
        (`steps.image`, `steps.wrist_image`: uint8 [steps, H, W, 3]), for experience that keeps every frame."""
        return self._call(ids, [{"cmd": "step", "record": bool(record)}] * len(ids), [{"actions": np.asarray(a, dtype=np.float32)} for a in actions])

    def send_step(self, ids, actions, record=False) -> None:
        """The first half of `step`: the environments start on their chunks and the call returns."""
        for i, a in zip(ids, actions):
            wire.send(self.procs[i].stdin, {"cmd": "step", "record": bool(record)}, {"actions": np.asarray(a, dtype=np.float32)})

    def receive(self, ids):
        """The second half: the replies of environments a `send_step` went to, in the order asked (blocks until each is in)."""
        return [self._reply(i) for i in ids]

    def close(self):
        for p in self.procs:
            try:
                wire.send(p.stdin, {"cmd": "close"})
                p.wait(timeout=20)
            except Exception:  # one that already ended, or does not answer
                p.kill()
                p.wait()
            for stream in (p.stdin, p.stdout):
                try:
                    stream.close()
                except OSError:  # what a pipe to an ended process still held
                    pass
        if self._log is not subprocess.DEVNULL:
            self._log.close()
