"""The simulator processes of the loop: each is the simulator's own Python running sim_worker.py on the other side of
a pipe, started again when it ends or hangs. A call takes a free process, has it replay the episode's native actions
and carry out one action, and gives the process back; no process keeps anything of an episode.
"""
from __future__ import annotations

import concurrent.futures
import os
import queue
import signal
import subprocess
import threading
from multiprocessing import Pipe
from pathlib import Path
from typing import Any, Optional


class EpisodeLost(RuntimeError):
    """A call that got no result (its process ended, hung, or the env raised): the trajectory starts over."""


def libero_variables(mesa_dir: str, config_path: str, base: Optional[dict[str, str]] = None, render_threads: int = 4) -> dict[str, str]:
    """The variables of a LIBERO simulator process: one BLAS thread, Mesa's software rendering through EGL, no GPU
    (the family's own set-up, pear.envs.libero.env.LiberoEnv.setup_env)."""
    env = dict(os.environ if base is None else base)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["LD_LIBRARY_PATH"] = f"{mesa_dir}/lib" + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = f"{mesa_dir}/share/glvnd/egl_vendor.d/50_mesa.json"
    env["LIBGL_DRIVERS_PATH"] = f"{mesa_dir}/lib/dri"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["LP_NUM_THREADS"] = str(render_threads)
    env["XDG_RUNTIME_DIR"] = os.path.join(env.get("TMPDIR", "/tmp"), f"xdg_{env.get('USER', os.getuid())}")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LIBERO_CONFIG_PATH"] = config_path
    env["LIBERO_MESA_DIR"] = mesa_dir
    return env


class Simulator:
    """One simulator process and the pipe to it."""

    START_TIMEOUT_S = 600.0  # importing the simulator's packages from a cold file cache

    def __init__(self, name: str, python: str, env_class: str, family_root: str, variables: dict[str, str], log_dir: Path) -> None:
        self.name, self.python, self.env_class, self.family_root = name, python, env_class, family_root
        self.variables = {**variables, "PYTHONPATH": os.pathsep.join(filter(None, [family_root, variables.get("PYTHONPATH")]))}
        self.log_dir = log_dir
        self.popen: Optional[subprocess.Popen] = None
        self.conn = None
        self.starts = 0
        self.facts: Optional[dict[str, Any]] = None

    def start(self) -> None:
        conn, child = Pipe()
        self.starts += 1
        worker = str(Path(__file__).with_name("sim_worker.py"))
        with (self.log_dir / f"{self.name}-{self.starts}.log").open("ab") as log:
            self.popen = subprocess.Popen(
                [self.python, "-u", worker, "--env", self.env_class, "--fd", str(child.fileno())],
                cwd=self.family_root, env=self.variables, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(child.fileno(),), start_new_session=True,
            )
        child.close()  # only the process's copy stays open: its exit closes the pipe
        self.conn = conn
        if not conn.poll(self.START_TIMEOUT_S):
            self.stop()
            raise EpisodeLost(f"{self.name}: not past its start within {self.START_TIMEOUT_S:.0f}s")
        try:
            self.facts = conn.recv()["ready"]
        except EOFError:
            raise EpisodeLost(f"{self.name}: ended in its start (see {self.log_dir}/{self.name}-{self.starts}.log)") from None

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.popen is None or self.popen.poll() is not None:
            self.start()
        try:
            self.conn.send(request)
            if not self.conn.poll(self.facts["timeout"]):
                raise TimeoutError(f"no reply within {self.facts['timeout']:.0f}s")
            reply = self.conn.recv()
        except (EOFError, OSError, TimeoutError) as exc:
            self.stop()
            raise EpisodeLost(f"{self.name}: {exc!r}") from None
        if "error" in reply:
            raise EpisodeLost(f"{self.name}: the env raised\n{reply['error']}")
        return reply

    def stop(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.popen is not None and self.popen.poll() is None:
            try:
                os.killpg(self.popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                self.popen.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
        self.popen = None


class Sims:
    """``count`` simulator processes; ``submit`` returns a future of one call's reply."""

    def __init__(self, count: int, python: str, env_class: str, family_root: str, variables: dict[str, str], log_dir: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sims = [Simulator(f"sim{i}", python, env_class, family_root, variables, self.log_dir) for i in range(count)]
        self.free: "queue.Queue[Simulator]" = queue.Queue()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=count, thread_name_prefix="sim")
        starts = [self.pool.submit(sim.start) for sim in self.sims]
        for sim, start in zip(self.sims, starts):
            start.result()
            self.free.put(sim)
        self.facts = self.sims[0].facts
        self.lock = threading.Lock()
        self.calls, self.seconds = 0, 0.0

    def submit(self, env_args: dict[str, Any], history: list[Any], action: Any) -> "concurrent.futures.Future[dict[str, Any]]":
        return self.pool.submit(self._call, {"env_args": env_args, "history": history, "action": action})

    def tasks(self, episodes: list[dict[str, Any]]) -> list[str]:
        """The episodes' tasks, by the names the first observations carry."""
        sim = self.free.get()
        try:
            return sim.call({"tasks": episodes})["tasks"]
        finally:
            self.free.put(sim)

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        import time

        sim = self.free.get()
        start = time.monotonic()
        try:
            return sim.call(request)
        finally:
            with self.lock:
                self.calls += 1
                self.seconds += time.monotonic() - start
            self.free.put(sim)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        for sim in self.sims:
            sim.stop()
