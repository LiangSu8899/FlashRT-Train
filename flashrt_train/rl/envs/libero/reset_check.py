"""Is a reset that keeps the scene the reset that rebuilds it? Task by task, state for state.

`EnvPool(keep_scene=True)` rebuilds an environment's scene once and afterwards sets only its state (server.py). That is
the same episode only where the scene is nothing but its state: a task whose rebuild does not place the scene the same
way every time, or whose scene shows something that is neither its model nor its state, is another episode under it, with
no error to show for it. So the option is never taken on trust: `require` runs this check for the tasks in use and
refuses the ones that fail.

For every task one environment rebuilds and one keeps its scene. Both get the same initial states, scene seeds and
actions (seeded, random, held for a chunk of 10 steps, the gripper opening and closing); the scene-keeping one starts
each episode from wherever its last one left the scene. After every reset and every chunk three things are compared
byte for byte: what the policy sees (the two views and the 8-dim state), the simulator's whole state, and a digest of
the simulator's model. The actions are random: a scene that goes wrong only under moves they do not make is not seen
here (the simulator part of `examples/ppo_libero.py --batch-check` reads a round under the policy's own actions).
"""

from __future__ import annotations

import dataclasses
import statistics
import time

import numpy as np

from .pool import EnvPool

SEEN = ("image", "wrist_image", "state")


def scene_seed(seed: int, task: int, start: int) -> int:
    """The scene seed the examples send with a reset: the run's seed, the task, the initial state."""
    return (seed * 1_000_003 + task * 10_007 + start) % 2**32


@dataclasses.dataclass
class Kept:
    """One task's comparisons of the scene-keeping environment with the rebuilding one."""

    task: int
    name: str
    comparisons: int = 0
    seen: int = 0            # the views and the 8-dim state equal
    state: int = 0           # the simulator's whole state equal
    model: int = 0           # the simulator's model equal (counted as equal where the server gives no digest)
    first: str | None = None       # where the first difference shows, and in what
    other_seed: str | None = None  # where a rebuild under another scene seed first shows; "" for nowhere; None: not run

    @property
    def passed(self) -> bool:
        return self.comparisons > 0 and self.seen == self.state == self.model == self.comparisons

    def line(self) -> str:
        text = (f"task {self.task} ({self.name}): {self.comparisons} comparisons: views and state equal in {self.seen}, the simulator's "
                f"whole state in {self.state}, its model in {self.model}")
        return text + (f"; first difference at {self.first}" if self.first else "")


def _same(a, b):
    """(what the policy sees, the simulator's state, its model) equal, for two replies (header, arrays)."""
    (ha, xa), (hb, xb) = a, b
    seen = all(xa[k].shape == xb[k].shape and xa[k].tobytes() == xb[k].tobytes() for k in SEEN)
    state = xa["sim_state"].shape == xb["sim_state"].shape and xa["sim_state"].tobytes() == xb["sim_state"].tobytes()
    return seen, state, ha.get("model") == hb.get("model")


def keep_scene_check(suite, tasks: dict, python, libero_config, *, egl_device=0, seed=0, starts=2, chunks=48, other_seeds=False,
                     server=None, log=None):
    """`tasks`: task index -> (name, initial states). Returns (a `Kept` per task, whether another initial state is seen
    as different (the control: the comparison can fail), median seconds of a reset {"rebuilds", "keeps"}).
    With `other_seeds` a third environment a task rebuilds under other scene seeds, to say whether the scene depends
    on its seed (`Kept.other_seed`)."""
    which = sorted(tasks)
    n, ids = len(which), list(range(len(which)))
    names = ["rebuilds", "keeps"] + (["other seeds"] if other_seeds else [])
    pools = {name: EnvPool(n, python, libero_config, egl_device=egl_device, server=server, log=log, keep_scene=name == "keeps") for name in names}
    try:
        for pool in pools.values():
            for j, t in enumerate(which):
                pool.make(suite, tasks[t][0], seed=seed, ids=[j])

        def reset(name, k, shift=0):
            states = [tasks[t][1][k % len(tasks[t][1])] for t in which]
            seeds = [scene_seed(seed, t, k % len(tasks[t][1]) + shift) for t in which]
            t0 = time.perf_counter()
            replies = pools[name].reset(ids, states, seeds, sim_state=True)
            return time.perf_counter() - t0, replies

        for name in names:  # an environment's first reset builds its scene
            reset(name, 0)
        kept = {t: Kept(t, tasks[t][0], other_seed="" if other_seeds else None) for t in which}
        seconds = {"rebuilds": [], "keeps": []}
        for k in range(1, 1 + starts):
            got = {}
            for name in names:
                took, got[name] = reset(name, k, shift=7919 if name == "other seeds" else 0)
                if name in seconds:
                    seconds[name].append(took)
            rng = np.random.default_rng([seed, k])
            for c in range(1 + chunks):
                if c:
                    a = rng.uniform(-0.6, 0.6, (n, 7)).astype(np.float32)
                    a[:, 6] = np.where(rng.random(n) < 0.5, -1.0, 1.0)
                    actions = [np.repeat(a[j][None], 10, axis=0) for j in range(n)]
                    got = {name: pool.step(ids, actions, sim_state=True) for name, pool in pools.items()}
                where = f"start {k}, " + ("the reset" if c == 0 else f"chunk {c}")
                for j, t in enumerate(which):
                    seen, state, model = _same(got["rebuilds"][j], got["keeps"][j])
                    r = kept[t]
                    r.comparisons, r.seen, r.state, r.model = r.comparisons + 1, r.seen + seen, r.state + state, r.model + model
                    if r.first is None and not (seen and state and model):
                        differ = [what for what, ok in (("the views", seen), ("the simulator's state", state), ("its model", model)) if not ok]
                        r.first = f"{where}: {', '.join(differ)}"
                    if other_seeds and r.other_seed == "" and not all(_same(got["rebuilds"][j], got["other seeds"][j])):
                        r.other_seed = where
        # the control: another initial state must be seen as different, for every task
        a, b = reset("rebuilds", 1)[1], reset("keeps", 2)[1]
        control = all(not all(_same(a[j], b[j])) for j in ids)
    finally:
        for pool in pools.values():
            pool.close()
    return [kept[t] for t in which], control, {name: statistics.median(v) for name, v in seconds.items() if v}


def require(suite, tasks: dict, python, libero_config, *, egl_device=0, seed=0, starts=2, chunks=48, log=None, say=print) -> None:
    """What a caller of `EnvPool(keep_scene=True)` runs first: the check for its tasks, and no run where a task fails."""
    t0 = time.time()
    kept, control, seconds = keep_scene_check(suite, tasks, python, libero_config, egl_device=egl_device, seed=seed, starts=starts, chunks=chunks,
                                              log=log)
    failed = [r for r in kept if not r.passed]
    if failed or not control:
        for r in failed:
            say(f"keep-scene check: {r.line()}", flush=True)
        raise SystemExit("--keep-scene: " + ("the check's control did not differ" if not failed else
                                             f"task{'s' if len(failed) > 1 else ''} {', '.join(str(r.task) for r in failed)} of {suite} "
                                             f"{'are' if len(failed) > 1 else 'is'} not the same episode when the scene is kept")
                         + " (tools/pi05/libero_reset_check.py); run without it")
    say(f"keep-scene check: tasks {[r.task for r in kept]} of {suite}, {kept[0].comparisons} comparisons each over {starts} episodes of random "
        f"actions: the same episodes; a reset {seconds['rebuilds']:.1f} s rebuilding, {seconds['keeps']:.1f} s keeping the scene "
        f"({time.time() - t0:.0f} s for the check)", flush=True)
