"""Two questions about a LIBERO task's resets, answered state for state: is a rebuilding reset a function of what it
is given, and is a reset that keeps the scene the reset that rebuilds it?

The simulator rebuilds its scene at every reset (model, simulation, renderer), which is most of a reset's time.
`EnvPool(keep_scene=True)` rebuilds an environment's scene once and afterwards sets only its state. Whether the
episodes are then the same ones depends on the task (flashrt_train/rl/envs/libero/reset_check.py says what is compared
and what is not seen); this prints the answer for the tasks given, with no policy and no device but the one the
simulators render on. The examples run the same check before they use the option and refuse the tasks that fail.

    python tools/pi05/libero_reset_check.py --libero <LIBERO checkout> --sim-python <the simulator's python> \\
        --libero-config <its config directory> [--suite libero_10] [--tasks 0,7] [--starts 4] [--chunks 48]

Checks (each prints PASS or FAIL; the last line is LIBERO_RESET PASS / FAIL), on what the policy sees, the simulator's
whole state and its model after every reset and chunk:
  * every task, a rebuilding reset is a function of what it is given: the same episode from an environment that ran
    another episode first, and from one made with another environment seed. Where this fails an episode of the task
    is not the same episode twice, with or without the option;
  * every task, the scene kept: the same episode as with the rebuild;
  * a control: another initial state is seen as different (the comparison can fail).
Read, not judged: whether a rebuilt scene depends on its scene seed (one more environment rebuilds under other seeds).
"""

import argparse
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--libero", required=True)
ap.add_argument("--sim-python", required=True)
ap.add_argument("--libero-config", required=True)
ap.add_argument("--suite", default="libero_10")
ap.add_argument("--tasks", default="", help="comma-separated task indices (default: the suite's)")
ap.add_argument("--starts", type=int, default=4, help="episodes a task, each from its own initial state")
ap.add_argument("--chunks", type=int, default=48, help="chunks of 10 steps an episode")
ap.add_argument("--egl-device", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sim-log", default=None, help="file for the simulator processes' own output (default: dropped)")
args = ap.parse_args()

from flashrt_train.rl.envs.libero import Tasks  # noqa: E402
from flashrt_train.rl.envs.libero.reset_check import keep_scene_check  # noqa: E402

suite = Tasks(args.libero, args.suite)
which = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(len(suite.names)))
kept, control, seconds = keep_scene_check(args.suite, {t: (suite.names[t], suite.init_states(t)) for t in which}, args.sim_python,
                                          args.libero_config, egl_device=args.egl_device, seed=args.seed, starts=args.starts, chunks=args.chunks,
                                          other_seeds=True, repeat=True, log=args.sim_log)
failures = 0


def expect(ok, what):
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


print(f"{args.starts} episodes of {args.chunks} chunks a task", flush=True)
for r in kept:
    expect(r.repeats, f"task {r.task} ({r.name}), a rebuild is a function of its reset: after another history, {r.history.counts()}; "
                      f"in another environment, {r.environment.counts()}")
    expect(r.passed, f"task {r.task}, the scene kept: {r.counts()}")
    print(f"       a rebuilt scene under another scene seed: {'differs from ' + r.other_seed if r.other_seed else 'the same episodes'}", flush=True)
expect(control, "control: another initial state differs for every task")
print(f"a reset of {len(kept)} environment{'s' if len(kept) > 1 else ''} (settling steps included), median: rebuilding {seconds['rebuilds']:.2f} s, "
      f"keeping the scene {seconds['keeps']:.2f} s", flush=True)
for what, tasks in (("whose rebuild is a function of its reset", [r.task for r in kept if r.repeats]),
                    ("that keep their scene", [r.task for r in kept if r.passed])):
    print(f"tasks {what}: {tasks if tasks else 'none'}", flush=True)
print(f"LIBERO_RESET {'PASS' if failures == 0 else 'FAIL'}", flush=True)
sys.exit(1 if failures else 0)
