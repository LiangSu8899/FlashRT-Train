"""The public LIBERO demonstrations of a suite's tasks as experience sets, one set per task.

Reads the LeRobot dataset `physical-intelligence/libero` from a local copy (meta/ and the episodes' parquet files),
matches its episodes to the suite's tasks by instruction, and writes `<out>/task<k>` in the layout of
`flashrt_train.rl.experience`: every frame's two views at the simulator server's size and the action taken at it.
Needs pyarrow and Pillow; put <out> on a local disk.

    PYTHONPATH=<FlashRT-Train> python tools/data/libero_demonstrations.py --dataset <dir> --libero <LIBERO> \
        --suite libero_10 --tasks 0,7 --out <dir>
"""

import argparse
import os
import time

from flashrt_train.rl.envs.libero import demos
from flashrt_train.rl.envs.libero.pool import Tasks
from flashrt_train.rl.experience import Writer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="local copy of physical-intelligence/libero")
    ap.add_argument("--libero", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default=None, help="comma-separated task indices (default: every task of the suite)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()
    tasks = Tasks(args.libero, args.suite)
    which = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(len(tasks.names)))
    episodes = demos.index(args.dataset)
    for task in which:
        text = tasks.language(task)
        mine = [e for e in episodes if e["task"] == text]
        if not mine:
            raise SystemExit(f"task {task} ({text!r}): no episode of the dataset has this instruction")
        directory = os.path.join(args.out, f"task{task}")
        if os.path.exists(os.path.join(directory, "episodes.json")):
            print(f"task {task}: {directory} is complete, left as it is", flush=True)
            continue
        t0, writer = time.time(), Writer(directory)
        for e in mine:
            frames, actions = demos.read_episode(demos.episode_path(args.dataset, e["episode"]), args.size)
            if len(actions) != e["length"]:
                raise SystemExit(f"episode {e['episode']}: {len(actions)} frames, the index says {e['length']}")
            writer.add(frames, actions, task=task, success=True, source="demonstration", dataset_episode=e["episode"])
        writer.close()
        print(f"task {task} ({text!r}): {len(mine)} episodes, {writer.frames} frames -> {directory}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
