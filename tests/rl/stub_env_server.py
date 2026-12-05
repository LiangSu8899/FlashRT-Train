"""A stand-in for envs/libero/server.py (no simulator): answers every command with the header it was sent, and keeps
a toy scene to answer with.

The toy scene has what a real one can have beside its state: something the rebuild places (by the scene seed, for a
task whose name starts with "seeded") and something an episode leaves behind until the next rebuild (a mark, for a
task whose name starts with "sticky"). A reset with `keep_scene` keeps both; any other reset rebuilds.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "flashrt_train" / "rl" / "envs" / "libero"))
import wire  # noqa: E402

out, inp = sys.stdout.buffer, sys.stdin.buffer
task, placed, mark, state = "", 0, 0, np.zeros(4)


def reply(head):
    seen = np.concatenate([state, [placed, mark]])
    arrays = {"image": np.frombuffer(seen.tobytes(), np.uint8).copy(), "wrist_image": np.frombuffer(seen[::-1].tobytes(), np.uint8).copy(),
              "state": seen.astype(np.float32)}
    told = {**head, "language": "stub"}
    if head.get("sim_state"):
        arrays["sim_state"], told["model"] = state.copy(), str(placed)
    return told, arrays


while True:
    head, arrays = wire.recv(inp)
    cmd = head["cmd"]
    if cmd == "close":
        wire.send(out, {"ok": True})
        break
    if cmd == "make":
        task = head.get("task", "")
        if task == "broken":  # a simulator that fails says why, then ends
            wire.send(out, {"error": "ValueError: no such task"})
            break
        if task == "gone":  # one that ends without a word
            break
    elif cmd == "reset":
        if not head.get("keep_scene"):
            placed, mark = (int(head.get("scene_seed", 0)) % 97 if task.startswith("seeded") else 0), 0
        state = np.asarray(arrays["init_state"], dtype=np.float64)[:4].copy()
    elif cmd == "step":
        actions = np.asarray(arrays["actions"], dtype=np.float64)
        state = state + actions[:, :4].sum(axis=0)
        if task.startswith("sticky") and (actions[:, 0] > 0.3).any():
            mark = 1
    told, sent = reply(head)
    wire.send(out, {**told, "arrays": sorted(arrays)}, sent)
