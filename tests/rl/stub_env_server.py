"""A stand-in for envs/libero/server.py (no simulator): answers every command with the header it was sent."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "flashrt_train" / "rl" / "envs" / "libero"))
import wire  # noqa: E402

out, inp = sys.stdout.buffer, sys.stdin.buffer
while True:
    head, arrays = wire.recv(inp)
    if head["cmd"] == "close":
        wire.send(out, {"ok": True})
        break
    if head.get("task") == "broken":  # a simulator that fails says why, then ends
        wire.send(out, {"error": "ValueError: no such task"})
        break
    if head.get("task") == "gone":  # one that ends without a word
        break
    wire.send(out, {**head, "language": "stub", "arrays": sorted(arrays)})
