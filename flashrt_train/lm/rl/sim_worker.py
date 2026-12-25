"""One simulator process of the robot-use loop. Run by the SIMULATOR'S Python, as a script:

    <simulator python> sim_worker.py --env pear.envs.libero.env.LiberoEnv --fd N [-- context args]

with the environment family's package on PYTHONPATH. It answers the loop's requests on the pipe of fd N with the
family's env class, the way the family's own process entry does (pear.sim.process), and differs from it in what
crosses the pipe: builtin types only (a frame is its height, width and RGB bytes), so that the loop's Python needs
none of the simulator's packages to read a reply, and the family's facts (the action schema, the cameras, the
system prompt's template, the turn's reminder) once, as the first message.

A request is {"env_args", "history", "action"}: the env of ``env_args`` (built when its first request comes)
replays ``history`` and carries out ``action`` (None: the initial observation). A reply is the env's result, or
{"error": traceback}. {"tasks": [env_args, ...]} asks for the episodes' tasks by name (no env is built).
"""
import argparse
import ast
import json
import pkgutil
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path


def family_facts(env_class):
    """What the loop needs of the family before the first episode, from the family's own files."""
    envs_dir = Path(sys.modules[env_class.__module__].__file__).resolve().parents[1]
    reminder = None  # the sentence the family's tool repeats every turn: a class constant of a module this Python cannot import
    for node in ast.walk(ast.parse((envs_dir / "tool.py").read_text())):
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "REMINDER" for target in node.targets):
            reminder = ast.literal_eval(node.value)
    if reminder is None:
        raise RuntimeError("the family's tool names no REMINDER")
    return {
        "schema": {part: list(quantities) for part, quantities in env_class.SCHEMA.items()},
        "cameras": list(env_class.CAMERAS),
        "system_prompt": (envs_dir / "system_prompt.md").read_text(),
        "reminder": reminder,
        "timeout": float(env_class.ROLLOUT_TIMEOUT_S),
    }


def plain(result, env_class, env_args, first):
    """The env's result in builtin types; the first observation also carries the family's facts of the episode."""
    reply = {key: value for key, value in result.items() if key != "images"}
    if first:
        reply["environment"] = env_class.environment_prompt(result)
        reply["task"] = env_class.task_name(env_args)
    reply = json.loads(json.dumps(reply, default=float))  # numbers as the family's own json.dumps writes them
    frames = None
    if result.get("images") is not None:
        frames = []
        for image in result["images"]:
            rgb = image.convert("RGB")
            frames.append([rgb.height, rgb.width, rgb.tobytes()])
    reply["images"] = frames
    return reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("context_args", nargs="*")
    args = parser.parse_args()
    env_class = pkgutil.resolve_name(args.env)
    conn = Connection(args.fd)
    with env_class.process_context(args.context_args):
        envs = {}
        conn.send({"ready": family_facts(env_class)})
        while True:
            try:
                request = conn.recv()
            except EOFError:  # the loop closed the pipe
                break
            try:
                if "tasks" in request:
                    conn.send({"tasks": [env_class.task_name(env_args) for env_args in request["tasks"]]})
                    continue
                key = json.dumps(request["env_args"], sort_keys=True)
                if key not in envs:
                    envs[key] = env_class(**request["env_args"])
                result = envs[key].rollout(request["history"], request["action"])
                reply = plain(result, env_class, request["env_args"], request["action"] is None and not request["history"])
            except Exception:  # reported to the loop: the trajectory fails or starts over with it
                reply = {"error": traceback.format_exc()}
            conn.send(reply)


if __name__ == "__main__":
    main()
