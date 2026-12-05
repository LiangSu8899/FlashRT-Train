"""One LIBERO environment behind a pipe (run with the simulator's Python).

Commands on stdin, replies on stdout (wire.py). The observation is what the openpi LIBERO policies are trained on: the
agent view and the wrist view rotated by 180 degrees and resized to 224 x 224, and the 8-dim state (end-effector
position, axis-angle orientation, gripper joints).

    make   {suite, task, resolution, seed}            -> {language}
    reset  {scene_seed?} + init_state f64 [n]         -> observation            (the scene set to an initial state, then
                                                                                 `settle` steps of a no-op with the gripper open;
                                                                                 with `scene_seed` the scene's own draws are
                                                                                 that seed's: the same reset, the same scene)
    step   {record?} + actions f32 [k, 7]             -> observation, {steps, success}   (stops at success; with `record`
                                                                                 also the two views after every step,
                                                                                 `steps.image` and `steps.wrist_image`)
    close

A command that fails is answered with {error} and the process ends: the pool raises the reason.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wire  # noqa: E402  (a sibling file: this process is not the trainer's environment)

NOOP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / den


def language_of(bddl_path):
    with open(bddl_path) as f:
        text = f.read()
    start = text.index("(:language") + len("(:language")
    return " ".join(text[start:text.index(")", start)].split())


def main():
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr  # the simulator prints; the pipe carries messages only
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image

    env, size = None, 224

    def observe(obs):
        def view(key):
            img = np.ascontiguousarray(obs[key][::-1, ::-1])  # the 180 degree rotation of the training data
            if img.shape[0] != size:
                img = np.asarray(Image.fromarray(img).resize((size, size), resample=Image.BILINEAR))
            return img

        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
        return {"image": view("agentview_image"), "wrist_image": view("robot0_eye_in_hand_image"), "state": state}

    while True:
        head, arrays = wire.recv(inp)
        cmd = head["cmd"]
        if cmd == "close":
            if env is not None:
                env.close()
            wire.send(out, {"ok": True})
            return
        if cmd == "make":
            if env is not None:
                env.close()
            bddl = os.path.join(get_libero_path("bddl_files"), head["suite"], head["task"] + ".bddl")
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=head.get("resolution", 256), camera_widths=head.get("resolution", 256))
            env.seed(int(head.get("seed", 0)))
            size = int(head.get("size", 224))
            wire.send(out, {"language": language_of(bddl)})
        elif cmd == "reset":
            if "scene_seed" in head:  # the reset rebuilds the scene and draws from the global generator while it does
                np.random.seed(int(head["scene_seed"]) % 2**32)
            env.reset()
            obs = env.set_init_state(arrays["init_state"])
            for _ in range(int(head.get("settle", 15))):
                obs, _, _, _ = env.step(NOOP)
            wire.send(out, {"success": bool(env.check_success())}, observe(obs))
        elif cmd == "step":
            steps, success, obs, each = 0, False, None, []
            record = bool(head.get("record"))
            for action in arrays["actions"]:
                obs, _, done, _ = env.step(action.tolist())
                steps += 1
                if record:
                    each.append(observe(obs))
                if done:
                    success = True
                    break
            reply = dict(each[-1]) if record else observe(obs)
            if record:  # the views after every step of the chunk, the last of them the observation itself
                reply.update({"steps." + key: np.stack([o[key] for o in each]) for key in ("image", "wrist_image")})
            wire.send(out, {"steps": steps, "success": success}, reply)
        else:
            raise ValueError(f"unknown command {cmd!r}")


if __name__ == "__main__":
    pipe = sys.stdout.buffer  # before main() hands stdout to the simulator's prints
    try:
        main()
    except Exception as error:  # the trainer's process reads the reason instead of a closed pipe
        wire.send(pipe, {"error": f"{type(error).__name__}: {error}"})
        raise
