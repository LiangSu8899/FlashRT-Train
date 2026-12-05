"""One LIBERO environment behind a pipe (run with the simulator's Python).

Commands on stdin, replies on stdout (wire.py). The observation is what the openpi LIBERO policies are trained on: the
agent view and the wrist view rotated by 180 degrees and resized to 224 x 224, and the 8-dim state (end-effector
position, axis-angle orientation, gripper joints).

    make   {suite, task, resolution, seed}            -> {language}
    reset  {scene_seed?, keep_scene?} + init_state f64 [n] -> observation       (the scene set to an initial state, then
                                                                                 `settle` steps of a no-op with the gripper open;
                                                                                 with `scene_seed` the scene's own draws are
                                                                                 that seed's: the same reset, the same scene)
    step   {record?} + actions f32 [k, 7]             -> observation, {steps, success}   (stops at success; with `record`
                                                                                 also the two views after every step,
                                                                                 `steps.image` and `steps.wrist_image`)
    close

A command that fails is answered with {error} and the process ends: the pool raises the reason.

A reset rebuilds the scene (the simulator's default: its model, its simulation and its renderer are made again), which
is most of what a reset costs. With `keep_scene` the scene of the last reset stays and only its state is set: the same
episode where the scene is nothing but its state, and another one, without an error, where the rebuild does not place
things the same way every time or the scene shows something that is neither its model nor its state. reset_check.py tells the tasks
apart and is run before the option is used. The first reset after a `make` is a rebuilding one (pool.py sees to it).

With `sim_state` in a reset's or a step's header the reply also carries the simulator's whole state (`sim_state`, f64)
and a digest of its model (`model`: where bodies, geometry, sites, cameras and lights are and what they look like).
"""

import hashlib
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


MODEL = ("body_pos", "body_quat", "body_mass", "geom_pos", "geom_quat", "geom_size", "geom_rgba", "geom_friction", "site_pos", "site_quat",
         "site_size", "site_rgba", "cam_pos", "cam_quat", "light_pos", "light_dir", "jnt_pos", "jnt_axis", "jnt_range", "mat_rgba", "qpos0")


def model_digest(env):
    """A digest of the simulator's model under LIBERO's wrapper (None where it has none to read)."""
    model = getattr(getattr(getattr(env, "env", None), "sim", None), "model", None)
    if model is None:
        return None
    digest = hashlib.md5()
    for name in MODEL:
        field = getattr(model, name, None)
        if field is not None:
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(field).tobytes())
    return digest.hexdigest()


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
            if head.get("keep_scene"):
                inner = getattr(env, "env", None)  # the simulator's environment under LIBERO's wrapper
                if not hasattr(inner, "hard_reset"):
                    raise ValueError("keep_scene: this simulator's environment has no hard_reset to turn off")
                rebuilds, inner.hard_reset = inner.hard_reset, False
                try:
                    env.reset()
                finally:
                    inner.hard_reset = rebuilds
            else:
                env.reset()
            obs = env.set_init_state(arrays["init_state"])
            for _ in range(int(head.get("settle", 15))):
                obs, _, _, _ = env.step(NOOP)
            reply, told = observe(obs), {"success": bool(env.check_success())}
            if head.get("sim_state"):
                reply["sim_state"], told["model"] = np.asarray(env.get_sim_state(), dtype=np.float64), model_digest(env)
            wire.send(out, told, reply)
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
            told = {"steps": steps, "success": success}
            if head.get("sim_state"):
                reply = dict(reply, sim_state=np.asarray(env.get_sim_state(), dtype=np.float64))
                told["model"] = model_digest(env)
            wire.send(out, told, reply)
        else:
            raise ValueError(f"unknown command {cmd!r}")


if __name__ == "__main__":
    pipe = sys.stdout.buffer  # before main() hands stdout to the simulator's prints
    try:
        main()
    except Exception as error:  # the trainer's process reads the reason instead of a closed pipe
        wire.send(pipe, {"error": f"{type(error).__name__}: {error}"})
        raise
