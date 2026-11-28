"""The framework-free training entry against the Python binding: the same batches, the same steps, bit for bit.

`apps/train_pi05` (built as `train_pi05` beside the library) trains from a set of pre-processed batches with nothing
but the C ABI under it. This tool writes a small synthetic set, runs the executable, and holds it to the binding:

  * the same batches through `flashrt_train.native.Trainer.step` at the same learning rates: every step's loss and
    gradient norm, and the trained parameters after the last step, are the executable's (the CRC of their bytes);
  * the weights file the executable wrote holds those parameters;
  * a run stopped part way (its state saved by the executable) and resumed by it ends on the same parameters;
  * the state the executable saved, restored into the binding's trainer with `flashrt_train.train_state`, is the
    binding's own state after the same steps (parameters and optimizer states, byte for byte): the two write one
    layout;
  * the control: one more step moves the parameters.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/train_app_check.py --checkpoint model.safetensors \
        [--app build/train_pi05] [--images bf16] [--adamw fused_fp32_master]
"""

import argparse
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flashrt_train import batches, device, native, train_state  # noqa: E402


def parameters_crc(trainer) -> int:
    crc = 0
    for p in train_state.trained(trainer):
        a = np.empty(p.nbytes, dtype=np.uint8)
        trainer.read_param_bytes(p.index, a)
        crc = zlib.crc32(a, crc)
    return crc


def state_crc(trainer) -> int:
    crc = parameters_crc(trainer)
    for p in train_state.trained(trainer):
        for which in range(3):
            n = trainer.state_bytes(p.index, which)
            if n:
                a = np.empty(n, dtype=np.uint8)
                trainer.read_state(p.index, which, a)
                crc = zlib.crc32(a, crc)
    return crc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--app", default=None, help="the executable (default: train_pi05 beside the library)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--images", default="u8", choices=("u8", "bf16"))
    ap.add_argument("--profile", default="openpi_bf16")
    ap.add_argument("--adamw", default="foreach")
    ap.add_argument("--schedule", default="factor", choices=("factor", "openpi"), help="the learning-rate schedule's form")
    ap.add_argument("--text-tokens", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=0.0)
    ap.add_argument("--keep", default=None, help="a directory to work in and leave (default: a temporary one, removed at the end: a run "
                    "writes the model's weights and its optimizer state several times over, tens of gigabytes)")
    args = ap.parse_args()
    app = args.app or str(pathlib.Path(native._find_library()).resolve().parent / "train_pi05")
    work = args.keep or tempfile.mkdtemp(prefix="frt_train_app_")
    os.makedirs(work, exist_ok=True)
    try:
        return check(args, app, work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


def check(args, app, work):
    data, steps, half = os.path.join(work, "batches"), args.steps, args.steps // 2
    batches.write_synthetic(data, batches=steps + 1, batch=args.batch, cameras=args.cameras, text_tokens=args.text_tokens, horizon=args.horizon,
                            images=args.images, seed=7)
    schedule = {"lr": 2.5e-5, "warmup_steps": 3, "decay_steps": 30, "decay_lr": 2.5e-6}  # a short one: every branch within the run
    failures = []

    def report(name, ok, detail=""):
        if not ok:
            failures.append(name)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)

    def run(steps_, *extra):
        cmd = [app, "--checkpoint", args.checkpoint, "--batches", data, "--steps", str(steps_), "--profile", args.profile, "--adamw", args.adamw,
               "--lr", repr(schedule["lr"]), "--warmup-steps", str(schedule["warmup_steps"]), "--decay-steps", str(schedule["decay_steps"]),
               "--decay-lr", repr(schedule["decay_lr"]), "--schedule", args.schedule, "--device", str(args.device), "--arena-gib", str(args.arena_gib),
               *extra]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)}\nexited {done.returncode}:\n{done.stdout}\n{done.stderr}")
        last = done.stdout.strip().splitlines()[-1]
        return int(last.rsplit("crc32 ", 1)[1], 16), done.stdout

    # ---- the executable: the whole run, with its log, its state at the end and its weights ----
    log, state, weights = os.path.join(work, "log.jsonl"), os.path.join(work, "state"), os.path.join(work, "weights.safetensors")
    app_crc, _ = run(steps, "--log", log, "--state", state, "--weights-out", weights)
    with open(log) as f:
        rows = [json.loads(line) for line in f]

    # ---- the binding: the same batches at the same learning rates ----
    trainer = native.Trainer(args.checkpoint, profile=args.profile, adamw=args.adamw, text_tokens=args.text_tokens, suffix_len=args.horizon,
                             cameras=args.cameras, device=args.device, arena_bytes=int(args.arena_gib * (1 << 30)))
    reader = batches.BatchSet(data)
    B, C, H, W = reader.batch, reader.cameras, reader.height, reader.width
    pixels = device.Array(trainer, (B, H, W, 3), np.uint8)
    images = [device.Array(trainer, (B, 3, H, W), device.BF16) for _ in range(C)]
    tokens, actions, noise = device.Array(trainer, (B, args.text_tokens), np.int64), device.Array(trainer, (B, args.horizon, reader.action_dim)), \
        device.Array(trainer, (B, args.horizon, reader.action_dim))

    def step(i):
        b = reader.read(i)
        for c in range(C):
            if reader.images == "u8":
                trainer.images_to_model(pixels.set(b["images"][c]), images[c], B, H, W)
            else:
                images[c].set(b["images"][c])
        return trainer.step(images, tokens.set(b["tokens"]), b["masks"], actions.set(b["actions"]), noise.set(b["noise"]),
                            lr=batches.lr_at(i, form=args.schedule, **schedule), actions_dtype="f32", time=b["time"])

    same_loss = same_norm = same_lr = True
    for i in range(steps):
        r = step(i)
        same_loss &= r.loss_mean == rows[i]["loss"]
        same_norm &= np.float32(r.grad_total_norm) == np.float32(rows[i]["grad_norm"])
        same_lr &= batches.lr_at(i, form=args.schedule, **schedule) == rows[i]["lr"]
        if i + 1 == half:
            half_crc = parameters_crc(trainer)
    binding_crc, binding_state = parameters_crc(trainer), state_crc(trainer)
    trained_names, parameter_count = [p.name for p in train_state.trained(trainer)], len(trainer.params())
    step(steps)  # the control's step, taken now: the trainer then leaves the device to the executable's next runs
    control_crc = parameters_crc(trainer)
    for a in (pixels, tokens, actions, noise, *images):
        a.free()
    trainer.close()
    report(f"{steps} steps: every loss is the binding's", same_loss, f"last {rows[-1]['loss']!r}")
    report("every gradient norm and every learning rate", same_norm and same_lr)
    report("the trained parameters after the last step", app_crc == binding_crc, f"crc32 {app_crc:08x}")

    # ---- the weights file ----
    with open(weights, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        start, crc = 8 + length, 0
        for name in trained_names:
            lo, hi = header[name]["data_offsets"]
            f.seek(start + lo)
            crc = zlib.crc32(f.read(hi - lo), crc)
    report("the weights file holds them", crc == binding_crc and len(header) == parameter_count, f"{len(header)} tensors")
    os.remove(weights)

    # ---- stopped part way and resumed by the executable ----
    part = os.path.join(work, "state_part")
    part_crc, _ = run(half, "--state", part)
    resumed_crc, out = run(steps, "--state", part, "--resume")
    shutil.rmtree(part, ignore_errors=True)  # the states are the size of the model several times over: gone as soon as read
    report(f"stopped after {half} steps: the binding's parameters there", part_crc == half_crc)
    report("resumed by the executable: the same parameters at the end", resumed_crc == app_crc, out.strip().splitlines()[0])

    # ---- the executable's state in the binding's trainer ----
    other = native.Trainer(args.checkpoint, profile=args.profile, adamw=args.adamw, text_tokens=args.text_tokens, suffix_len=args.horizon,
                           cameras=args.cameras, device=args.device, arena_bytes=int(args.arena_gib * (1 << 30)))
    info = train_state.load_training_state(other, state)
    report("the executable's state restored by flashrt_train.train_state is the binding's own state",
           state_crc(other) == binding_state and info["optimizer_steps"] == steps and info["extra"]["step"] == steps,
           f"{info['optimizer_steps']} optimizer steps")
    other.close()
    shutil.rmtree(state, ignore_errors=True)

    # ---- the control ----
    report("control: one more step moves the parameters", control_crc != app_crc)
    print("TRAIN_APP " + ("PASS" if not failures else "FAIL: " + "; ".join(failures)), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
