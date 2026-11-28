"""openpi's PyTorch step through the adapter against the host's own: the form, the inputs, the weights' round trip.

An adapter's own check is bitwise (docs/HOSTS.md): what it hands the engine is what the host hands its own model. With
openpi installed and the public pi0.5 base checkpoint converted to safetensors, this tool

  * reads the launcher's form from a `TrainConfig` of openpi's own (`--config`) and prints it, and checks the
    fingerprints of the host functions the adapter mirrors against the installed source (launcher and model);
  * runs the host's training forward on a batch with its inputs captured as the model receives them (the images
    after the host's preprocessing and augmentation in the tower's dtype, the tokens and masks, and the noise and the
    time it drew), then the adapter's `inputs` on the same batch from the same generator state: every one the same
    bits, next to a control (another generator state);
  * exports the trainer's parameters into a second host model and compares its state with the first's, name by name:
    the weights go in and out of the host's layout unchanged;
  * takes one step through the adapter and the host's own forward, backward and clip from the same generator state
    and prints the two losses and gradient norms side by side: a reading (what a difference between the engine's step
    and the host's means is assessed by tests/native and tools/sigma_assess.py, against the host's own draws).

    PYTHONPATH=<repo>:<openpi>/src FRT_TRAIN_LIB=build/libflashrt_train.so python tools/hosts/openpi/adapter_check.py \
        --checkpoint model.safetensors [--config pi05_libero] [--launcher <openpi>/scripts/train_pytorch.py]
"""

import argparse
import inspect
import pathlib
import sys
import types

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import dump_reference_openpi as host_tools  # noqa: E402  (the host's model, its checkpoint names, a synthetic batch)

from flashrt_train.hosts.openpi import adapter, form  # noqa: E402


def bits(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t).view(np.uint8).reshape(-1)
    t = t.detach().contiguous()
    return (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).cpu().numpy().view(np.uint8).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="a TrainConfig of openpi's by name (default: the model's own defaults in the launcher's default form)")
    ap.add_argument("--launcher", default=None, help="scripts/train_pytorch.py of the installed openpi, for its schedule's fingerprint")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--arena-gib", type=float, default=16.0, help="the engine's activation arena (the host's model and its backward share the device)")
    args = ap.parse_args()
    dev = torch.device("cuda", args.device)
    failures = []

    def report(name, ok, detail=""):
        if not ok:
            failures.append(name)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)

    model, model_config = host_tools.build_model(dev)
    host_tools.load_checkpoint(model, args.checkpoint)
    model.train()

    # ---- the form ----
    if args.config:
        from openpi.training import config as _config

        train_config = _config.get_config(args.config)
    else:  # the launcher's defaults around the model's configuration
        optimizer = type("AdamW", (), {"b1": 0.9, "b2": 0.95, "eps": 1e-8, "weight_decay": 1e-10, "clip_gradient_norm": 1.0})()
        schedule = type("CosineDecaySchedule", (), {"warmup_steps": 1_000, "peak_lr": 2.5e-5, "decay_steps": 30_000, "decay_lr": 2.5e-6})()
        train_config = types.SimpleNamespace(model=model_config, pytorch_training_precision="bfloat16", optimizer=optimizer, lr_schedule=schedule,
                                             batch_size=args.batch, ema_decay=None, freeze_filter=None)
    try:
        f = form.read(train_config)
        print(f"form: {f}", flush=True)
    except form.FormError as e:
        print(f"form: refused: {e}", flush=True)
        return 1
    try:
        form.check_source(launcher_source=pathlib.Path(args.launcher).read_text() if args.launcher else None,
                          model_source=inspect.getsource(inspect.getmodule(type(model))))
        report("the mirrored host functions are the ones the adapter was written against", True,
               "launcher and model" if args.launcher else "model (no --launcher: the schedule's source not checked)")
    except form.FormError as e:
        report("the mirrored host functions are the ones the adapter was written against", False, str(e))

    # the launcher's form, on a smaller batch than its own
    step = adapter.Step(model, args.checkpoint, train_config, device=args.device, arena_bytes=int(args.arena_gib * (1 << 30)))
    obs, actions, _, _ = host_tools.make_observation(model_config, args.batch, args.seed, 160, dev)

    # ---- what the host's model receives, captured in its own forward ----
    seen, original_prefix, original_noise, original_time = {}, type(model).embed_prefix, type(model).sample_noise, type(model).sample_time

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        seen["images"] = [image.to(torch.bfloat16) for image in images]  # the tower's own cast of what it is handed
        seen["image_masks"] = torch.stack(list(img_masks), dim=1).to(torch.uint8).cpu().numpy()
        seen["lang_tokens"], seen["lang_masks"] = lang_tokens.to(torch.int64), lang_masks.to(torch.uint8).cpu().numpy()
        return original_prefix(self, images, img_masks, lang_tokens, lang_masks)

    def sample_noise(self, shape, device):
        seen["noise"] = original_noise(self, shape, device)
        return seen["noise"]

    def sample_time(self, bsize, device):
        seen["time"] = original_time(self, bsize, device)
        return seen["time"]

    type(model).embed_prefix, type(model).sample_noise, type(model).sample_time = embed_prefix, sample_noise, sample_time
    try:
        torch.manual_seed(args.seed)
        with torch.no_grad():
            model(obs, actions)
    finally:
        type(model).embed_prefix, type(model).sample_noise, type(model).sample_time = original_prefix, original_noise, original_time
    torch.manual_seed(args.seed)
    got = step.inputs(obs, actions)
    torch.manual_seed(args.seed + 1)
    other = step.inputs(obs, actions)
    for name in ("images", "image_masks", "lang_tokens", "lang_masks", "noise", "time"):
        want = seen[name]
        pairs = list(zip(got[name], want)) if name == "images" else [(got[name], want)]
        differ = sum(int((bits(a) != bits(b)).sum()) for a, b in pairs)
        total = sum(bits(b).size for _, b in pairs)
        control = None
        if name in ("images", "noise", "time"):  # what a draw decides: another generator state must give other bits
            others = list(zip(other[name], want)) if name == "images" else [(other[name], want)]
            control = sum(int((bits(a) != bits(b)).sum()) for a, b in others)
        report(f"the adapter's {name} are the host model's", differ == 0 and (control is None or control > 0),
               f"{differ} of {total} bytes differ" + (f"; control differs in {control}" if control is not None else ""))
    report("the actions are the batch's, in fp32", bool((bits(got["actions"]) == bits(actions.to(torch.float32))).all()))

    # ---- the weights, out of the trainer into the host's layout ----
    second, _ = host_tools.build_model(dev)
    step.export(second)
    first_state, second_state = model.state_dict(), second.state_dict()
    wrong = [name for name in first_state if not torch.equal(first_state[name], second_state[name])]
    report("the trainer's parameters exported into a host model are the host's own", not wrong and first_state.keys() == second_state.keys(),
           f"{len(first_state)} tensors" if not wrong else f"{len(wrong)} differ, first {wrong[0]}")
    del second

    # ---- one step each way, from the same generator state: a reading ----
    torch.manual_seed(args.seed)
    loss, norm = step(obs, actions, lr=f.lr(0))
    torch.manual_seed(args.seed)
    host_loss = model(obs, actions).mean()
    host_loss.backward()
    host_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=f.max_grad_norm)  # the norm before clipping, as the launcher logs it
    print(f"one step from the same generator state: the adapter's loss {loss:.9f}, gradient norm {norm:.6f}; the host's {float(host_loss):.9f}, "
          f"{float(host_norm):.6f} (differences {abs(loss - float(host_loss)):.2e}, {abs(norm - float(host_norm)):.2e})", flush=True)
    print("OPENPI_ADAPTER " + ("PASS" if not failures else "FAIL: " + "; ".join(failures)), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
