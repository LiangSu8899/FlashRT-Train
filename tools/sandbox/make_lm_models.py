"""The small models the language-model pipeline's checks run on, made from nothing.

A random decoder of the family's structure with its draft head and the host's references (the forward in fp32, in
bf16 and in the fp32_stream profile; the gradients of an update's loss), and the same decoder with a small random
image tower: seconds on a CPU, tens of megabytes, no checkpoint and no data. Every check of docs/LM.md that takes "a
small model" takes these, on any card.

    python tools/sandbox/make_lm_models.py <out dir>      # needs the host's packages (torch, transformers, safetensors)

    <out dir>/tiny4    config.json, model.safetensors, mtp.safetensors, reference_*.safetensors, reference_grads_*.safetensors
    <out dir>/tiny4v   the same decoder with the tower: config.json, model.safetensors, preprocessor_config.json
    <out dir>/tiny4w, tiny4wv   a decoder with heads enough to cut in four shares (8 query, 4 key/value heads), and with the tower

The references are the host's (tools/hosts/transformers/dump_reference_qwen3_5.py, dump_gradients_qwen3_5.py;
tools/hosts/transformers/dump_reference_lm_vision.py); this file only runs them in order and merges the tower into the decoder.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOST = ROOT / "tools" / "hosts" / "transformers"


def run(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *[str(a) for a in args]], check=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = pathlib.Path(sys.argv[1])
    tiny, tiny_v, tower = out / "tiny4", out / "tiny4v", out / "tiny4v_tower"
    out.mkdir(parents=True, exist_ok=True)
    # the decoder, its draft head and the forward's references: the same seed makes the same model under either profile
    run(HOST / "dump_reference_qwen3_5.py", "tiny", tiny)
    run(HOST / "dump_reference_qwen3_5.py", "tiny", tiny, "--profile", "fp32_stream")
    try:
        run(HOST / "dump_gradients_qwen3_5.py", tiny, tiny)
    except subprocess.CalledProcessError:
        # the host's bf16 backward on a CPU needs instructions some processors lack: what was written before it
        # failed stays, and the checks that read the missing reference say so
        missing = [name for name in ("reference_grads_float32.safetensors", "reference_grads_stream_bfloat16.safetensors") if not (tiny / name).exists()]
        print(f"the host's gradient dump stopped on this machine; not written: {', '.join(missing) or 'nothing'}", flush=True)
    # a small tower whose rows are as wide as the decoder's, merged into the decoder's checkpoint
    with open(tiny / "config.json") as f:
        config = json.load(f)
    hidden = config["text_config"]["hidden_size"]
    run(HOST / "dump_reference_lm_vision.py", "--make-tiny", tower, "--out", tower / "reference.safetensors", "--grids", "4x4,4x4",
        "--out-hidden", hidden)
    from safetensors.torch import load_file, save_file

    tiny_v.mkdir(exist_ok=True)
    with open(tower / "config.json") as f:
        config["vision_config"] = json.load(f)["vision_config"]
    config["image_token_id"] = 250
    with open(tiny_v / "config.json", "w") as f:
        json.dump(config, f, indent=1)
    tensors = load_file(str(tiny / "model.safetensors"))
    tensors.update(load_file(str(tower / "model.safetensors")))
    save_file(tensors, str(tiny_v / "model.safetensors"), metadata={"format": "pt"})
    with open(tiny_v / "preprocessor_config.json", "w") as f:
        json.dump({"patch_size": 4, "temporal_patch_size": 2, "merge_size": 2, "size": {"shortest_edge": 64, "longest_edge": 1048576},
                   "rescale_factor": 1 / 255, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}, f)
    for name in os.listdir(tiny):
        if name not in ("config.json", "model.safetensors") and (tiny / name).is_file() and not name.startswith("reference"):
            shutil.copy(tiny / name, tiny_v / name)
    shutil.copy(tower / "reference.safetensors", tiny_v / "reference_tower.safetensors")
    # a decoder of more heads, for cuts in four shares, and the same tower merged into it
    wide, wide_v = out / "tiny4w", out / "tiny4wv"
    run(HOST / "dump_reference_qwen3_5.py", "tiny", wide, "--wide")
    wide_v.mkdir(exist_ok=True)
    with open(wide / "config.json") as f:
        wide_config = json.load(f)
    wide_config["vision_config"], wide_config["image_token_id"] = config["vision_config"], 250
    with open(wide_v / "config.json", "w") as f:
        json.dump(wide_config, f, indent=1)
    tensors = load_file(str(wide / "model.safetensors"))
    tensors.update(load_file(str(tower / "model.safetensors")))
    save_file(tensors, str(wide_v / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(tiny_v / "preprocessor_config.json", wide_v / "preprocessor_config.json")
    for name in os.listdir(wide):
        if name not in ("config.json", "model.safetensors") and (wide / name).is_file() and not name.startswith("reference"):
            shutil.copy(wide / name, wide_v / name)
    shutil.rmtree(tower)
    print("made", tiny, sorted(os.listdir(tiny)))
    print("made", tiny_v, sorted(os.listdir(tiny_v)))
    print("made", wide, sorted(os.listdir(wide)))
    print("made", wide_v, sorted(os.listdir(wide_v)))


if __name__ == "__main__":
    main()
