"""The host's side of tools/lm_tower_check.py: the same loss of the same rows through the Qwen3.5-family model in
transformers, autograd from the log-probabilities back through the decoder and the image tower.

  tower_grads_qwen3_5.py <checkpoint dir> <the engine's file> <out file> [--form fp32|stream] [--max-memory 76GiB]
                         [--one-card] [--layers N]

The rows, positions, pixel values and generated rows are the engine's file's; the image rows are this host's own
tower's output from those pixel values. --form:
  fp32    every parameter in fp32, TF32 off (matrix products and convolutions): the reference
  stream  bf16 parameters with the residual stream in fp32 (the fp32_stream profile of dump_reference_qwen3_5.py),
          the tower in fp32 from the checkpoint's values, TF32 off; with --one-card (the profile's layer forwards
          take the place of a device map's hooks)
The layers are spread over the visible cards (accelerate's device map; --one-card: the whole model on the current
card); every layer is recomputed in the backward (gradient checkpointing).
--layers N: the decoder's first N layers only (as the engine's --layers).
The out file has the engine file's keys (lm_tower_check.py compare reads them). grads_of() is the computation, for a
script that loads the model otherwise (a trainer's own form).
"""
import argparse
import glob
import os
import sys

import torch
from safetensors.torch import load_file, save_file


def grads_of(model, rows, head_operands_bf16=False, autocast_dtype=None, image_rows_bf16=False):
    """The loss -(1/N) sum log p over the scored rows, its gradients: a dict in lm_tower_check.py's layout.
    image_rows_bf16: the tower's output rounded to bf16 before it joins the rows (a bf16 model's merge casts it to the
    embeddings' dtype; under the stream profile the lookup is widened to fp32, so the rounding is written out)."""
    lm = model.model.language_model
    visual = model.model.visual
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    for p in visual.parameters():
        p.requires_grad_(True)
    vdev = next(visual.parameters()).device
    dev = lm.embed_tokens.weight.device
    ids, pos = rows["input_ids"].to(dev), rows["position_ids"].to(dev)
    image_rows, scoring, targets = rows["image_rows"].to(dev), rows["scoring"], rows["targets"]
    ctx = torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype is not None else torch.autocast("cuda", enabled=False)
    with ctx:
        img = visual(rows["pixel_values"].to(vdev, torch.float32), grid_thw=rows["image_grid_thw"].to(vdev), return_dict=True).pooler_output
        embeds = lm.embed_tokens(ids)
        img = img.to(torch.bfloat16) if image_rows_bf16 else img
        embeds = embeds.index_put((image_rows,), img.to(dev, embeds.dtype))  # the image rows replaced, as the model's merge does
        embeds.retain_grad()
        final = lm(inputs_embeds=embeds[None], position_ids=pos[:, None, :], use_cache=False).last_hidden_state[0]
    h = final[scoring.to(final.device)]
    head = model.lm_head.weight
    if head_operands_bf16:  # bf16 operands, fp32 sums (exact products of bf16 values in fp32 and in TF32)
        h, w = h.to(torch.bfloat16).float(), head.to(torch.bfloat16).float()
    else:
        h, w = h.float(), head.float()
    logits = torch.nn.functional.linear(h, w.to(h.device))
    lp = torch.log_softmax(logits, dim=-1).gather(-1, targets[scoring].to(h.device)[:, None])[:, 0]
    loss = -lp.sum() / scoring.numel()
    loss.backward()
    out = {k: rows[k] for k in ("input_ids", "position_ids", "image_rows", "pixel_values", "image_grid_thw", "scoring", "targets")}
    out["loss"] = loss.detach().float().cpu().reshape(1)
    out["log_probs"] = lp.detach().float().cpu()
    out["adjoint"] = embeds.grad.float().cpu()
    for name, p in visual.named_parameters():
        if p.grad is not None:
            out["grad." + name] = p.grad.float().cpu()
    return out


def checkpoint_visual(model, model_dir):
    """The tower in fp32 from the checkpoint's own values (a bf16 load has rounded them)."""
    from safetensors import safe_open

    visual = model.model.visual
    visual.float()
    state = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "model*.safetensors"))):
        with safe_open(path, "pt") as f:
            for key in f.keys():
                if key.startswith("model.visual."):
                    state[key[len("model.visual."):]] = f.get_tensor(key).float()
    visual.load_state_dict(state, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("engine")
    ap.add_argument("out")
    ap.add_argument("--form", choices=("fp32", "stream"), default="fp32")
    ap.add_argument("--max-memory", default="76GiB")
    ap.add_argument("--one-card", action="store_true")
    ap.add_argument("--layers", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for setting in (getattr(torch.backends.cuda.matmul, "fp32_precision", None), getattr(torch.backends.cudnn, "fp32_precision", None)):
        if setting is not None:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            break
    from transformers import AutoConfig, AutoModelForImageTextToText

    dtype = torch.float32 if a.form == "fp32" else torch.bfloat16
    config = AutoConfig.from_pretrained(a.checkpoint)
    if a.layers:
        text = config.text_config
        text.num_hidden_layers = a.layers
        text.layer_types = list(text.layer_types)[: a.layers]
    n = torch.cuda.device_count()
    if a.form == "stream" and not a.one_card:
        sys.exit("--form stream: with --one-card (its layer forwards take the place of a device map's hooks)")
    if a.one_card:
        model = AutoModelForImageTextToText.from_pretrained(a.checkpoint, config=config, torch_dtype=dtype, attn_implementation="sdpa").to("cuda")
    else:
        model = AutoModelForImageTextToText.from_pretrained(a.checkpoint, config=config, torch_dtype=dtype, device_map="auto", max_memory={i: a.max_memory for i in range(n)},
                                                            attn_implementation="sdpa")
    checkpoint_visual(model, a.checkpoint)
    if a.form == "stream":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import dump_reference_qwen3_5 as D

        D.keep_stream_fp32(model.model.language_model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # (checkpointing is the training mode's; the model has no dropout)
    rows = load_file(a.engine)
    out = grads_of(model, rows, head_operands_bf16=a.form == "stream", image_rows_bf16=a.form == "stream")
    save_file({k: v.contiguous() for k, v in out.items()}, a.out, metadata={"source": f"transformers {a.form}"})
    adj = out["adjoint"]
    print(f"{a.form}: loss {float(out['loss'][0]):+.6f}; adjoint rms: image rows {float(adj[rows['image_rows']].pow(2).mean().sqrt()):.3e}, all rows {float(adj.pow(2).mean().sqrt()):.3e}; "
          f"{sum(1 for k in out if k.startswith('grad.'))} tower gradients -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
