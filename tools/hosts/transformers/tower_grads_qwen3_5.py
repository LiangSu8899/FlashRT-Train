"""The host's side of tools/lm/lm_tower_check.py: the same loss of the same rows through the Qwen3.5-family model in
transformers, autograd from the log-probabilities back through the decoder and the image tower.

  tower_grads_qwen3_5.py <checkpoint dir> <the engine's file> <out file> [--form fp32|stream] [--max-memory 76GiB]
                         [--one-card] [--layers N] [--decoder-grads 0,31,63] [--image-rows FILE]

The rows, positions, pixel values and generated rows are the engine's file's; the image rows are this host's own
tower's output from those pixel values. --form:
  fp32    every parameter in fp32, TF32 off (matrix products and convolutions): the reference
  stream  bf16 parameters with the residual stream in fp32 (the fp32_stream profile of dump_reference_qwen3_5.py),
          the tower in fp32 from the checkpoint's values, TF32 off; with --one-card (the profile's layer forwards
          take the place of a device map's hooks)
The layers are spread over the visible cards (accelerate's device map; --one-card: the whole model on the current
card); every layer is recomputed in the backward (gradient checkpointing).
--layers N: the decoder's first N layers only (as the engine's --layers). --dump-adjoints DIR: the stream's adjoint
at every layer's input (grads_of's dump_dir). --decoder-grads: the listed decoder layers' parameters' gradients too
(decoder.layers.<i>.<parameter>, fp32; a bf16 model's are bf16 values), each taken to host memory as it is whole.
--image-rows FILE: the image rows from FILE's image_embeds (the engine's, as its decoder took them) in place of this
host's tower's output (no tower gradients then). --gdn torch | recurrent: the Gated DeltaNet layers' rule from
transformers' own torch forms in place of flash-linear-attention's kernels (whose chunked forms take TF32 products on
cards that have them, whatever torch's settings): a reference without TF32 anywhere.
The out file has the engine file's keys (lm_tower_check.py compare reads them). grads_of() is the computation, for a
script that loads the model otherwise (a trainer's own form).
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def grads_of(model, rows, head_operands_bf16=False, autocast_dtype=None, image_rows_bf16=False, dump_dir=None, inject_dir=None, decoder_layers=(),
             image_rows_given=None, stream_dir=None, stream_inject=None):
    """The loss -(1/N) sum log p over the scored rows, its gradients: a dict in lm_tower_check.py's layout.
    image_rows_bf16: the tower's output rounded to bf16 before it joins the rows (a bf16 model's merge casts it to the
    embeddings' dtype; under the stream profile the lookup is widened to fp32, so the rounding is written out).
    dump_dir: the stream's adjoint at every layer's input, its middle (between its halves) and the final norm's input,
    fp32 [rows, hidden] in dump_dir/adjoint_<boundary>.f32 (2 l: layer l's input, 2 l + 1 its middle, 2 L: the final
    norm's; the engine's FRT_TRAIN_LM_DUMP_ADJOINT numbering). inject_dir (with dump_dir): the gradient arriving at
    every such boundary replaced by inject_dir/adjoint_<boundary>.f32 where there is one (the engine's
    FRT_TRAIN_LM_INJECT_ADJOINT): each half's dump is its backward of that adjoint. decoder_layers: those layers' parameters' gradients too, decoder.layers.<i>.<name>.
    image_rows_given [image rows, hidden]: the image rows the decoder takes in place of the tower's (no tower
    gradients then). The out dict's image_embeds: the image rows as the decoder took them. stream_dir: the forward's
    residual stream at every layer's input, its middle and the final norm's, stream_dir/stream_<boundary>.f32 (the engine's
    FRT_TRAIN_LM_DUMP_STREAM)."""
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
    taken, arrived, handles, decoder = {}, {}, [], {}
    for i in decoder_layers:  # each gradient to host memory once whole (a device holds one at a time)
        for name, p in lm.layers[i].named_parameters():
            p.requires_grad_(True)

            def moved(param, name=f"layers.{i}.{name}"):
                decoder[name] = param.grad.detach().float().cpu()
                param.grad = None
            handles.append(p.register_post_accumulate_grad_hook(moved))
    if stream_inject:  # a layer's input replaced by a reference's stream where there is one (stream_<2 l>.f32)
        def given(boundary):
            path = os.path.join(stream_inject, f"stream_{boundary}.f32")

            def hook(module, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                y = torch.from_numpy(np.fromfile(path, dtype=np.float32)).reshape(x.shape).to(x.device, x.dtype)
                return ((y,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": y})
            return hook
        for i, layer in enumerate(lm.layers):
            if os.path.exists(os.path.join(stream_inject, f"stream_{2 * i}.f32")):
                handles.append(layer.register_forward_pre_hook(given(2 * i), with_kwargs=True))
    if stream_dir:  # the forward's residual stream at every layer's input, its middle and the final norm's (the first forward's)
        os.makedirs(stream_dir, exist_ok=True)
        written = set()

        def write(boundary):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("hidden_states")
                if boundary not in written and x is not None:
                    written.add(boundary)
                    x.detach().reshape(-1, x.shape[-1]).float().cpu().numpy().tofile(os.path.join(stream_dir, f"stream_{boundary}.f32"))
            return hook
        for i, layer in enumerate(lm.layers):
            handles.append(layer.register_forward_pre_hook(write(2 * i), with_kwargs=True))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(write(2 * i + 1), with_kwargs=True))
        handles.append(lm.norm.register_forward_pre_hook(write(2 * len(lm.layers)), with_kwargs=True))
    if dump_dir:  # each boundary's tensor of the first forward (checkpointing calls a layer again in the backward)
        def take(boundary):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("hidden_states")
                if boundary not in taken and x is not None and x.requires_grad:
                    taken[boundary] = True  # (not the tensor: checkpointing frees a layer's middle)
                    path = os.path.join(inject_dir, f"adjoint_{boundary}.f32") if inject_dir else ""
                    path = path if boundary > 0 and path and os.path.exists(path) else ""

                    def keep(g, boundary=boundary, path=path):  # the adjoint as computed here (to host memory), then (injected) the given one on
                        arrived[boundary] = g.detach().float().cpu()
                        if not path:
                            return None
                        return torch.from_numpy(np.fromfile(path, dtype=np.float32)).reshape(g.shape).to(g.device, g.dtype)  # (read when it is needed)
                    x.register_hook(keep)
            return hook
        for i, layer in enumerate(lm.layers):
            handles.append(layer.register_forward_pre_hook(take(2 * i), with_kwargs=True))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(take(2 * i + 1), with_kwargs=True))  # the layer's middle
        handles.append(lm.norm.register_forward_pre_hook(take(2 * len(lm.layers)), with_kwargs=True))
    with ctx:
        if image_rows_given is None:
            img = visual(rows["pixel_values"].to(vdev, torch.float32), grid_thw=rows["image_grid_thw"].to(vdev), return_dict=True).pooler_output
        else:
            img = image_rows_given.to(dev, torch.float32).requires_grad_(True)
        embeds = lm.embed_tokens(ids)
        img = img.to(torch.bfloat16) if image_rows_bf16 else img
        embeds = embeds.index_put((image_rows,), img.to(dev, embeds.dtype))  # the image rows replaced, as the model's merge does
        if embeds.requires_grad:  # (not in a forward-only run)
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
    for handle in handles:
        handle.remove()
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        for boundary, g in arrived.items():
            g.reshape(-1, g.shape[-1]).numpy().tofile(os.path.join(dump_dir, f"adjoint_{boundary}.f32"))
    out = {k: rows[k] for k in ("input_ids", "position_ids", "image_rows", "pixel_values", "image_grid_thw", "scoring", "targets")}
    out["loss"] = loss.detach().float().cpu().reshape(1)
    out["log_probs"] = lp.detach().float().cpu()
    out["adjoint"] = embeds.grad.float().cpu()
    out["image_embeds"] = img.detach().float().cpu()
    for name, p in visual.named_parameters():
        if p.grad is not None:
            out["grad." + name] = p.grad.float().cpu()
    for name, g in decoder.items():
        out["decoder." + name] = g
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
    ap.add_argument("--dump-adjoints", default=None, help="a directory: the stream's adjoint at every layer's input")
    ap.add_argument("--tf32", action="store_true", help="TF32 on (a perturbation of the fp32 form: how much its result moves)")
    ap.add_argument("--inject-adjoints", default=None, help="a directory: every layer's output given its adjoint from there")
    ap.add_argument("--gdn", choices=("auto", "torch", "recurrent"), default="auto",
                    help="the Gated DeltaNet layers' rule: the model's own choice (flash-linear-attention when installed), or "
                         "transformers' torch forms (the chunked one, or token by token): no TF32 in them")
    ap.add_argument("--inject-stream", default=None, help="--forward-only: a directory; a layer's input replaced by its stream_<2 l>.f32 where there is one")
    ap.add_argument("--forward-only", action="store_true", help="with --dump-stream: the forward only (no gradients, no out file)")
    ap.add_argument("--dump-stream", default=None, help="a directory: the forward's residual stream at every layer's input")
    ap.add_argument("--image-rows", default="", help="a file whose image_embeds the decoder takes in place of the tower's output")
    ap.add_argument("--decoder-grads", default="", help="decoder layers (comma separated) whose parameters' gradients the file has too")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.backends.cudnn.allow_tf32 = a.tf32
    for setting in (getattr(torch.backends.cuda.matmul, "fp32_precision", None), getattr(torch.backends.cudnn, "fp32_precision", None)):
        if setting is not None:
            torch.backends.cuda.matmul.fp32_precision = "tf32" if a.tf32 else "ieee"
            torch.backends.cudnn.conv.fp32_precision = "tf32" if a.tf32 else "ieee"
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
    if a.gdn != "auto":  # flash-linear-attention's chunked kernels take TF32 products on cards that have them
        import importlib

        Q = importlib.import_module(type(model).__module__)
        if a.gdn == "torch":
            rule = Q.torch_chunk_gated_delta_rule
        else:
            def rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_):
                return Q.torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel)
        swapped = 0
        for layer in model.model.language_model.layers:
            if getattr(layer, "linear_attn", None) is not None:
                layer.linear_attn.chunk_gated_delta_rule = rule
                swapped += 1
        print(f"the Gated DeltaNet rule of {swapped} layers: transformers' {a.gdn} form", flush=True)
    if a.form == "stream":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import dump_reference_qwen3_5 as D

        D.keep_stream_fp32(model.model.language_model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # (checkpointing is the training mode's; the model has no dropout)
    rows = load_file(a.engine)
    if a.forward_only:  # the forward's stream only (--dump-stream): no gradients, no out file
        if not a.dump_stream:
            sys.exit("--forward-only: with --dump-stream")
        model.gradient_checkpointing_disable()
        model.eval()
        with torch.no_grad():
            try:
                grads_of(model, rows, head_operands_bf16=a.form == "stream", image_rows_bf16=a.form == "stream", stream_dir=a.dump_stream,
                         stream_inject=a.inject_stream)
            except RuntimeError as err:  # (the loss's backward without gradients: the stream is written by then)
                if "does not require grad" not in str(err):
                    raise
        print(f"{a.form}: the forward's stream -> {a.dump_stream}", flush=True)
        return
    out = grads_of(model, rows, head_operands_bf16=a.form == "stream", image_rows_bf16=a.form == "stream", dump_dir=a.dump_adjoints,
                   inject_dir=a.inject_adjoints, decoder_layers=[int(x) for x in a.decoder_grads.split(",")] if a.decoder_grads else (),
                   image_rows_given=load_file(a.image_rows)["image_embeds"] if a.image_rows else None, stream_dir=a.dump_stream)
    save_file({k: v.contiguous() for k, v in out.items()}, a.out, metadata={"source": f"transformers {a.form}"})
    adj = out["adjoint"]
    print(f"{a.form}: loss {float(out['loss'][0]):+.6f}; adjoint rms: image rows {float(adj[rows['image_rows']].pow(2).mean().sqrt()):.3e}, all rows {float(adj.pow(2).mean().sqrt()):.3e}; "
          f"{sum(1 for k in out if k.startswith('grad.'))} tower gradients, {sum(1 for k in out if k.startswith('decoder.'))} decoder ones -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
