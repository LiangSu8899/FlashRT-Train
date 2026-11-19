"""Reference dumps of the Qwen3.5-family text decoder from the host's own implementation (transformers), CPU.

  dump_reference_qwen3_5.py tiny  <out dir> [--layers 4] [--tokens 96] [--seed 0]
      a small random model of the same structure (the kernels' head dimensions, few heads, a small vocabulary):
      writes it as a checkpoint in the family's layout (config.json, model.safetensors) and the dumps below.
  dump_reference_qwen3_5.py layers <checkpoint dir> <out dir> --layers N [--tokens 96] [--seed 0]
                                     [--device cpu|cuda] [--dtypes float32,bfloat16]
      the first N decoder layers of a real checkpoint (the embedding, the layers, the final norm and the head are read
      from its safetensors files; nothing else is loaded), on token ids drawn at random. Without float32 among the
      dtypes the model is never held in fp32 (a whole 27B decoder in bf16 is 54 GB, in fp32 twice that).

Parameters the checkpoint stores in fp32 stay fp32 when the host runs in bf16 (the family's checkpoints keep the
Gated DeltaNet's A_log that way).

--profile fp32_stream: the host's model in bf16 with its residual stream kept in fp32, as a trainer that widens the
embedding does it: every layer's bf16 output is added to the fp32 stream, the layer norms and the final norm read the
fp32 stream and round once to bf16, the rotary tables stay fp32 and the rotated queries and keys are rounded once,
the logits are the fp32 products of the bf16 final states and head; every parameter holds a bf16 value. Written as
reference_stream_bfloat16*.safetensors (the fp32 forward is the same function under either profile).

The dumps, one file per dtype the host ran in (reference_float32.safetensors, reference_bfloat16.safetensors; with
--device cuda the names end in _cuda):
  input_ids [n] int64, position_ids [4, n] int64 (text, t, h, w: a span of the sequence is laid out as an image grid),
  embed [n, hidden], mix_<i> [n, hidden] (the token mixer's output of layer i, before the residual),
  layer_<i> [n, hidden] (the layer's output), final [n, hidden] (after the last norm), logits [n, vocab]; all fp32.
The host's torch paths are forced (no flash-linear-attention or causal-conv1d kernels), so the dump is what the
modeling file's own arithmetic gives on this machine; which path the host took is written to the dump's metadata.
"""
import argparse
import glob
import json
import os
import struct

import torch
from safetensors.torch import save_file

import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

FAST = {"causal_conv1d": M.causal_conv1d_fn is not None, "flash_linear_attention": M.chunk_gated_delta_rule is not None}
M.causal_conv1d_fn = M.causal_conv1d_update = None
M.chunk_gated_delta_rule = M.fused_recurrent_gated_delta_rule = M.FusedRMSNormGated = None
M.is_fast_path_available = False


def tiny_config(layers):
    return Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, intermediate_size=384, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=256, linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=2, linear_num_value_heads=6, max_position_embeddings=4096, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [11, 11, 10], "mrope_interleaved": True})


def randomize(model, head, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in list(model.named_parameters()) + [("lm_head.weight", head)]:
        with torch.no_grad():
            if name.endswith("A_log"):
                p.copy_(torch.log(0.01 + 4.0 * torch.rand(p.shape, generator=g)))
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=g))
            elif name.endswith("linear_attn.norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                p.copy_(0.2 * torch.randn(p.shape, generator=g))  # the (1 + w) form
            elif "conv1d" in name:
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif name.endswith("embed_tokens.weight"):
                p.copy_(torch.randn(p.shape, generator=g))
            else:  # a linear's [out, in]
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(path, meta, base):
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[meta["dtype"]]
    a, b = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        raw = bytearray(f.read(b - a))
    return torch.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).clone()


def load_layers(ckpt, layers, hold):
    """The truncated model with its parameters in `hold` (assigned, not copied twice), the head, and the values of the
    parameters the checkpoint stores in fp32."""
    config = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
    config = {k: v for k, v in config.items() if k in Qwen3_5TextConfig.__dataclass_fields__ or k == "rope_parameters"}
    config["num_hidden_layers"] = layers
    config["layer_types"] = config["layer_types"][:layers]
    cfg = Qwen3_5TextConfig(**config)
    # no fp32 copy and no random initialization of parameters that are about to be replaced
    for cls in (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv1d):
        cls.reset_parameters = lambda self: None
    M.Qwen3_5PreTrainedModel._init_weights = lambda self, module: None
    torch.set_default_dtype(hold)
    model = M.Qwen3_5TextModel(cfg)
    torch.set_default_dtype(torch.float32)
    state, head, stored_f32 = {}, None, {}
    prefix = "model.language_model."
    want = set(model.state_dict().keys())
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        h, base = header(path)
        for name, meta in h.items():
            if name == "__metadata__":
                continue
            if name == "lm_head.weight":
                head = read_tensor(path, meta, base)
            elif name.startswith(prefix) and name[len(prefix):] in want:
                t = read_tensor(path, meta, base)
                if meta["dtype"] == "F32":
                    stored_f32[name[len(prefix):]] = t.clone()
                state[name[len(prefix):]] = t.to(hold)
    missing = want - set(state)
    assert not missing and head is not None, sorted(missing)[:5]
    model.load_state_dict(state, assign=True)
    return cfg, model, head.to(hold), stored_f32


def positions(n, grid=4):
    """Text positions with an image-like span: `grid` x `grid` tokens sharing t, with h and w along the grid."""
    start = max(4, n // 4)
    rows = []
    at = 0
    for i in range(n):
        if start <= i < start + grid * grid:
            r, c = divmod(i - start, grid)
            rows.append((i, start, start + r, start + c))
            at = start + grid
        else:
            rows.append((i, at, at, at))
            at += 1
    return torch.tensor(rows, dtype=torch.int64).t().contiguous()


@torch.no_grad()
def keep_stream_fp32(model):
    """The fp32_stream profile on a bf16 model, with the module's own operations."""
    import types

    lookup = model.embed_tokens.forward
    model.embed_tokens.forward = lambda input_ids: lookup(input_ids).float()
    rotate = M.apply_rotary_pos_emb

    def rotate_once(q, k, cos, sin, unsqueeze_dim=1):
        q_embed, k_embed = rotate(q, k, cos, sin, unsqueeze_dim)
        return q_embed.to(q.dtype), k_embed.to(k.dtype)

    M.apply_rotary_pos_emb = rotate_once

    def layer_forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
        mixed = self.input_layernorm(hidden_states).to(torch.bfloat16)  # the norm of the fp32 stream, rounded once
        if self.layer_type == "linear_attention":
            mixed = self.linear_attn(hidden_states=mixed, cache_params=past_key_values, attention_mask=attention_mask, **kwargs)
        else:
            mixed, _ = self.self_attn(hidden_states=mixed, attention_mask=attention_mask, position_ids=position_ids,
                                      past_key_values=past_key_values, position_embeddings=position_embeddings, **kwargs)
        hidden_states = hidden_states + mixed  # fp32 + bf16
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states).to(torch.bfloat16))

    for layer in model.layers:
        layer.forward = types.MethodType(layer_forward, layer)
    final = model.norm.forward
    model.norm.forward = lambda x: final(x).to(torch.bfloat16)


def dump(model, head, ids, pos, dtype, path, extra, stored_f32, device, stream=False):
    model = model.to(dtype).eval()
    if not stream:  # under fp32_stream the host holds every parameter in bf16
        for name, p in model.named_parameters():
            if name in stored_f32:
                p.data = stored_f32[name].clone()
    model = model.to(device)
    head = head.to(dtype).to(device)
    out = {"input_ids": ids, "position_ids": pos}
    ids, pos = ids.to(device), pos.to(device)
    hooks = []
    def keep(name):
        def hook(_m, _i, o):
            out[name] = (o[0] if isinstance(o, tuple) else o)[0].float().cpu().clone()
        return hook
    hooks.append(model.embed_tokens.register_forward_hook(keep("embed")))
    for i, layer in enumerate(model.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer_{i}")))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        hooks.append(mixer.register_forward_hook(keep(f"mix_{i}")))
    final = model(input_ids=ids[None], position_ids=pos[:, None, :]).last_hidden_state
    out["final"] = final[0].float().cpu().clone()
    logits = torch.nn.functional.linear(final.float(), head.float()) if stream else torch.nn.functional.linear(final, head)
    out["logits"] = logits[0].float().cpu().clone()
    for h in hooks:
        h.remove()
    save_file(out, path, metadata={k: str(v) for k, v in {**extra, "dtype": str(dtype), "device": device, **{"host_has_" + k: v for k, v in FAST.items()}}.items()})
    print(path, {k: tuple(v.shape) for k, v in out.items() if k in ("embed", "final", "logits")},
          "final rms", round(float(out["final"].pow(2).mean().sqrt()), 4), "logits rms", round(float(out["logits"].pow(2).mean().sqrt()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tiny", "layers"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--profile", default="bf16", choices=["bf16", "fp32_stream"])
    a = ap.parse_args()
    dtypes = [torch.bfloat16] if a.profile == "fp32_stream" else [getattr(torch, d) for d in a.dtypes.split(",")]
    torch.manual_seed(a.seed)
    out_dir = a.paths[-1]
    os.makedirs(out_dir, exist_ok=True)
    if a.mode == "tiny":
        cfg = tiny_config(a.layers)
        model = M.Qwen3_5TextModel(cfg)
        head = torch.empty(cfg.vocab_size, cfg.hidden_size)
        randomize(model, head, a.seed)
        state = {"model.language_model." + k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
        for k in list(state):
            if k.endswith("A_log") or k.endswith("dt_bias"):
                state[k] = state[k].float()
        state["lm_head.weight"] = head.to(torch.bfloat16)
        # the host runs the weights the checkpoint holds: bf16 values in every dtype
        model.load_state_dict({k[len("model.language_model."):]: v.float() for k, v in state.items() if k != "lm_head.weight"})
        head = state["lm_head.weight"].float()
        save_file(state, os.path.join(out_dir, "model.safetensors"))
        json.dump({"model_type": "qwen3_5", "text_config": {**cfg.to_dict(), "mamba_ssm_dtype": "float32"}}, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
        stored_f32 = {k[len("model.language_model."):]: v.clone() for k, v in state.items() if v.dtype == torch.float32}
    else:
        cfg, model, head, stored_f32 = load_layers(a.paths[0], a.layers, torch.float32 if torch.float32 in dtypes else torch.bfloat16)
    g = torch.Generator().manual_seed(a.seed + 1)
    ids = torch.randint(0, cfg.vocab_size, (a.tokens,), generator=g)
    pos = positions(a.tokens)
    suffix = "" if a.device == "cpu" else "_" + a.device
    stream = a.profile == "fp32_stream"
    if stream:
        keep_stream_fp32(model)
    for dtype in dtypes:
        dump(model, head, ids, pos, dtype, os.path.join(out_dir, f"reference_{'stream_' if stream else ''}{str(dtype).split('.')[-1]}{suffix}.safetensors"),
             {"mode": a.mode, "layers": a.layers, "seed": a.seed, "profile": a.profile, "layer_types": ",".join(cfg.layer_types)}, stored_f32, a.device, stream)


if __name__ == "__main__":
    main()
