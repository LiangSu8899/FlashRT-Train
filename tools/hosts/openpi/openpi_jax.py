"""openpi's JAX π0.5 model from the public PyTorch checkpoint, for the JAX host's reference dump and step time.

The public checkpoint (`lerobot/pi05_base`, safetensors, fp32) is stored under openpi's PyTorch module names. openpi
ships the JAX -> PyTorch conversion (`examples/convert_jax_model_to_pytorch.py`); this module is its inverse: the same
reshapes and transposes, applied the other way, into the parameter tree `Pi0Config(pi05=True).create()` builds
(`PaliGemma/img/...`, `PaliGemma/llm/...`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`;
layer-stacked arrays for the transformer blocks). Everything stays fp32, as `restore_params(..., dtype=float32)` would
load the original checkpoint; the model casts to its compute dtype at use.

Needs openpi's JAX dependencies on the path (`PYTHONPATH=<openpi>/src`).
"""

from __future__ import annotations

import json
import struct

import numpy as np

VISION = "paligemma_with_expert.paligemma.model.vision_tower.vision_model."
LM = "paligemma_with_expert.paligemma.model.language_model."
EXPERT = "paligemma_with_expert.gemma_expert.model."
PROJECTOR = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear."
TIED_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"
EMBED = LM + "embed_tokens.weight"


def read_safetensors(path):
    """All tensors of a safetensors file as float32 numpy arrays (bf16 widened), plus the file's metadata."""
    dtypes = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": None,
        "I64": np.int64,
        "I32": np.int32,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if info["dtype"] == "BF16":
                bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = bits.view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=dtypes[info["dtype"]])
            out[name] = arr.reshape(info["shape"])
    return out, header.get("__metadata__") or {}


def torch_state_to_jax_params(state, *, strip_prefix="model."):
    """openpi PyTorch module names -> the JAX parameter tree (nested dict of fp32 numpy arrays)."""
    t = {}
    for k, v in state.items():
        name = k[len(strip_prefix) :] if k.startswith(strip_prefix) else k
        t[name] = np.asarray(v, dtype=np.float32)
    if EMBED not in t and TIED_HEAD in t:
        t[EMBED] = t[TIED_HEAD]  # the embedding is tied to the head; either name may be stored

    def get(name):
        if name not in t:
            raise KeyError(f"checkpoint lacks {name}")
        return t[name]

    def stack(fmt, n, fn):
        return np.stack([fn(get(fmt.format(i))) for i in range(n)])

    # ---- SigLIP ------------------------------------------------------------------------------------------------------
    n_vis = 0
    while f"{VISION}encoder.layers.{n_vis}.layer_norm1.weight" in t:
        n_vis += 1
    width = get(f"{VISION}embeddings.patch_embedding.bias").shape[0]
    heads = 16
    head_dim = width // heads
    v = f"{VISION}encoder.layers.{{}}."
    img = {
        "embedding": {
            "kernel": get(f"{VISION}embeddings.patch_embedding.weight").transpose(2, 3, 1, 0),  # [14,14,3,W]
            "bias": get(f"{VISION}embeddings.patch_embedding.bias"),
        },
        "pos_embedding": get(f"{VISION}embeddings.position_embedding.weight")[None],  # [1, 256, W]
        "Transformer": {
            "encoderblock": {
                "LayerNorm_0": {
                    "scale": stack(v + "layer_norm1.weight", n_vis, lambda a: a),
                    "bias": stack(v + "layer_norm1.bias", n_vis, lambda a: a),
                },
                "LayerNorm_1": {
                    "scale": stack(v + "layer_norm2.weight", n_vis, lambda a: a),
                    "bias": stack(v + "layer_norm2.bias", n_vis, lambda a: a),
                },
                "MlpBlock_0": {
                    "Dense_0": {
                        "kernel": stack(v + "mlp.fc1.weight", n_vis, lambda a: a.T),
                        "bias": stack(v + "mlp.fc1.bias", n_vis, lambda a: a),
                    },
                    "Dense_1": {
                        "kernel": stack(v + "mlp.fc2.weight", n_vis, lambda a: a.T),
                        "bias": stack(v + "mlp.fc2.bias", n_vis, lambda a: a),
                    },
                },
                "MultiHeadDotProductAttention_0": {
                    **{
                        name: {
                            "kernel": stack(
                                v + f"self_attn.{proj}.weight", n_vis, lambda a: a.T.reshape(width, heads, head_dim)
                            ),
                            "bias": stack(v + f"self_attn.{proj}.bias", n_vis, lambda a: a.reshape(heads, head_dim)),
                        }
                        for name, proj in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj"))
                    },
                    "out": {
                        "kernel": stack(
                            v + "self_attn.out_proj.weight", n_vis, lambda a: a.T.reshape(heads, head_dim, width)
                        ),
                        "bias": stack(v + "self_attn.out_proj.bias", n_vis, lambda a: a),
                    },
                },
            },
            "encoder_norm": {
                "scale": get(f"{VISION}post_layernorm.weight"),
                "bias": get(f"{VISION}post_layernorm.bias"),
            },
        },
        "head": {"kernel": get(f"{PROJECTOR}weight").T, "bias": get(f"{PROJECTOR}bias")},
    }

    # ---- Gemma: the language model (index "") and the action expert (index "_1") ------------------------------------
    def gemma(prefix, suffix, adarms):
        n = 0
        while f"{prefix}layers.{n}.self_attn.q_proj.weight" in t:
            n += 1
        q0 = get(f"{prefix}layers.0.self_attn.q_proj.weight")  # [heads*hd, D]
        k0 = get(f"{prefix}layers.0.self_attn.k_proj.weight")  # [hd, D] (one kv head)
        hd = k0.shape[0]
        n_heads = q0.shape[0] // hd
        d = q0.shape[1]
        p = f"{prefix}layers.{{}}."
        layers = {
            "attn": {
                f"q_einsum{suffix}": {
                    "w": stack(p + "self_attn.q_proj.weight", n, lambda a: a.reshape(n_heads, hd, d).transpose(0, 2, 1))
                },
                f"kv_einsum{suffix}": {
                    "w": np.stack(
                        [
                            np.stack(
                                [
                                    get(p.format(i) + "self_attn.k_proj.weight").T[None],
                                    get(p.format(i) + "self_attn.v_proj.weight").T[None],
                                ]
                            )
                            for i in range(n)
                        ]
                    )
                },
                f"attn_vec_einsum{suffix}": {
                    "w": stack(p + "self_attn.o_proj.weight", n, lambda a: a.T.reshape(n_heads, hd, d))
                },
            },
            f"mlp{suffix}": {
                "gating_einsum": np.stack(
                    [
                        np.stack(
                            [get(p.format(i) + "mlp.gate_proj.weight").T, get(p.format(i) + "mlp.up_proj.weight").T]
                        )
                        for i in range(n)
                    ]
                ),
                "linear": stack(p + "mlp.down_proj.weight", n, lambda a: a.T),
            },
        }
        if adarms:
            for jax_name, torch_name in (
                ("pre_attention_norm", "input_layernorm"),
                ("pre_ffw_norm", "post_attention_layernorm"),
            ):
                layers[f"{jax_name}{suffix}"] = {
                    "Dense_0": {
                        "kernel": stack(p + f"{torch_name}.dense.weight", n, lambda a: a.T),
                        "bias": stack(p + f"{torch_name}.dense.bias", n, lambda a: a),
                    }
                }
            final = {
                f"final_norm{suffix}": {
                    "Dense_0": {"kernel": get(f"{prefix}norm.dense.weight").T, "bias": get(f"{prefix}norm.dense.bias")}
                }
            }
        else:
            for jax_name, torch_name in (
                ("pre_attention_norm", "input_layernorm"),
                ("pre_ffw_norm", "post_attention_layernorm"),
            ):
                layers[f"{jax_name}{suffix}"] = {"scale": stack(p + f"{torch_name}.weight", n, lambda a: a)}
            final = {f"final_norm{suffix}": {"scale": get(f"{prefix}norm.weight")}}
        return layers, final

    lm_layers, lm_final = gemma(LM, "", adarms=False)
    ex_layers, ex_final = gemma(EXPERT, "_1", adarms=True)
    llm = {"embedder": {"input_embedding": get(EMBED)}, "layers": {}}
    llm["layers"]["attn"] = {**lm_layers["attn"], **ex_layers["attn"]}
    llm["layers"]["mlp"] = lm_layers["mlp"]
    llm["layers"]["mlp_1"] = ex_layers["mlp_1"]
    for k in ("pre_attention_norm", "pre_ffw_norm"):
        llm["layers"][k] = lm_layers[k]
        llm["layers"][k + "_1"] = ex_layers[k + "_1"]
    llm.update(lm_final)
    llm.update(ex_final)

    def linear(name):
        return {"kernel": get(f"{name}.weight").T, "bias": get(f"{name}.bias")}

    return {
        "PaliGemma": {"img": img, "llm": llm},
        "action_in_proj": linear("action_in_proj"),
        "action_out_proj": linear("action_out_proj"),
        "time_mlp_in": linear("time_mlp_in"),
        "time_mlp_out": linear("time_mlp_out"),
    }


def jax_params_to_torch_state(tree):
    """The JAX parameter tree (or a gradient / moment tree of the same shape) -> openpi PyTorch module names, fp32
    numpy arrays: openpi's conversion (examples/convert_jax_model_to_pytorch.py), applied to one stacked array at a
    time. The tied embedding is reported under the language model's `embed_tokens.weight`, as the PyTorch host names
    it."""
    out = {}
    img = tree["PaliGemma"]["img"]
    llm = tree["PaliGemma"]["llm"]
    A = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731

    out[f"{VISION}embeddings.patch_embedding.weight"] = A(img["embedding"]["kernel"]).transpose(3, 2, 0, 1)
    out[f"{VISION}embeddings.patch_embedding.bias"] = A(img["embedding"]["bias"])
    out[f"{VISION}embeddings.position_embedding.weight"] = A(img["pos_embedding"])[0]
    blk = img["Transformer"]["encoderblock"]
    n_vis = A(blk["LayerNorm_0"]["scale"]).shape[0]
    width = A(img["embedding"]["bias"]).shape[0]
    for i in range(n_vis):
        v = f"{VISION}encoder.layers.{i}."
        out[v + "layer_norm1.weight"] = A(blk["LayerNorm_0"]["scale"])[i]
        out[v + "layer_norm1.bias"] = A(blk["LayerNorm_0"]["bias"])[i]
        out[v + "layer_norm2.weight"] = A(blk["LayerNorm_1"]["scale"])[i]
        out[v + "layer_norm2.bias"] = A(blk["LayerNorm_1"]["bias"])[i]
        out[v + "mlp.fc1.weight"] = A(blk["MlpBlock_0"]["Dense_0"]["kernel"])[i].T
        out[v + "mlp.fc1.bias"] = A(blk["MlpBlock_0"]["Dense_0"]["bias"])[i]
        out[v + "mlp.fc2.weight"] = A(blk["MlpBlock_0"]["Dense_1"]["kernel"])[i].T
        out[v + "mlp.fc2.bias"] = A(blk["MlpBlock_0"]["Dense_1"]["bias"])[i]
        attn = blk["MultiHeadDotProductAttention_0"]
        for name, proj in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            out[v + f"self_attn.{proj}.weight"] = A(attn[name]["kernel"])[i].reshape(width, -1).T
            out[v + f"self_attn.{proj}.bias"] = A(attn[name]["bias"])[i].reshape(-1)
        out[v + "self_attn.out_proj.weight"] = A(attn["out"]["kernel"])[i].reshape(-1, width).T
        out[v + "self_attn.out_proj.bias"] = A(attn["out"]["bias"])[i]
    out[f"{VISION}post_layernorm.weight"] = A(img["Transformer"]["encoder_norm"]["scale"])
    out[f"{VISION}post_layernorm.bias"] = A(img["Transformer"]["encoder_norm"]["bias"])
    out[f"{PROJECTOR}weight"] = A(img["head"]["kernel"]).T
    out[f"{PROJECTOR}bias"] = A(img["head"]["bias"])
    out[EMBED] = A(llm["embedder"]["input_embedding"])

    layers = llm["layers"]
    for prefix, suffix, adarms in ((LM, "", False), (EXPERT, "_1", True)):
        q = A(layers["attn"][f"q_einsum{suffix}"]["w"])  # [L, heads, D, hd]
        kv = A(layers["attn"][f"kv_einsum{suffix}"]["w"])  # [L, 2, 1, D, hd]
        o = A(layers["attn"][f"attn_vec_einsum{suffix}"]["w"])  # [L, heads, hd, D]
        gating = A(layers[f"mlp{suffix}"]["gating_einsum"])  # [L, 2, D, F]
        linear = A(layers[f"mlp{suffix}"]["linear"])  # [L, F, D]
        n, heads, d, hd = q.shape
        for i in range(n):
            p = f"{prefix}layers.{i}."
            out[p + "self_attn.q_proj.weight"] = q[i].transpose(0, 2, 1).reshape(heads * hd, d)
            out[p + "self_attn.k_proj.weight"] = kv[i, 0, 0].T
            out[p + "self_attn.v_proj.weight"] = kv[i, 1, 0].T
            out[p + "self_attn.o_proj.weight"] = o[i].reshape(heads * hd, d).T
            out[p + "mlp.gate_proj.weight"] = gating[i, 0].T
            out[p + "mlp.up_proj.weight"] = gating[i, 1].T
            out[p + "mlp.down_proj.weight"] = linear[i].T
            for jax_name, torch_name in (
                ("pre_attention_norm", "input_layernorm"),
                ("pre_ffw_norm", "post_attention_layernorm"),
            ):
                node = layers[f"{jax_name}{suffix}"]
                if adarms:
                    out[p + f"{torch_name}.dense.weight"] = A(node["Dense_0"]["kernel"])[i].T
                    out[p + f"{torch_name}.dense.bias"] = A(node["Dense_0"]["bias"])[i]
                else:
                    out[p + f"{torch_name}.weight"] = A(node["scale"])[i]
        final = llm[f"final_norm{suffix}"]
        if adarms:
            out[f"{prefix}norm.dense.weight"] = A(final["Dense_0"]["kernel"]).T
            out[f"{prefix}norm.dense.bias"] = A(final["Dense_0"]["bias"])
        else:
            out[f"{prefix}norm.weight"] = A(final["scale"])
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        out[f"{name}.weight"] = A(tree[name]["kernel"]).T
        out[f"{name}.bias"] = A(tree[name]["bias"])
    return out


def build_model(checkpoint, config=None):
    """The JAX model with the checkpoint's parameters (fp32), and its config."""
    from openpi.models import pi0_config

    config = config or pi0_config.Pi0Config(pi05=True)
    state, _ = read_safetensors(checkpoint)
    params = torch_state_to_jax_params(state)
    model = config.load(params, remove_extra_params=False)
    return model, config


def make_observation(config, batch, seed, valid_tokens, *, from_inputs=None):
    """The synthetic batch of tools/hosts/openpi/dump_reference_openpi.py (same generator, same shapes), or the inputs saved by a
    PyTorch reference dump (`from_inputs`: its inputs.safetensors), as openpi's JAX Observation (images
    [B, H, W, 3])."""
    import jax.numpy as jnp
    import torch
    from openpi.models import model as _model

    if from_inputs is not None:
        t, _ = read_safetensors(from_inputs)
        images = {
            k: jnp.asarray(t[f"image_{i}"]).transpose(0, 2, 3, 1)
            for i, k in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"))
        }
        masks = {k: jnp.asarray(t[f"image_mask_{i}"]).astype(bool) for i, k in enumerate(images)}
        obs = _model.Observation(
            images=images,
            image_masks=masks,
            state=jnp.asarray(t["state"]),
            tokenized_prompt=jnp.asarray(t["lang_tokens"]).astype(jnp.int32),
            tokenized_prompt_mask=jnp.asarray(t["lang_masks"]).astype(bool),
        )
        return obs, jnp.asarray(t["actions"]), jnp.asarray(t["noise"]), jnp.asarray(t["time"])

    g = torch.Generator().manual_seed(seed)
    size = 224
    images, image_masks = {}, {}
    for key in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"):
        img = torch.randint(0, 256, (batch, 3, size, size), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0
        images[key] = jnp.asarray(img.numpy()).transpose(0, 2, 3, 1)
        image_masks[key] = jnp.ones((batch,), dtype=bool)
    tokens = torch.randint(1, 257152, (batch, config.max_token_len), generator=g)
    mask = torch.zeros(batch, config.max_token_len, dtype=torch.bool)
    for b in range(batch):
        mask[b, : max(16, valid_tokens - 17 * b)] = True
    tokens = tokens * mask
    state = torch.randn(batch, config.action_dim, generator=g)
    actions = torch.randn(batch, config.action_horizon, config.action_dim, generator=g)
    noise = torch.randn(batch, config.action_horizon, config.action_dim, generator=g)
    beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
    torch.manual_seed(seed + 1)
    time = beta.sample((batch,)) * 0.999 + 0.001
    obs = _model.Observation(
        images=images,
        image_masks=image_masks,
        state=jnp.asarray(state.numpy()),
        tokenized_prompt=jnp.asarray(tokens.numpy().astype(np.int32)),
        tokenized_prompt_mask=jnp.asarray(mask.numpy()),
    )
    return obs, jnp.asarray(actions.numpy()), jnp.asarray(noise.numpy()), jnp.asarray(time.float().numpy())
