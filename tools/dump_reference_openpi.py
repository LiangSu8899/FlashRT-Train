"""Reference dump of the openpi PyTorch pi05 training step, for the native step's parity gates.

Runs one training step of openpi's `PI0Pytorch` (pi05 config, bfloat16 precision, eager attention, gradient
checkpointing on so every joint layer boundary can be captured) on deterministic synthetic inputs, then a second forward
with the updated weights, and writes what the gates compare against:

  inputs.safetensors          step-1 inputs as the model saw them after preprocessing: image_<c> [B,3,224,224] f32,
                              image_mask_<c>, lang_tokens i64 [B,L], lang_masks u8 [B,L], actions f32 [B,S,A],
                              noise f32 [B,S,A], time f32 [B]
  intermediates.safetensors   siglip.cam<c>.layer<l>.out, image_features.cam<c>, prefix_embs, prefix_pad_masks,
                              adarms_mod.<l>.{input,post}.<b> and adarms_mod.final.<b> (adaptive-norm dense outputs, f32),
                              suffix_embs.0, adarms_cond.0, attention_allowed, position_ids, joint.<l>.{prefix,suffix}_out,
                              action_out_in.0, action_out.0, losses_after_forward
  activation_grads.safetensors grad.<name> at the same boundaries
  grads-*.safetensors          every parameter gradient before clipping (grads.index.json maps name -> shard)
  params_step1-*.safetensors   every parameter after the first optimizer step (params_step1.index.json)
  adam_state_step1.safetensors exp_avg / exp_avg_sq for a representative subset
  inputs_step2.safetensors, losses_step2.safetensors   the second step's inputs and per-element loss
  meta.json                    norms, clip coefficient, lr, losses, parameter dtypes, config

Usage (inside an environment with openpi's PyTorch dependencies):
  python tools/dump_reference_openpi.py --checkpoint /path/to/model.safetensors --out /path/to/ref --batch 1 [--seed 1234]

The checkpoint is the public pi05 base checkpoint in the host-wrapper naming (keys start with "model."); the names are
mapped onto openpi's module tree and the values cast to each parameter's dtype exactly as `load_state_dict` does.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# ---- configuration --------------------------------------------------------------------------------------------------
ADAM_SUBSET = (
    "action_out_proj.weight",
    "time_mlp_out.weight",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.17.mlp.down_proj.weight",
    "paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense.weight",
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="model.safetensors of the public pi05 base checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160, help="valid prompt tokens of sample 0 (sample b has 17 fewer)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--perturb-seed", type=int, default=0,
                    help="nonzero: the one-code perturbation of the native tests on the host's step-1 forward (see Perturb). "
                         "The dump is then a host one-code draw for tools/sigma_assess.py, not a reference")
    ap.add_argument("--freeze", default="",
                    help="comma-separated name fragments: parameters containing one get requires_grad=False "
                    "(LeRobot's freeze_vision_encoder = 'vision_tower', train_expert_only = 'paligemma.')")
    ap.add_argument("--lora", action="store_true",
                    help="PEFT LoRA over the action expert's q/v projections and the action/time projections (LeRobot's "
                    "default targets), every base parameter frozen; the initial adapter is saved under <out>/adapter")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=8)
    ap.add_argument("--duplicate-batch", action="store_true",
                    help="run the batch twice over (every sample duplicated): in exact arithmetic the mean loss and every parameter "
                         "gradient equal the undoubled run's, so the difference between the two dumps is the host's own "
                         "accumulation-order noise (another GEMM shape, another kernel), the yardstick test_backward_reference "
                         "takes as its third argument")
    ap.add_argument("--no-gradient-checkpointing", action="store_true",
                    help="the host's other form: gradient_checkpointing_disable() after the launcher's enable "
                         "(the joint layers stay checkpointed, see build_model); in exact arithmetic the step is the "
                         "same, so the dump of this form against the default one is a bitwise check of the recompute")
    return ap.parse_args()


def engine_name(name):
    """A parameter's name as the engine stores it: PEFT's wrapper segments removed ("<linear>.base_layer.weight" is the
    linear's weight, "<linear>.lora_A.default.weight" its first factor)."""
    name = name.replace(".base_layer.", ".")
    return name.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")


def named_parameters(model):
    return [(engine_name(n), p) for n, p in model.named_parameters()]


def cpu(t):
    return t.detach().to("cpu").contiguous()


def save_sharded(out: pathlib.Path, prefix: str, named, shard_bytes=1 << 30):
    shard, size, idx, index = {}, 0, 0, {}
    for name, tensor in named:
        value = cpu(tensor)
        shard[name] = value
        size += value.numel() * value.element_size()
        index[name] = f"{prefix}-{idx:03d}.safetensors"
        if size >= shard_bytes:
            save_file(shard, str(out / f"{prefix}-{idx:03d}.safetensors"))
            shard, size, idx = {}, 0, idx + 1
    if shard:
        save_file(shard, str(out / f"{prefix}-{idx:03d}.safetensors"))
    (out / f"{prefix}.index.json").write_text(json.dumps(index, indent=1) + "\n")


# ---- model -----------------------------------------------------------------------------------------------------------
def build_model(device, gradient_checkpointing=True):
    """The model as scripts/train_pytorch.py builds it: the launcher calls gradient_checkpointing_enable() (the model
    has it), the trainer's form. gradient_checkpointing=False is the host with it disabled afterwards; the joint layers
    still go through torch.utils.checkpoint then (PaliGemmaWithExpertModel.forward forces it on for the action expert
    in training), so the capture below sees every joint layer in both forms."""
    from openpi.models import pi0_config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    config = pi0_config.Pi0Config(pi05=True)  # action_dim 32, horizon 50, max_token_len 200, dtype bfloat16
    model = PI0Pytorch(config)
    model.gradient_checkpointing_enable()
    if not gradient_checkpointing:
        model.gradient_checkpointing_disable()
    return model.to(device), config


def load_checkpoint(model, path):
    """Host-wrapper names ("model.<...>") -> openpi module names; values cast to the parameter dtype like load_state_dict."""
    state = {}
    with safe_open(path, "pt", device="cpu") as f:
        for key in f.keys():
            name = key[6:] if key.startswith("model.") else key
            state[name] = f.get_tensor(key)
    own = model.state_dict()
    # the embedding is tied to the language model head: a checkpoint may store either name
    for a, b in (("paligemma_with_expert.paligemma.lm_head.weight", "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"),):
        if a in own and a not in state and b in state:
            state[a] = state[b]
        if b in own and b not in state and a in state:
            state[b] = state[a]
    missing, unexpected = model.load_state_dict(state, strict=False)
    return missing, unexpected


# ---- synthetic inputs -------------------------------------------------------------------------------------------------
def make_observation(config, batch, seed, valid_tokens, device):
    from openpi.models import model as _model

    g = torch.Generator().manual_seed(seed)
    size = config.image_resolution if hasattr(config, "image_resolution") else 224
    images, image_masks = {}, {}
    for i, key in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")):
        # [B, C, H, W] in [-1, 1], like the normalized observation openpi's data pipeline produces
        img = torch.randint(0, 256, (batch, 3, size, size), dtype=torch.uint8, generator=g).float() / 255.0 * 2.0 - 1.0
        images[key] = img.to(device)
        image_masks[key] = torch.ones(batch, dtype=torch.bool, device=device)
    tokens = torch.randint(1, 257152, (batch, config.max_token_len), generator=g)
    mask = torch.zeros(batch, config.max_token_len, dtype=torch.bool)
    for b in range(batch):
        mask[b, : max(16, valid_tokens - 17 * b)] = True
    tokens = tokens * mask
    state = torch.randn(batch, config.action_dim, generator=g)
    actions = torch.randn(batch, config.action_horizon, config.action_dim, generator=g)
    noise = torch.randn(batch, config.action_horizon, config.action_dim, generator=g)
    # the host's time draw: Beta(1.5, 1) * 0.999 + 0.001
    beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
    torch.manual_seed(seed + 1)
    time = beta.sample((batch,)) * 0.999 + 0.001
    obs = _model.Observation(
        images=images,
        image_masks=image_masks,
        state=state.to(device),
        tokenized_prompt=tokens.to(device),
        tokenized_prompt_mask=mask.to(device),
    )
    return obs, actions.to(device), noise.to(device), time.to(torch.float32).to(device)


# ---- capture ---------------------------------------------------------------------------------------------------------
class Perturb:
    """The one-code perturbation of the native tests (tests/native/test_m2_backward.cpp), applied to the host's forward:
    one bf16 code (magnitude up or down, a fair coin) on every nonzero element of the SigLIP layer-0 input, of the valid
    prefix tokens and of the suffix, and one code per channel (the same direction for every token) on every joint
    layer's outputs. A run with it is the reference implementation one code away from itself: what it does against the
    unperturbed reference is the control tools/sigma_assess.py reads an engine against.

    The perturbation stays on through the backward and repeats itself exactly when gradient checkpointing recomputes a
    perturbed site: the channel signs are drawn once per (stream, layer), the element draws once per site and input
    (keyed by the input's bytes, which a recompute reproduces). Without that, a checkpointed region's recompute would
    run unperturbed and the backward would see other activations than the forward did."""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)
        self.signs = {}
        self.draws = {}
        self.on = False

    @staticmethod
    def _nudge(t, up, valid=None):
        bits = t.detach().to(torch.bfloat16).contiguous().view(torch.int16)  # the bf16 codes the joint layers see
        ok = ((bits & 0x7FFF) != 0) & ((bits & 0x7F80) != 0x7F80)
        if valid is not None:
            ok = ok & valid
        step = torch.where(up.to(bits.device), 1, -1).to(torch.int16)
        new = torch.where(ok, bits + step, bits).view(torch.bfloat16)
        return t + (new.to(t.dtype) - t.detach())  # exactly `new`; the gradient passes through unchanged

    def elements(self, t, valid=None, site=None):
        if not self.on:
            return t
        if site is None:  # a site outside every checkpointed region: drawn once per call
            return self._nudge(t, torch.rand(t.shape, generator=self.g) < 0.5, valid)
        raw = t.detach().contiguous().view(torch.uint8)
        key = (site, tuple(t.shape), hash(raw.cpu().numpy().tobytes()))
        if key not in self.draws:
            self.draws[key] = torch.rand(t.shape, generator=self.g) < 0.5
        return self._nudge(t, self.draws[key], valid)

    def channels(self, t, key):
        if not self.on:
            return t
        if key not in self.signs:
            self.signs[key] = torch.rand(t.shape[-1], generator=self.g) < 0.5
        return self._nudge(t, self.signs[key].expand(t.shape))


class Capture:
    def __init__(self, out: pathlib.Path):
        self.out = out
        self.perturb = None  # a Perturb: the host's own one-code run (--perturb-seed)
        self.inputs, self.inter, self.act_grads, self.meta = {}, {}, {}, {}
        self.active = False
        self.counters = {"image": 0, "siglip": 0, "suffix": 0, "action_out": 0}
        self.handles = []

    def watch(self, tensor, name):
        if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
            def hook(grad, name=name):
                if name not in self.act_grads:
                    self.act_grads[name] = cpu(grad)
            tensor.register_hook(hook)

    def install(self, model):
        import openpi.models_pytorch.gemma_pytorch as gp
        import openpi.models_pytorch.pi0_pytorch as pp

        cap = self
        orig_checkpoint = torch.utils.checkpoint.checkpoint

        def checkpoint_wrapper(function, *args, **kwargs):
            output = orig_checkpoint(function, *args, **kwargs)
            if cap.perturb is not None and cap.perturb.on and getattr(function, "__name__", "") == "compute_layer_complete":
                layer = int(args[0])
                output = (cap.perturb.channels(output[0], ("prefix", layer)), cap.perturb.channels(output[1], ("suffix", layer))) + tuple(output[2:])
            if cap.active and getattr(function, "__name__", "") == "compute_layer_complete":
                layer = int(args[0])
                cap.inter[f"joint.{layer}.prefix_out"] = cpu(output[0])
                cap.inter[f"joint.{layer}.suffix_out"] = cpu(output[1])
                cap.watch(output[0], f"grad.joint.{layer}.prefix_out")
                cap.watch(output[1], f"grad.joint.{layer}.suffix_out")
            return output

        torch.utils.checkpoint.checkpoint = checkpoint_wrapper

        # SigLIP encoder layers: forward hooks (module outputs)
        tower = model.paligemma_with_expert.paligemma.model.vision_tower
        for layer_idx, layer in enumerate(tower.vision_model.encoder.layers):
            def siglip_hook(module, inputs, output, layer_idx=layer_idx):
                if cap.active:
                    hidden = output[0] if isinstance(output, tuple) else output
                    cam = cap.counters["siglip"] // len(tower.vision_model.encoder.layers)
                    cap.counters["siglip"] += 1
                    cap.inter[f"siglip.cam{cam}.layer{layer_idx}.out"] = cpu(hidden)
            self.handles.append(layer.register_forward_hook(siglip_hook))

        def patch_hook(module, inputs, output):  # SigLIP layer-0 input: patch + position embeddings (recomputed)
            return cap.perturb.elements(output, site="siglip_embeddings") if cap.perturb is not None else None

        self.handles.append(tower.vision_model.embeddings.register_forward_hook(patch_hook))

        orig_embed_image = gp.PaliGemmaWithExpertModel.embed_image

        def embed_image_capture(self_, image):
            if cap.active:
                c = cap.counters["image"]
                cap.inputs[f"image_{c}"] = cpu(image)
            output = orig_embed_image(self_, image)
            if cap.active:
                c = cap.counters["image"]
                cap.counters["image"] += 1
                cap.inter[f"image_features.cam{c}"] = cpu(output)
                cap.watch(output, f"grad.image_features.cam{c}")
            return output

        gp.PaliGemmaWithExpertModel.embed_image = embed_image_capture

        orig_embed_prefix = pp.PI0Pytorch.embed_prefix

        def embed_prefix_capture(self_, images, img_masks, lang_tokens, lang_masks):
            embs, pad_masks, att_masks = orig_embed_prefix(self_, images, img_masks, lang_tokens, lang_masks)
            if cap.perturb is not None:
                embs = cap.perturb.elements(embs, pad_masks.bool().unsqueeze(-1))
            if cap.active:
                for i, m in enumerate(img_masks):
                    cap.inputs[f"image_mask_{i}"] = cpu(m).to(torch.uint8)
                cap.inputs["lang_tokens"] = cpu(lang_tokens).to(torch.int64)
                cap.inputs["lang_masks"] = cpu(lang_masks).to(torch.uint8)
                cap.inter["prefix_embs"] = cpu(embs)
                cap.inter["prefix_pad_masks"] = cpu(pad_masks).to(torch.uint8)
                cap.watch(embs, "grad.prefix_embs")
            return embs, pad_masks, att_masks

        pp.PI0Pytorch.embed_prefix = embed_prefix_capture

        orig_embed_suffix = pp.PI0Pytorch.embed_suffix

        def embed_suffix_capture(self_, state, noisy_actions, timestep):
            embs, pad_masks, att_masks, cond = orig_embed_suffix(self_, state, noisy_actions, timestep)
            if cap.perturb is not None:
                embs = cap.perturb.elements(embs)
            if cap.active:
                b = cap.counters["suffix"]
                cap.counters["suffix"] += 1
                cap.inter[f"suffix_embs.{b}"] = cpu(embs)
                cap.inter[f"adarms_cond.{b}"] = cpu(cond)
                cap.watch(embs, f"grad.suffix_embs.{b}")
                cap.watch(cond, f"grad.adarms_cond.{b}")
            return embs, pad_masks, att_masks, cond

        pp.PI0Pytorch.embed_suffix = embed_suffix_capture

        orig_pwe_forward = gp.PaliGemmaWithExpertModel.forward

        def pwe_forward_capture(self_, *args, **kwargs):
            if cap.active:
                mask = kwargs.get("attention_mask")
                if mask is not None:
                    cap.inter["attention_allowed"] = cpu(mask > -1.0).to(torch.uint8)
                if kwargs.get("position_ids") is not None:
                    cap.inter["position_ids"] = cpu(kwargs["position_ids"]).to(torch.int64)
            return orig_pwe_forward(self_, *args, **kwargs)

        gp.PaliGemmaWithExpertModel.forward = pwe_forward_capture

        def action_out_hook(module, inputs, output):
            if cap.active:
                b = cap.counters["action_out"]
                cap.counters["action_out"] += 1
                cap.inter[f"action_out_in.{b}"] = cpu(inputs[0])
                cap.inter[f"action_out.{b}"] = cpu(output)
                cap.watch(inputs[0], f"grad.action_out_in.{b}")

        self.handles.append(model.action_out_proj.register_forward_hook(action_out_hook))

        # The action expert's adaptive-norm dense layers: modulation = dense(cond), f32 [B, 3 * dim], per layer and for
        # the final norm; captured with their gradients to localize differences on the condition path.
        expert = model.paligemma_with_expert.gemma_expert.model

        def dense_hook(which):
            def hook(module, inputs, output):
                if cap.active:
                    key = f"adarms_mod.{which}"
                    b = cap.counters.get(key, 0)
                    cap.counters[key] = b + 1
                    cap.inter[f"{key}.{b}"] = cpu(output)
                    cap.watch(output, f"grad.{key}.{b}")
            return hook

        for layer_idx, layer in enumerate(expert.layers):
            self.handles.append(layer.input_layernorm.dense.register_forward_hook(dense_hook(f"{layer_idx}.input")))
            self.handles.append(layer.post_attention_layernorm.dense.register_forward_hook(dense_hook(f"{layer_idx}.post")))
        self.handles.append(expert.norm.dense.register_forward_hook(dense_hook("final")))


# ---- main ------------------------------------------------------------------------------------------------------------
def main():
    args = parse()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, config = build_model(device, gradient_checkpointing=not args.no_gradient_checkpointing)
    missing, unexpected = load_checkpoint(model, args.checkpoint)
    model.train()
    # The reference is the host's arithmetic in true fp32: the model constructor selects TF32 for f32 matmuls (the
    # training script also enables it for cuDNN), a 2^-11-relative approximation that a native step reproduces only as
    # noise. Switched off after construction so the f32 layers (patch embedding, action and time projections, adaptive
    # norm dense layers) are exact; the engine's profile for this host is documented against this setting.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32
    cap = Capture(out)
    # partial-parameter forms: the host's requires_grad=False sets, or a PEFT LoRA adapter over a frozen base
    adam_subset = list(ADAM_SUBSET)
    if args.freeze:
        fragments = [f for f in args.freeze.split(",") if f]
        for name, p in model.named_parameters():
            if any(f in name for f in fragments):
                p.requires_grad_(False)
        cap.meta["frozen"] = fragments
    if args.lora:
        from peft import LoraConfig, get_peft_model

        targets = (r"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj"
                   r"|(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))")
        lora_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules=targets,
                                 bias="none", init_lora_weights=True)
        for p in model.parameters():
            p.requires_grad_(False)
        # the factors' initialization draws from the global generator: the same adapter for every dump of a seed
        torch.manual_seed(args.seed)
        peft_model = get_peft_model(model, lora_config)  # replaces the target linears inside `model` with LoRA layers
        peft_model.save_pretrained(str(out / "adapter"))  # the initial factors (A kaiming-uniform, B zero), for the engine
        cap.meta["adapter"] = "adapter"
        cap.meta["lora"] = {"r": args.lora_r, "lora_alpha": args.lora_alpha, "scaling": args.lora_alpha / args.lora_r,
                            "target_modules": targets, "peft_version": __import__("peft").__version__,
                            "layers": sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))}
        adam_subset += [".lora_A.weight", ".lora_B.weight"]
    cap.install(model)
    cap.meta["checkpoint_missing_keys"] = list(missing)
    cap.meta["checkpoint_unexpected_keys"] = list(unexpected)
    cap.meta["param_dtypes"] = {n: str(p.dtype).replace("torch.", "") for n, p in named_parameters(model)}
    cap.meta["trainable"] = {"params": sum(1 for _, p in model.named_parameters() if p.requires_grad),
                             "elements": sum(p.numel() for _, p in model.named_parameters() if p.requires_grad)}
    cap.meta["gradient_checkpointing"] = not args.no_gradient_checkpointing
    cap.meta["device"] = {"name": torch.cuda.get_device_name(device),
                          "capability": list(torch.cuda.get_device_capability(device)),
                          "torch": torch.__version__, "cuda": torch.version.cuda}
    cap.meta["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    cap.meta["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    cap.meta["config"] = {
        "action_dim": config.action_dim, "action_horizon": config.action_horizon, "max_token_len": config.max_token_len,
        "dtype": config.dtype, "pi05": config.pi05,
    }

    # The host's schedule: linear warmup over 1000 steps from peak_lr / (warmup_steps + 1) (openpi's PyTorch and JAX
    # trainers agree on this start), cosine decay to 2.5e-6 at 30000. Step 1 of a run uses the step-0 value.
    peak_lr, warmup_steps = 2.5e-5, 1000
    lr_step0 = peak_lr / (warmup_steps + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_step0, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    cap.meta["lr_schedule"] = {"peak_lr": peak_lr, "warmup_steps": warmup_steps, "decay_steps": 30000, "end_lr": 2.5e-6}
    cap.meta["optimizer_defaults"] = {k: v for k, v in optimizer.defaults.items() if isinstance(v, (int, float, bool, tuple))}

    # ---- step 1: forward with capture, backward, grads, clip, optimizer step
    obs, actions, noise, time = make_observation(config, args.batch, args.seed, args.valid_tokens, device)
    if args.duplicate_batch:
        from openpi.models import model as _model

        dup = lambda t: torch.cat([t, t], dim=0)
        obs = _model.Observation(
            images={k: dup(v) for k, v in obs.images.items()},
            image_masks={k: dup(v) for k, v in obs.image_masks.items()},
            state=dup(obs.state),
            tokenized_prompt=dup(obs.tokenized_prompt),
            tokenized_prompt_mask=dup(obs.tokenized_prompt_mask),
        )
        actions, noise, time = dup(actions), dup(noise), dup(time)
        cap.meta["duplicate_batch"] = True
    cap.active = True
    if args.perturb_seed:
        cap.perturb = Perturb(args.perturb_seed)
        cap.perturb.on = True
        cap.meta["perturb_seed"] = args.perturb_seed
    losses = model(obs, actions, noise=noise, time=time)
    cap.active = False
    cap.inputs.update(actions=cpu(actions), noise=cpu(noise), time=cpu(time), state=cpu(obs.state))
    cap.inter["losses_after_forward"] = cpu(losses.float())
    save_file(cap.inputs, str(out / "inputs.safetensors"))
    save_file(cap.inter, str(out / "intermediates.safetensors"))

    loss = losses.mean()
    loss.backward()  # checkpointed regions recompute here, with the same perturbation as the forward
    if cap.perturb is not None:
        cap.perturb.on = False
    for h in cap.handles:
        h.remove()
    save_file(cap.act_grads, str(out / "activation_grads.safetensors"))
    cap.meta["activation_grads"] = sorted(cap.act_grads)
    named = [(n, p.grad) for n, p in named_parameters(model) if p.grad is not None]
    cap.meta["params_total"] = sum(1 for _ in model.named_parameters())
    cap.meta["params_with_grad"] = len(named)
    cap.meta["params_without_grad"] = [n for n, p in named_parameters(model) if p.grad is None]
    cap.meta["grad_total_norm_fp64"] = float(torch.stack([g.double().norm() for _, g in named]).norm())
    save_sharded(out, "grads", named)
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    cap.meta["grad_total_norm_torch"] = float(total)
    cap.meta["grad_total_norm_torch_dtype"] = str(total.dtype)
    cap.meta["lr_step0"] = float(optimizer.param_groups[0]["lr"])
    cap.meta["losses_after_forward_mean"] = float(loss)
    optimizer.step()
    save_sharded(out, "params_step1", named_parameters(model))
    states = {}
    for name, p in named_parameters(model):
        if any(name.endswith(s) for s in adam_subset) and p in optimizer.state:
            st = optimizer.state[p]
            states[f"{name}.exp_avg"] = cpu(st["exp_avg"])
            states[f"{name}.exp_avg_sq"] = cpu(st["exp_avg_sq"])
            cap.meta.setdefault("adam_step", float(st["step"]))
    save_file(states, str(out / "adam_state_step1.safetensors"))
    optimizer.zero_grad(set_to_none=True)

    # ---- step 2: a new sample and new noise through the updated weights (what the optimizer gate re-runs)
    obs2, actions2, noise2, time2 = make_observation(config, args.batch, args.seed + 1, args.valid_tokens, device)
    cap.counters = {k: 0 for k in cap.counters}
    inputs2 = {}
    cap.inputs = inputs2
    cap.active = True  # embed hooks fill inputs2 (image_<c>, masks, tokens); intermediates are overwritten and discarded
    inter_backup = cap.inter
    cap.inter = {}
    with torch.no_grad():
        losses2 = model(obs2, actions2, noise=noise2, time=time2)
    cap.active = False
    cap.inter = inter_backup
    inputs2.update(actions=cpu(actions2), noise=cpu(noise2), time=cpu(time2), state=cpu(obs2.state))
    save_file(inputs2, str(out / "inputs_step2.safetensors"))
    save_file({"losses_after_forward": cpu(losses2.float())}, str(out / "losses_step2.safetensors"))
    cap.meta["losses_after_forward_step2_mean"] = float(losses2.float().mean())
    cap.meta["bench_losses"] = [float(loss), float(losses2.float().mean())]
    cap.meta["seed"] = args.seed
    cap.meta["batch_size"] = args.batch
    (out / "meta.json").write_text(json.dumps(cap.meta, indent=2) + "\n")
    print("REFERENCE_DONE", out, "loss", float(loss), "loss2", float(losses2.float().mean()), "missing", len(missing), "unexpected", len(unexpected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
