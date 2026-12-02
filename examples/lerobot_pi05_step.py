"""Connect a single-GPU LeRobot PI05Policy loop to the native flow-matching step.

See docs/LEROBOT.md for the supported recipe and checkpoint ownership.
"""

import torch
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from flashrt_train.native import Trainer


def learning_rate_at(optimizer, lr_scheduler, step):
    """Read the launcher's single-group π0.5 LambdaLR at this optimizer update."""
    schedule = getattr(lr_scheduler, "scheduler", lr_scheduler)
    if schedule is None:
        return optimizer.param_groups[0]["lr"]
    return schedule.base_lrs[0] * schedule.lr_lambdas[0](step)


def open_trainer(policy, checkpoint_file, optimizer, grad_clip_norm):
    cfg = policy.config
    device = next(policy.parameters()).device
    if device.type != "cuda" or len(optimizer.param_groups) != 1:
        raise ValueError("This example uses one CUDA device and a single AdamW parameter group")
    if (cfg.train_expert_only or cfg.freeze_vision_encoder or cfg.rtc_training_max_delay
            or cfg.use_visual_memory or cfg.use_proprioceptive_memory or getattr(policy, "peft_config", None)):
        raise ValueError("This example uses full-policy training, single-frame images and ordinary flow matching")
    if cfg.max_action_dim != 32 or tuple(cfg.image_resolution) != (224, 224):
        raise ValueError("The native base pipeline expects 32 padded action coordinates and 224 × 224 images")
    group = optimizer.param_groups[0]
    return Trainer(
        str(checkpoint_file), device=device.index, profile="openpi_bf16", objective="flow_matching",
        adamw="foreach", beta1=group["betas"][0], beta2=group["betas"][1],
        eps=group["eps"], weight_decay=group["weight_decay"], max_grad_norm=max(0.0, grad_clip_norm),
        cameras=len(cfg.image_features), text_tokens=cfg.tokenizer_max_length, suffix_len=cfg.chunk_size,
    )


@torch.no_grad()
def native_step(engine, policy, batch, lr):
    """batch has already passed through the launcher's data and observation processors."""
    images, masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch).to(torch.float32).contiguous()
    noise = policy.model.sample_noise(actions.shape, actions.device).float().contiguous()
    time = policy.model.sample_time(actions.shape[0], actions.device)
    active = policy.config.output_features[ACTION].shape[0]
    if not 0 < active <= actions.shape[-1]:
        raise ValueError("Invalid number of action coordinates in the policy configuration")
    loss_mask = None
    if active < actions.shape[-1]:
        loss_mask = torch.zeros_like(actions)
        loss_mask[..., :active] = 1

    batch_size = actions.shape[0]
    images = [image.to(torch.bfloat16).contiguous() for image in images]
    tokens = batch[OBS_LANGUAGE_TOKENS].to(device=actions.device, dtype=torch.int64).contiguous()
    if (tuple(tokens.shape) != (batch_size, engine.text_tokens)
            or tuple(actions.shape[1:]) != (policy.config.chunk_size, 32)):
        raise ValueError("Batch token or action shape does not match the configured native trainer")
    token_mask = batch[OBS_LANGUAGE_ATTENTION_MASK].to(device="cpu", dtype=torch.uint8).numpy()
    image_mask = torch.stack(masks, dim=1).to(device="cpu", dtype=torch.uint8).numpy()
    times = time.detach().to(device="cpu", dtype=torch.float32).numpy()
    torch.cuda.current_stream(actions.device).synchronize()
    return engine.step(images, tokens, token_mask, actions, noise, lr=float(lr), actions_dtype="f32",
                       time=times, image_masks=image_mask, loss_mask=loss_mask)


@torch.no_grad()
def export_policy(engine, policy):
    """Refresh LeRobot weights for evaluation or save_pretrained, resolving both SigLIP naming layouts."""
    params = engine.params()
    mapping = []
    for name, tensor in policy.named_parameters(remove_duplicate=False):
        index = engine.param_index(name)
        if index < 0 and ".vision_tower." in name and ".vision_tower.vision_model." not in name:
            index = engine.param_index(name.replace(".vision_tower.", ".vision_tower.vision_model."))
        if index < 0 or tuple(params[index].shape) != tuple(tensor.shape):
            raise ValueError(f"No matching native weight for {name}")
        mapping.append((tensor, params[index]))

    for tensor, param in mapping:
        dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[param.dtype]
        value = torch.empty(param.shape, dtype=dtype, device=tensor.device)
        engine.read_param(param.index, value)
        tensor.copy_(value)
