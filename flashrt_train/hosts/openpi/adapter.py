"""openpi's PyTorch training step on the engine: the whole step, in the launcher's form.

The launcher's loop is

    losses = model(observation, actions); loss = losses.mean(); loss.backward()
    clip_grad_norm_(model.parameters(), max_norm); optim.step(); optim.zero_grad()

and `Step` replaces those lines with `loss, grad_norm = step(observation, actions, lr)`. Everything before the model's
own arithmetic stays the host's, run by the host's code on the host's tensors: the preprocessing with its
augmentation, and the draws of the noise and the time from the host's generator, in the host's order
(`PI0Pytorch.forward`; `form.check_source` fingerprints it). What reaches the engine is then what the host's model
would have computed on: the images in the model's dtype, the tokens and masks, the actions, the noise and the time.
`Step.inputs` returns exactly that, for the check that it is the host's (`tools/hosts/openpi/adapter_check.py`).

The trainer is built from the launcher's form (`form.read`) and verified against it; the host's model is not trained
and holds no gradients. Weights go back to the host's model, in the host's layout, with `Step.export`.
"""

from __future__ import annotations

import inspect

import torch

from flashrt_train import native

from . import form as _form


class Step:
    """`model`: the host's `PI0Pytorch` (its preprocessing and draws are used, not its weights); `checkpoint`: the
    safetensors file the run starts from; `config`: the launcher's `TrainConfig`."""

    def __init__(self, model, checkpoint: str, config, *, world_size: int = 1, device: int = 0, check_source: bool = True, **trainer_kwargs):
        self.model, self.form = model, _form.read(config, world_size=world_size)
        if check_source:
            _form.check_source(model_source=inspect.getsource(inspect.getmodule(type(model))))
        kwargs = {**self.form.trainer_kwargs(), **trainer_kwargs}
        self.form.verify(**kwargs)
        self.trainer = native.Trainer(checkpoint, device=device, **kwargs)
        self.step_count = 0

    def inputs(self, observation, actions) -> dict:
        """What the engine's step takes for this batch: the host's preprocessing, then its draws, in its order."""
        model = self.model
        images, image_masks, lang_tokens, lang_masks, _state = model._preprocess_observation(observation, train=True)  # noqa: SLF001
        noise = model.sample_noise(actions.shape, actions.device)
        time = model.sample_time(actions.shape[0], actions.device)
        return {"images": [image.to(torch.bfloat16).contiguous() for image in images],  # the cast the host's tower makes
                "image_masks": torch.stack(list(image_masks), dim=1).to(torch.uint8).cpu().numpy(),
                "lang_tokens": lang_tokens.to(torch.int64).contiguous(), "lang_masks": lang_masks.to(torch.uint8).cpu().numpy(),
                "actions": actions.to(torch.float32).contiguous(), "noise": noise.contiguous(), "time": time.cpu().numpy()}

    def __call__(self, observation, actions, lr: float | None = None):
        """One step at `lr` (default: the launcher's schedule at this step). Returns (loss, the gradient's norm before
        clipping), what the launcher logs."""
        x = self.inputs(observation, actions)
        lr = self.form.lr(self.step_count) if lr is None else lr
        r = self.trainer.step(x["images"], x["lang_tokens"], x["lang_masks"], x["actions"], x["noise"], lr=lr, actions_dtype="f32",
                              time=x["time"], image_masks=x["image_masks"])
        self.step_count += 1
        return r.loss_mean, r.grad_total_norm

    @torch.no_grad()
    def export(self, model=None) -> None:
        """The trainer's parameters into the host's model (default: the one given at construction), by name, in the
        model's dtypes: what the launcher's `save_checkpoint` then writes is the trained model."""
        model = self.model if model is None else model
        params = self.trainer.params()
        for name, tensor in model.state_dict().items():
            index = self.trainer.param_index(name)  # the checkpoint's aliases resolve: tied weights are stored once
            if index < 0:
                raise KeyError(f"the trainer has no parameter {name}")
            p = params[index]
            held = torch.empty(tensor.shape, dtype=torch.bfloat16 if p.dtype == "bf16" else torch.float32, device=tensor.device)
            self.trainer.read_param(p.index, held)
            tensor.copy_(held.to(tensor.dtype))
