"""The form read from openpi's launcher configuration, against stand-in configurations (CPU, no openpi)."""

import types

import numpy as np
import pytest

from flashrt_train import batches
from flashrt_train.hosts.openpi import form


class AdamW:
    b1, b2, eps, weight_decay, clip_gradient_norm = 0.9, 0.95, 1e-8, 1e-10, 1.0


class CosineDecaySchedule:
    warmup_steps, peak_lr, decay_steps, decay_lr = 1_000, 2.5e-5, 30_000, 2.5e-6


class Nothing:
    pass


def config(**changes):
    model = types.SimpleNamespace(pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m", max_token_len=200,
                                  action_horizon=50, action_dim=32)
    c = types.SimpleNamespace(model=model, pytorch_training_precision="bfloat16", optimizer=AdamW(), lr_schedule=CosineDecaySchedule(),
                              batch_size=32, ema_decay=None, freeze_filter=Nothing())
    for name, value in changes.items():
        target = model if hasattr(model, name) else c
        setattr(target, name, value)
    return c


def test_the_launchers_default_form():
    f = form.read(config())
    assert (f.profile, f.adamw, f.text_tokens, f.suffix_len, f.action_dim) == ("openpi_bf16", "foreach", 200, 50, 32)
    assert (f.beta1, f.beta2, f.eps, f.weight_decay, f.max_grad_norm) == (0.9, 0.95, 1e-8, 1e-10, 1.0)
    assert (f.batch_per_device, f.world) == (32, 1)
    f.verify(**f.trainer_kwargs())


def test_the_batch_is_dealt_among_the_ranks():
    f = form.read(config(), world_size=4)
    assert (f.batch_per_device, f.world) == (8, 4) and any("DistributedDataParallel" in n for n in f.notes)
    with pytest.raises(form.FormError, match="divide"):
        form.read(config(batch_size=30), world_size=4)


@pytest.mark.parametrize("change, match", [({"pytorch_training_precision": "float32"}, "bfloat16"), ({"pi05": False}, "pi0.5"),
                                           ({"paligemma_variant": "gemma_2b_lora"}, "contract"), ({"optimizer": Nothing()}, "AdamW"),
                                           ({"lr_schedule": Nothing()}, "CosineDecaySchedule")])
def test_a_form_without_a_profile_is_refused(change, match):
    with pytest.raises(form.FormError, match=match):
        form.read(config(**change))


def test_eight_ranks_turn_tf32_on_and_are_refused():
    with pytest.raises(form.FormError, match="TF32"):
        form.read(config(), world_size=8)


def test_settings_the_launcher_does_not_read_are_noted():
    f = form.read(config(ema_decay=0.99, freeze_filter=types.SimpleNamespace()))
    assert any("EMA" in n for n in f.notes) and any("freeze_filter" in n for n in f.notes)


def test_the_schedule_is_the_launchers_own():
    f = form.read(config())
    warmup, peak, decay, end = 1_000, 2.5e-5, 30_000, 2.5e-6

    def lr_schedule(step):  # scripts/train_pytorch.py, as written there
        if step < warmup:
            init_lr = peak / (warmup + 1)
            return init_lr + (peak - init_lr) * step / warmup
        progress = min(1.0, (step - warmup) / max(1, decay - warmup))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end + (peak - end) * cos

    for step in (0, 1, 500, 999, 1_000, 1_001, 15_000, 29_999, 30_000, 40_000):
        assert f.lr(step) == lr_schedule(step)
    assert f.lr(0) == peak / 1_001 and f.lr(30_000) == end and f.lr(1_000) == peak
    # the runtime's "openpi" form (apps/train_pi05 --schedule openpi) is the same schedule, to rounding
    for step in (0, 1, 500, 999, 1_000, 1_001, 15_000, 29_999, 30_000, 40_000):
        runtime = batches.lr_at(step, lr=peak, warmup_steps=warmup, decay_steps=decay, decay_lr=end, form="openpi")
        assert runtime == pytest.approx(f.lr(step), rel=1e-15)


def test_verify_holds_every_fixed_argument():
    f = form.read(config())
    kwargs = f.trainer_kwargs()
    with pytest.raises(form.FormError, match="max_grad_norm is 0.5"):
        f.verify(**{**kwargs, "max_grad_norm": 0.5})
    with pytest.raises(form.FormError, match="adamw is not given"):
        f.verify(**{k: v for k, v in kwargs.items() if k != "adamw"})
    with pytest.raises(form.FormError, match="frozen"):
        f.verify(**kwargs, frozen=["paligemma."])
    f.verify(**kwargs, device=1, arena_bytes=1 << 30)  # what the form does not fix is the caller's


SOURCE = '''
    def train_loop(config):
        x = 1

        def lr_schedule(step: int):
            if step < warmup_steps:
                # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
                init_lr = peak_lr / (warmup_steps + 1)
                return init_lr + (peak_lr - init_lr) * step / warmup_steps
            # cosine decay
            progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
            cos = 0.5 * (1 + np.cos(np.pi * progress))
            return end_lr + (peak_lr - end_lr) * cos

        model.train()
'''


def test_a_changed_upstream_function_is_caught():
    assert form.fingerprint(SOURCE, "lr_schedule") == form.FINGERPRINTS["lr_schedule"]
    form.check_source(launcher_source=SOURCE)
    with pytest.raises(form.FormError, match="lr_schedule changed upstream"):
        form.check_source(launcher_source=SOURCE.replace("max(1, decay_steps - warmup_steps)", "decay_steps"))
    with pytest.raises(form.FormError, match="no lr_schedule"):
        form.fingerprint("def other():\n    pass\n", "lr_schedule")
