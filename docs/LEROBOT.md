# Use FlashRT-Train inside a LeRobot π0.5 loop

This is a single-GPU integration example for a fresh full-policy run from a public-format π0.5 safetensors checkpoint. LeRobot still reads and augments demonstrations, normalizes actions with the dataset statistics, prepares prompts and determines the learning rate. FlashRT-Train owns the trainable parameters, gradients and AdamW state. [Example helper](../examples/lerobot_pi05_step.py) · [LeRobot training loop at the benchmark revision](https://github.com/huggingface/lerobot/blob/3f797de/src/lerobot/scripts/lerobot_train.py) · [LeRobot policy at that revision](https://github.com/huggingface/lerobot/blob/3f797de/src/lerobot/policies/pi05/modeling_pi05.py)

### 1. Build and expose the helper

Run the [native build instructions](USAGE.md#1-build) in your LeRobot π0.5 environment. From the FlashRT-Train checkout, run the following before starting your launcher. This makes the example importable by your existing training script.

```bash
python -m pip install -e .
export FRT_TRAIN_LIB="$PWD/build/libflashrt_train.so"
export PYTHONPATH="$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
export CKPT="/absolute/path/to/your/pi05/model.safetensors"
```

The example follows LeRobot revision `3f797de` with BF16, one GPU, one AdamW parameter group, one frame per camera, 224 × 224 inputs and ordinary flow matching. Use one batch per update, the default scalar loss, and EMA disabled. RTC training, weighted samples, partial-parameter recipes and distributed accumulation require their corresponding native settings and loss or update handling. LeRobot’s BF16 configuration retains an FP32 vision tower; this example selects the engine’s `openpi_bf16` precision profile. Native gradient equivalence has been assessed against openpi. An end-to-end parity run of this LeRobot helper is still pending. [Precision comparison](BENCHMARKS.md#54-reading-the-comparison)

### 2. Replace the update block

In `lerobot_train.py`, initialize the engine after the policy and optimizer are prepared. Use the same initial weight file as the LeRobot policy. The example uses the host’s configured AdamW betas, epsilon, weight decay and clipping threshold. Leave both the native and host model resident for this example.

```python
import os
from lerobot_pi05_step import open_trainer, native_step, export_policy, learning_rate_at

host_policy = accelerator.unwrap_model(policy)
engine = open_trainer(host_policy, os.environ["CKPT"], optimizer, cfg.optimizer.grad_clip_norm)
```

In the existing loop, keep the dataloader, augmentations and the call to `_preprocess_dataset_batch`. Replace the full call to `update_policy(...)` immediately after preprocessing with the following. For the default π0.5 cosine schedule, LeRobot constructs a PyTorch `LambdaLR`. Evaluate the host’s existing schedule at the current zero-based update index, including after resume. Keep the launcher's existing step counter.

```python
lr = learning_rate_at(optimizer, lr_scheduler, step)
result = native_step(engine, host_policy, batch, lr)
train_tracker.loss = result.loss_mean
train_tracker.grad_norm = result.grad_total_norm
train_tracker.lr = lr
```

The single native call runs forward, backward, clipping and AdamW. Remove the host backward, clipping, optimizer step and scheduler tick for this path. If you use another scheduler, supply its learning rate for the same update. Retain your logging and timing around this block.

The helper calls the policy’s own image preparation, action padding, noise sampler and time sampler. It passes the real camera and language masks and weights the loss only over the configured action coordinates, as LeRobot does after truncating padded dimensions.

### 3. Evaluate, save and resume the trained weights

Before the launcher's evaluation or LeRobot model export, copy the current native weights back into its policy. Keep the host’s normal preprocessor, postprocessor and config export alongside the model.

```python
export_policy(engine, host_policy)
host_policy.save_pretrained(export_dir)
```

For a **training resume**, save the native optimizer state as well. At a save boundary, after incrementing the host step counter, add:

```python
from flashrt_train.train_state import save_training_state, load_training_state

save_training_state(engine, str(native_state_dir), extra={"next_step": step})
```

When restarting, construct the same engine and call `load_training_state(engine, str(native_state_dir))` before the next batch. Restore the host’s step, sampler position and random states from the matching save boundary. A vanilla LeRobot optimizer checkpoint contains the host optimizer’s state; this integration updates the native one. Custom EMA or evaluation hooks that read the host policy also need a weight handoff at their own boundary.

### Check the first real batch

Hold one preprocessed batch, the noise draw, time and learning rate fixed. Check the camera order, token mask and active action coordinates, then compare the loss, gradient norm and selected weight deltas with the original host. Verify that an exported policy and a resumed native run contain the updated weights before starting a long run. [Host integration checks](HOSTS.md) · [Equivalence criteria](EQUIVALENCE.md)
