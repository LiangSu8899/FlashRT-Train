# Usage

How to build the engine, run it against a host, run the equivalence tests and
time it. The commands are the ones the receipts in
[BENCHMARKS.md](BENCHMARKS.md) and [EQUIVALENCE.md](EQUIVALENCE.md) were made
with. Paths are relative to the repository root; `$CKPT` is
`model.safetensors` of the public π0.5 base checkpoint
(`lerobot/pi05_base`, fp32, safetensors), `$REF` a reference dump directory.

## 1. Build

Requirements: CUDA 12.x toolkit, CMake ≥ 3.24, a C++20 compiler, cuBLASLt and
NCCL (both ship with the toolkit / the CUDA packages), Python ≥ 3.10 with
`numpy` for the ctypes binding. The engine has no Python build dependency and
links no framework.

```bash
git clone https://github.com/LiangSu8899/FlashRT-Train.git
cd FlashRT-Train
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80   # 80: A100/A800; 90: H100/H800
cmake --build build -j 2                      # the library and every test / benchmark binary (-j 2 on shared machines)
export FRT_TRAIN_LIB=$PWD/build/libflashrt_train.so
pip install -e .                              # the `flashrt_train` package (ctypes binding only)
```

Build products: `build/libflashrt_train.so` (the C ABI,
[native/api/flashrt_train.h](../native/api/flashrt_train.h)) and the binaries
under `build/tests/`. `-DFRT_TRAIN_BUILD_TESTS=OFF` builds the library alone.

On `cuda_sm90`, `-DFRT_TRAIN_CUTLASS_DIR=<CUTLASS 3.x source tree>` (for example a `git clone --depth 1 --branch v4.4.2
https://github.com/NVIDIA/cutlass.git`) also builds the target's Hopper (wgmma) kernels under
`native/kernels/<family>/cuda_sm90/` and their comparison tests; they compute the same bits as the shared kernels, and
`FRT_TRAIN_VISION_ATTENTION_KERNEL=shared` selects the shared kernel at run time. Without it the target builds and runs
the shared kernels.

## 2. Hosts

The engine is tested against two public hosts of the same model, both from
[openpi](https://github.com/Physical-Intelligence/openpi): its PyTorch port
(`PI0Pytorch`) and its original JAX implementation. The host supplies the
reference: a *dump* of one training step (inputs, intermediate boundaries,
every parameter gradient, the parameters after one optimizer step, a second
forward) that the tests read. A third host, LeRobot's π0.5, is timed in each
of its training forms (§ 2.3); a reference dump from it is not written yet.

### 2.1 openpi PyTorch

An environment with openpi's PyTorch dependencies (`torch`, `transformers
4.53.2` with openpi's `transformers_replace` copied in, as openpi's README
describes) and openpi's `src/` on `PYTHONPATH`.

```bash
# the reference dump: forward, backward, clip, one AdamW step, a second forward (about 25 GB at batch 1)
python tools/dump_reference_openpi.py --checkpoint $CKPT --out $REF --batch 1 --seed 1234
# the host's own noise: the same step with the one-code perturbation (tools/sigma_assess.py reads these as the control)
python tools/dump_reference_openpi.py --checkpoint $CKPT --out ${REF}_hp1 --batch 1 --seed 1234 --perturb-seed 12345
# the host's second run of the same samples (the batch doubled): the yardstick of the scalar readings
python tools/dump_reference_openpi.py --checkpoint $CKPT --out ${REF}_dup --batch 1 --seed 1234 --duplicate-batch
```

The dump runs the host in its reference arithmetic (TF32 off after
construction, so the fp32 layers are exact); the host's production form for
timing is the one `scripts/train_pytorch.py` runs (TF32 on, gradient
checkpointing as configured, foreach AdamW).

### 2.2 openpi JAX

An environment with openpi's JAX dependencies (`jax[cuda12] 0.5.3`, `flax`,
`optax`, `augmax`) and openpi's `src/` on `PYTHONPATH`. The JAX model is built
from the same safetensors checkpoint: [tools/openpi_jax.py](../tools/openpi_jax.py)
inverts openpi's JAX→PyTorch conversion, so the two hosts start from identical
fp32 weights.

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/bench_host_openpi_jax.py --checkpoint $CKPT --batch 1 4 8   # step time (section 4)
```

(The fp32 train state is 43.5 GB and the jitted step donates it; XLA's
default 75% preallocation is not enough for batch 8 on an 80 GB device. The
first step at each batch size compiles, 70–100 s.)

The JAX reference dump writes the same layout as the PyTorch one, so the same
tests read it:

```bash
# the PyTorch dump's inputs, so both hosts and the engine see one batch (about 70 GB: fp32 gradients and masters)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/dump_reference_openpi_jax.py --checkpoint $CKPT --out $REF_JAX \
    --inputs $REF/inputs.safetensors
# the host's second run of the same samples (the batch doubled): the host pair the tests read scalars against
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python tools/dump_reference_openpi_jax.py --checkpoint $CKPT --out ${REF_JAX}_dup \
    --inputs $REF/inputs.safetensors --duplicate-batch
```

The dump re-expresses the forward with the model's own modules, checks the
loss against openpi's `compute_loss` (equal up to XLA's fusion choices; the
gap is recorded in `meta.json`), runs the f32 matmuls at `highest` precision
(the reference arithmetic; the host trains under XLA's default, TF32 on
Ampere, and at that setting its step is not bit-reproducible between
processes), and writes gradients and updated parameters under the PyTorch
host's names and in its dtypes (the JAX host holds fp32 parameters and casts
to bf16 at use; `master_step1` carries the fp32 values).
Its form against the engine's profiles is read in [BENCHMARKS.md](BENCHMARKS.md)
§ 4 and [EQUIVALENCE.md](EQUIVALENCE.md); the engine's frontend for JAX arrays
is the next item on the [roadmap](ROADMAP.md).

### 2.3 LeRobot

A checkout of [LeRobot](https://github.com/huggingface/lerobot) with its
`src/` on `PYTHONPATH` (its π0.5 policy needs transformers ≥ 5.4 and Python
≥ 3.12; `peft` for the LoRA form) and the PaliGemma tokenizer in the local
Hugging Face cache (`HF_HUB_OFFLINE=1` keeps it from reaching the hub). The
checkpoint is the LeRobot directory of `lerobot/pi05_base` (`config.json` +
`model.safetensors`); the tool loads it through `PI05Policy.from_pretrained`
and then places the tensors a current transformers names differently (the
SigLIP tower's prefix), reporting what is left so that no timing runs on
random weights:

```bash
export PYTHONPATH=<lerobot>/src HF_HUB_OFFLINE=1
python tools/bench_host_lerobot.py --checkpoint <lerobot pi05_base dir> --batch 1 4 8 --steps 6 --warmup 2                 # --policy.dtype=bfloat16
python tools/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --gradient-checkpointing                                 # + gradient checkpointing
python tools/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 --dtype float32 [--amp]                                   # the config default (TF32), use_amp
python tools/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --lora | --train-expert-only | --freeze-vision-encoder   # partial-parameter forms
python tools/bench_host_lerobot.py --checkpoint <dir> --batch 1 4 8 --compile                                                # compile_model, max-autotune
```

One step is `policy.forward` (the mean flow-matching loss), backward,
`clip_grad_norm_` at the policy's clip norm and the policy's AdamW preset, as
`lerobot_train.py` runs it on one device; the batch is the policy's own
preprocessor over synthetic observations of the checkpoint's features. The
results are in [BENCHMARKS.md](BENCHMARKS.md) § 5.

### 2.4 Partial-parameter forms: frozen parameters and LoRA

The hosts train subsets of the model: LeRobot's `freeze_vision_encoder`
(`requires_grad=False` on the SigLIP tower), `train_expert_only` (on all of
PaliGemma), and PEFT LoRA (low-rank pairs over the action expert's q/v
projections and the action and time projections, every base parameter
frozen). The engine takes the same forms:

- `frozen`: name fragments; a parameter whose name contains one is frozen.
  LeRobot's two sets are `vision_tower` and `paligemma.`. A frozen parameter
  gets no gradient and no optimizer state, and the backward leaves out every
  part only frozen parameters would need: a frozen tower is not walked (the
  projector's weight gradient is still formed); a frozen PaliGemma leaves out
  the VLM half of every joint layer, and the attention backward runs over the
  action tokens' query rows alone.
- `adapter`: a PEFT adapter directory (`adapter_config.json` +
  `adapter_model.safetensors`, as `PeftModel.save_pretrained` writes it). Its
  pairs load as fp32 parameters `<linear>.lora_A.weight` / `<linear>.lora_B.weight`
  next to the linear's weight, every base parameter is frozen (as PEFT does),
  and each adapted linear runs as PEFT's: `y = base(x) + B(A(x_f32)) * alpha/r`
  in fp32, rounded to the base output's dtype. Dropout, rsLoRA, DoRA and
  `modules_to_save` are refused.

Both are `Trainer` arguments / `frt_trainer_config` fields; the tests and
benchmarks read `FRT_TRAIN_FROZEN` (comma-separated) and `FRT_TRAIN_ADAPTER`.
The gradients of the trainable parameters are the full step's: a frozen form
is checked against the engine's own full step bit for bit
(`test_partial_forms`), and every form against the host's dump of the same
form (the dump tool's `--freeze <fragments>` and `--lora [--lora-r 8 --lora-alpha 8]`,
which saves the initial adapter under `<out>/adapter`):

```bash
# the host in LeRobot's three forms (openpi's PyTorch model with the same requires_grad sets / PEFT targets)
python tools/dump_reference_openpi.py --checkpoint $CKPT --out $REF_FV --freeze vision_tower
python tools/dump_reference_openpi.py --checkpoint $CKPT --out $REF_EO --freeze paligemma.
python tools/dump_reference_openpi.py --checkpoint $CKPT --out $REF_LORA --lora          # PEFT in the host's environment
# the engine in each form, the same tests
FRT_TRAIN_FROZEN=paligemma. build/tests/test_partial_forms $CKPT 1                        # trainable grads vs the full step
FRT_TRAIN_FROZEN=paligemma. build/tests/test_backward_reference $CKPT $REF_EO ${REF_EO}_dup
FRT_TRAIN_ADAPTER=$REF_LORA/adapter build/tests/test_step_reference $CKPT $REF_LORA ${REF_LORA}_dup
FRT_TRAIN_ADAPTER=$REF_LORA/adapter build/tests/bench_step $CKPT 8 6 2 --activation-budget-gib auto
```

### 2.5 Data parallel: driving the ranks

The engine's multi-GPU path is a communicator on the trainer plus an optimizer that can hold part of the
state. Nothing in the repository launches ranks, so the launcher is `benchmarks/dp_step.py`: one process per
device (a device in `Exclusive_Process` compute mode holds one context, and a rank holds one device), rank 0
making the NCCL id and the others joining through it, and the whole group running one step whose gradients are
reduced after every backward.

```bash
export FRT_TRAIN_LIB=$PWD/build/libflashrt_train.so
# 1. the control: one rank, no group, the batch a later multi-rank run will be compared against
python benchmarks/dp_step.py --checkpoint $CKPT/model.safetensors --inputs-from $REF --out $D \
    --target <target_id> --world 1 --per-rank 8 --sharding off --engine-bin build/tests/bench_step
# 2. the same step over eight ranks, both optimizer shapes; each writes a dump the gates read
python benchmarks/dp_step.py --checkpoint ... --inputs-from $REF --out $D --world 8 --per-rank 1 \
    --sharding both --engine-bin build/tests/bench_step
# 3. the same samples on every rank - the control that separates a correct group from a correct reduction
python benchmarks/dp_step.py ... --world 8 --per-rank 1 --replicate
# 4. gate what came out: the engine on one device, against what the ranks agreed on
build/tests/test_backward_reference $CKPT/model.safetensors $D/world8_shard_off/dump
build/tests/test_backward_reference $CKPT/model.safetensors $D/world1_shard_off/dump   # the control
```

Three things about that interface are easy to get wrong, and each is a rule rather than a preference:

- **A step split into `forward_backward` and `optimizer_step` must call `gather_updates()`** (ABI 9). With the
  optimizer sharded a rank updates only the byte ranges it owns, and the gather that hands out the rest is
  performed by `frt_trainer_step`; the split path used to leave every other parameter at its pre-step value,
  with no error. Splitting is what you want when you need the gradients as the backward left them - before the
  clip scales them by, at batch 8, about 0.034 - so the ABI now makes the completion reachable.
- **Ask the fabric before interpreting a multi-rank step time.** The exchange is the whole gradient set per
  step regardless of how many samples each rank was given (6,736,578,240 bytes of bf16 for π0.5), so a run on
  a box without a fast inter-device path is measuring bytes, not arithmetic. `tools/fabric_probe.py` measures
  the same all-reduce, with the same NCCL and no engine in the loop:

  ```bash
  python -m torch.distributed.run --nproc-per-node 8 tools/fabric_probe.py --world 8 \
      --sizes 6.7e9 1.7e9 0.2e9 --iters 5 --out fabric.json
  ```
- **Some platforms need the transport named.** On the RTX 6000 Ada box these receipts come from, an eight-rank
  job over the default transport aborts inside the first collective with a driver MMU fault, and
  `NCCL_P2P_LEVEL=SYS` is what makes the job run at all. It is a transport fact and it never changes a digest;
  the target's `device.h` records it as a platform fault so nobody reads an abort as an arithmetic result.

The host side of the same window - the openpi PyTorch trainer under `DistributedDataParallel` against the
engine over the same global batch, arms alternating, per-rank medians collected from every rank - is
`benchmarks/dp_host_openpi.py`. It runs one `torchrun` job per arm per round; a rank's device ordinal is
interpreted inside the job's `CUDA_VISIBLE_DEVICES`, which is the mistake that looks like a hung group.

## 3. Equivalence tests

The engine's form is selected by environment variables read by every test
binary: the objective, the precision profile, the optimizer implementation,
the text length, clipping (the openpi host's form below; a production host's
form is documented with its reference).

```bash
export FRT_TRAIN_OBJECTIVE=flow_matching FRT_TRAIN_PROFILE=openpi_bf16 FRT_TRAIN_ADAMW=foreach \
       FRT_TRAIN_TEXT_TOKENS=200 FRT_TRAIN_MAX_GRAD_NORM=1
build/tests/test_weights_load       $CKPT                 # m0: every parameter found, dtype per profile, nothing left over
build/tests/test_forward_reference  $CKPT $REF            # m1: masks and positions exact; every boundary against the one-code drift
build/tests/test_backward_reference $CKPT $REF ${REF}_dup # m2: every parameter gradient next to the engine's own yardsticks
build/tests/test_step_reference     $CKPT $REF ${REF}_dup # m3: step-1 update, total norm, step-2 loss; optimizer exact checks
build/tests/test_c_abi              $CKPT                 # the library's step bit for bit the engine's
build/tests/step_digest             $CKPT 1 2             # the Tier-1 anchor: digests of grads / params / moments after two steps
```

The JAX host's form is the `openpi_jax` profile with fp32 masters and fp32
attention scores; against `$REF_JAX` (section 2.2):

```bash
export FRT_TRAIN_PROFILE=openpi_jax FRT_TRAIN_ADAMW=fused_fp32_master FRT_TRAIN_ATTENTION_LOGITS=fp32
build/tests/test_forward_reference  $CKPT $REF_JAX
build/tests/test_backward_reference $CKPT $REF_JAX ${REF_JAX}_dup
build/tests/test_step_reference     $CKPT $REF_JAX ${REF_JAX}_dup
```

`test_kernels_forward`, `test_kernels_backward`, `test_attention`,
`test_reduction_order`, `test_activation_policy`, `test_dynamic_text`,
`test_adamw_torch` are the kernel- and policy-level tests (no dump needed;
`test_adamw_torch` reads `tools/dump_adamw_reference.py`'s output). The
sources are `tests/native/test_m{0,1,2,3}_*.cpp`; the binaries carry the names
above. What each line of output means, and how a `[beyond]` reading is
judged against the host's own draws, is in [EQUIVALENCE.md](EQUIVALENCE.md);
`tools/sigma_assess.py` does that judgement from the tests' CSVs
(`FRT_TRAIN_GATE_CSV=<path>`).

## 4. Timing

Speed is reported only from same-window, interleaved runs: host, engine, host,
engine on the same GPU within minutes of each other, medians over the timed
steps, both of the host's forms where it has two. The scripts:

```bash
# engine: one step = forward, backward, clip, AdamW; synthetic inputs of the host's shapes
build/tests/bench_step $CKPT 8 6 2 --activation-budget-gib auto            # batch 8, 6 timed steps after 2 warm-up
FRT_TRAIN_SYNC_PROFILE=1 build/tests/bench_step $CKPT 8 4 2 --activation-budget-gib auto   # per-range breakdown
# openpi PyTorch host, production form (TF32 on, checkpointing on, foreach AdamW) and without checkpointing
python tools/bench_host_openpi.py --checkpoint $CKPT --batch 1 4 8 --steps 6 --warmup 2
python tools/bench_host_openpi.py --checkpoint $CKPT --batch 1 4 8 --steps 6 --warmup 2 --no-gradient-checkpointing
python tools/profile_host_openpi.py --checkpoint $CKPT --batch 1 4 8          # the host's time by sub-structure
# openpi JAX host
python tools/bench_host_openpi_jax.py --checkpoint $CKPT --batch 1 4 8
# LeRobot host, each of its forms (section 2.3)
PYTHONPATH=<lerobot>/src HF_HUB_OFFLINE=1 python tools/bench_host_lerobot.py --checkpoint <lerobot pi05_base dir> --batch 1 4 8 --steps 6 --warmup 2
```

`--activation-budget-gib auto` is the engine's default policy (keep as many
layer activations as the arena has room for; recompute the rest; the
gradients are the same bits either way). The results and the exact machine
state they were taken in are in [BENCHMARKS.md](BENCHMARKS.md).

## 5. The data path

The speed numbers of § 4 feed the step synthetic inputs; a real run feeds it
from a LeRobot dataset (openpi's PyTorch trainer and LeRobot's both do), where
every sample decodes one video frame per camera on the CPU inside a DataLoader
worker. `flashrt_train.data` is the path that keeps up with the step:

- `build_frame_cache` / `tools/build_frame_cache.py`: decode every camera of
  the dataset once, sequentially (the cheap order), into one flat
  `uint8 [total_frames, H, W, 3]` file per camera, optionally resized to the
  model's input size on the way. 224×224 frames are 150 KB each. Frames are
  written and read with positional I/O, never memory-mapped. Put the cache on
  a local disk: random 150 KB reads from a network share run two orders of
  magnitude slower than from a local NVMe, and mmap writeback on a FUSE share
  stalls outright.
- `CachedLeRobotDataset`: the items `LeRobotDataset` returns (frames, action
  windows with their `_is_pad` masks, the scalar columns, the task string),
  frames read from the cache instead of decoded. `tools/check_frame_cache.py`
  compares it with `LeRobotDataset` on random items bit for bit.
- `GpuImageAugment`: crop, rotation and color jitter on the device on the
  uint8 batch, output the engine's bf16 images in [-1, 1].
- `DevicePrefetcher`: the next batch uploaded on a side stream while the step
  runs.

```bash
export PYTHONPATH=$PWD:<lerobot>/src
python tools/make_lerobot_synthetic.py --root $DATA/synth --episodes 30 --frames 200 --cameras 3   # a dataset without anyone's recordings
python tools/bench_dataloader_lerobot.py --root $DATA/synth --repo-id synthetic/pi05_cams --batch 8 --workers 0 4 16 --engine-step-ms 624
python tools/build_frame_cache.py --root $DATA/synth --repo-id synthetic/pi05_cams --cache $DATA/synth_cache --workers 16 [--size 224 224]
python tools/check_frame_cache.py --root $DATA/synth --repo-id synthetic/pi05_cams --cache $DATA/synth_cache
FRT_TRAIN_LIB=build/libflashrt_train.so python tools/bench_data_path.py --root $DATA/synth --repo-id synthetic/pi05_cams \
    --cache $DATA/synth_cache --batch 8 --workers 0 4 8 --checkpoint $CKPT        # loader rates, and the step fed by the cache vs alone
taskset -c 0-7 env FRT_TRAIN_LIB=build/libflashrt_train.so python tools/bench_data_path.py --root $DATA/synth --repo-id synthetic/pi05_cams \
    --cache $DATA/synth_cache --batch 8 --skip-loader --host-feed --checkpoint $CKPT --engine-workers 6 [--adapter <peft dir>]
    # at a core budget: the step alone, fed the hosts' way (LeRobotDataset + CPU transforms), fed from the cache
```

The results are in [BENCHMARKS.md](BENCHMARKS.md) § 6.

## 6. Driving the engine from a host

[flashrt_train/native.py](../flashrt_train/native.py) wraps the C ABI for
anything that gives a device pointer (PyTorch tensors, CUDA array interface
objects); masks and times are host arrays. The trainer owns the parameters,
the gradients and the optimizer state; the host owns everything else.

```python
import os
os.environ["FRT_TRAIN_LIB"] = "/path/to/libflashrt_train.so"
from flashrt_train.native import Trainer

trainer = Trainer("pi05.safetensors", device=0, profile="openpi_bf16", objective="flow_matching",
                  adamw="foreach", text_tokens=200, max_grad_norm=1.0)
for step, batch in enumerate(loader):
    lr = schedule(step)                                   # the host's schedule, the host's value
    r = trainer.step(images, lang_tokens, lang_masks, actions, noise, lr=lr, time=times)
    print(r.loss_mean, r.grad_total_norm)                 # the clip statistics come back with the loss
for p in trainer.params():                                # names and shapes as in the checkpoint
    trainer.read_param(p.index, host_tensor_for(p))       # weights out, e.g. to save in the host's format
trainer.close()
```

What a step takes beyond the base inputs (`loss_mask`, `soft_prompt_tokens` +
`dataset_id`, `image_frames`), the three accumulation-order choices
(`gemm_algo`, `mlp_gate_up`, `key_pitch`, `attention_logits`) and
data-parallel training (`comm_unique_id`, `set_comm`, `shard_optimizer`) are
described in the README's engine section; each is a `Trainer` argument or the
`FRT_TRAIN_*` variable of the same name. The C ABI itself is
[native/api/flashrt_train.h](../native/api/flashrt_train.h): one `frt_trainer_config`
struct, `frt_trainer_step`, per-parameter read/write, and `frt_abi_version()`
(hosts should check it; the field set grows with the version).
