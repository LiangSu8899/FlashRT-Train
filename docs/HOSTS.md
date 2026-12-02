# Host integration

A host is a training stack that keeps its own loop: its data, its schedule,
its logging, its checkpoint format, often its own objective. It hands the
engine the part of the step it wants executed. This page states where a host
can enter, how an integration is built so that it reproduces the host's real
form, and how work done in a native pipeline ([PIPELINES.md](PIPELINES.md))
reaches it.

The engine does not patch a host and does not ask a host to change.

## Three entries

A host enters at the depth its own code allows. The three are the same
engine; they differ in how much of the step stays with the host.

| entry | the host keeps | the engine runs | calls |
|---|---|---|---|
| the whole step | data, schedule, checkpoint | forward, loss, backward, clip, optimizer, reduction over devices | `frt_trainer_step`; or `frt_trainer_forward_backward` then `frt_trainer_optimizer_step` |
| an objective | the same, and the definition of its loss as code compiled into the build | the backbone, and the objective's blocks, inputs, loss and its gradient at the model's output | `register_objective(name, factory)` (`native/models/pi05/objectives.h`), selected by `frt_trainer_config::objective` |
| the open boundary | the same, and the loss itself, computed in its own framework | the forward up to the model's output and the backward from the host's gradient at that output | `frt_policy_forward` or `frt_policy_forward_kept`, the host's `d loss / d v`, `frt_policy_backward` |

- The whole step is the fastest form: nothing of the step runs in the host.
- An objective is for a loss that differs from the public one but is fixed:
  another target, more suffix blocks, extra conditioning. It is an
  `Objective` (`native/models/pi05/objective.h`) registered under a name; a
  build that does not carry it does not know the name.
- The open boundary is for a loss that is not fixed or not expressible as an
  objective: the host receives the model's output as values, forms any loss
  from it, and returns the gradient at that output. A reinforcement-learning
  update is the first user ([POLICY.md](POLICY.md)).

Optimizer state, parameters and gradients stay in the engine in all three and
are read and written by parameter and byte range, so a host's checkpoint
stays in the host's format.

## Building an integration

An integration reproduces the form a host actually trains in. That form is
read, then stated, then checked. Four steps, in this order.

1. **Read the form.** From the launcher's real configuration, not from the
   model's defaults: the parallel backend, mixed precision as it takes effect
   (a backend can make an autocast context a no-op), the optimizer's
   implementation and its rounding, clipping (unset means none), batch per
   device, sequence length (the launcher's overrides the checkpoint's), which
   parameters train, feature flags.
2. **State it as a profile.** A precision profile is data: a dtype per
   parameter, the cast points, the optimizer's semantics
   (`native/models/pi05/profiles.h`: `openpi_bf16`, `all_bf16`,
   `f32_autocast`, `openpi_jax`). A form no profile covers is a new profile,
   never a patched one.
3. **Dump the host's reference and run the checks.** The host's own step on
   fixed inputs, its doubled batch and its one-code draws
   (`tools/hosts/openpi/dump_reference_openpi.py`, `tools/hosts/openpi/dump_reference_openpi_jax.py`);
   the engine against it (`tests/native/` m1 to m3; `tools/sigma_assess.py`);
   the partial-parameter forms against the host's dumps of the same forms.
   What the readings mean: [EQUIVALENCE.md](EQUIVALENCE.md).
4. **Write the adapter.** The mapping of the host's batch to the step's
   inputs, weights in and out in the host's layout, the state round trip.
   Its own check is bitwise: what it hands the engine is what the host hands
   its own model.

An adapter lives under `flashrt_train/hosts/<host>/`, with a probe that does
step 1 and verifies the result against the launcher's configuration at
start. Where a host function has to be mirrored, the mirror carries a
fingerprint of the source and fails when the upstream changes.

What exists here today, for openpi's PyTorch trainer:

- the profiles, the dump tools, the tests and the assessment, for its PyTorch
  and JAX steps ([USAGE.md](USAGE.md) §§ 2 to 4; LeRobot's step is timed in
  its training forms, a reference dump from it is not written);
- the probe, `flashrt_train/hosts/openpi/form.py`: `read(config, world_size)`
  takes the launcher's `TrainConfig` and returns the form (the profile, the
  optimizer as the launcher builds it, its clipping, the batch per device, the
  sequence lengths, the launcher's own learning-rate schedule), or refuses a
  form the engine has no profile for (float32 precision; eight ranks or more,
  where the launcher turns TF32 on; another model variant). `Form.verify`
  holds a trainer's arguments to it. The host functions it mirrors carry
  fingerprints of the host's source and fail when the upstream changes;
- the adapter, `flashrt_train/hosts/openpi/adapter.py`: `Step` replaces the
  launcher's forward, backward, clip and optimizer lines. The preprocessing
  with its augmentation and the draws of the noise and the time stay the
  host's code on the host's tensors, in the host's order; `Step.export`
  writes the trained parameters back into the host's model;
- its check, `tools/hosts/openpi/adapter_check.py`: what the adapter hands
  the engine against what the host's model receives in its own forward, bit
  for bit, with a control; the weights out of the trainer and into a host
  model, tensor for tensor.

A host without an adapter is wired by hand as [USAGE.md](USAGE.md) § 7 shows.

## When the engine changes

An integration does not track the engine commit by commit.

- A **Tier 1** change (the same bits) needs nothing from the host: its
  digests do not move, and the next build is faster.
- A **Tier 2** change (another accumulation order) arrives as a named choice
  that is off unless the host's form turns it on, and is assessed for that
  form with the host's own draws before it is turned on.
- New capability arrives as new functions. A function a host already calls
  keeps its meaning and its arguments, so an integration that does not need
  the new capability does not change.

A host may stay on a build as long as it likes; what it gives up is speed,
not correctness.

## When the host's algorithm changes

The host's reference dump is the object that passes between the people who
own the algorithm and the pipeline that executes it.

1. The host's side produces a new dump of the changed step on fixed inputs,
   with its doubled batch and its draws: the algorithm as numbers.
2. The change is made in the native pipeline's objective or contract until
   the checks of step 3 above read as they did before the change.
3. The pipeline is tuned there, against its own bitwise checks, with no host
   in the loop.
4. The host's adapter changes only if the step's inputs did.

The dump is the specification. A description of the change in prose is not.

## Give a coding agent a sandbox task

Give your coding agent a target GPU, model profile, representative batch and the command for the host reference. A useful first task is:

> Tune one kernel or launch setting for this GPU and batch shape. Record the baseline digest and median step time. Keep the algorithm and inputs fixed. Return the patch, the numerical comparison and the same-GPU before/after timings.

Capture the baseline before the agent edits the code. Run the CPU checks from the repository root.

```bash
python -m pip install -e '.[dev]'
python tools/sandbox/gates.py --only cpu
ANCHOR=$(build/tests/step_digest "$CKPT" | awk '$1=="summary" {print $5,$7,$9,$11}')
```

Rebuild the candidate and run the GPU gates with the saved anchor. The four digests cover gradients, parameters and both AdamW moments. Finish by replaying the host batch or the RL trace. For a deliberate change in arithmetic, compare against the host’s own numerical variability. [Agent instructions](../AGENTS.md) · [Equivalence criteria](EQUIVALENCE.md) · [Sandbox tiers](USAGE.md#9-every-check-in-one-command)

```bash
cmake --build build -j 2
python tools/sandbox/gates.py --only kernels,pi05 --build build --checkpoint "$CKPT" --anchor "$ANCHOR"
```
