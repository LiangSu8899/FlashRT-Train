# Pipelines and hosts: one engine, two kinds of caller

The engine is one implementation per model. It is reached in two ways.

- A **native pipeline** is this repository's own loop for a model: rollout or
  data, the update, the state between iterations, the checks an iteration
  runs on itself. It has no framework under it. Its job is to be the place
  where a model's training is brought to the hardware's limit and proved
  there.
- A **host integration** is a training stack that keeps its own loop and
  hands part of its step to the engine ([HOSTS.md](HOSTS.md)).

Both go through the C ABI (`native/api/`) and nothing else. This page is the
contract a native pipeline meets; it is a list of roles and checks, not an
interface, because the models' ABIs have different shapes and are not merged.

```
 native pipeline (one per model)            host integration (one per training stack)
 flashrt_train/rl, flashrt_train/lm/rl      a host's loop, its adapter under flashrt_train/hosts/
        |                                          |
        +----------------- C ABI ------------------+
                 native/api/flashrt_train.h  ·  native/api/flashrt_lm.h
                             |
          contract · profiles · bundle · core · kernels  (native/)
```

## A native pipeline is a host

A native pipeline reaches the engine the way any host does: through the
binding of the C ABI (`flashrt_train/native.py`, `flashrt_train/lm/`). It does
not include engine headers, link engine objects or read engine memory by
another road.

What follows from that:

- whatever the pipeline does, a host can do with the same calls, and a result
  reached in the pipeline (a kernel, a fused path, a schedule) reaches a host
  without a second implementation;
- a capability the pipeline needs and the ABI lacks is added to the ABI as a
  new function. A function that exists keeps its meaning and its arguments;
- a pipeline's checks are written against the ABI, so they are the checks a
  host's integration runs.

## Roles

Every pipeline answers which function carries each role.

| role | π0.5 (`flashrt_train.h`) | language-model policy (`flashrt_lm.h`) |
|---|---|---|
| version | `frt_abi_version` | `frt_lm_abi_version` |
| load | `frt_trainer_create` | `frt_lm_create`, `frt_lm_vision_create` |
| sampling (rollout) | `frt_policy_prefix`, `frt_policy_sample`, `frt_policy_sample_schedule` | `frt_lm_step`, `frt_lm_propose`, `frt_lm_fork` |
| scoring again | `frt_policy_forward`, `frt_policy_forward_kept` | `frt_lm_score`, `frt_lm_score_at`, `frt_lm_update_forward` |
| update | `frt_trainer_step`; `frt_policy_backward` with `frt_trainer_optimizer_step` | `frt_lm_update_backward`, `frt_lm_vision_backward`, `frt_lm_optimizer_step` |
| state in and out | `frt_trainer_read_param_bytes` / `write_param_bytes`, `frt_trainer_read_state` / `write_state`, `frt_trainer_set_optimizer_steps` | `frt_lm_optimizer_save` |
| weights to the next rollout | one trainer serves both: nothing to hand over | the optimizer's step writes the weights the rollout holds |
| devices | `frt_trainer_set_comm`: a data-parallel group, a whole model per rank | a model cut in shares, one per device |

## Checks

Every pipeline carries the same checks. Their names differ; what each one
states does not.

| check | statement |
|---|---|
| replay is zero | what the rollout recorded (a velocity, a token's log-probability) is what the update's forward computes for it, bit for bit, before a parameter moves |
| independent of company | a sample or a session computed alone is the same bits as computed among others, at any width and in any order |
| independent of the device count | two shares or two ranks on one device give the bits of two devices |
| state round trip | a run saved and resumed is the run that did not stop, field for field |
| between switches | every switch that claims the same bits gives them, on and off, next to a control that must differ |
| against the host's reference | forward, gradients and one update against the host, assessed at sigma level ([EQUIVALENCE.md](EQUIVALENCE.md)) |

The first five pass or fail. The last is an assessment: the engine's
difference from the host is read next to the host's difference from itself,
and no fixed threshold decides it.

A new pipeline is accepted when every cell of the two tables is filled, with
a function's name or a check's tool, or with "none" and the reason.

## What "equal" means on each track

| | native pipeline | host integration |
|---|---|---|
| on one device | bitwise: the first five checks | bitwise: what the adapter hands the engine is what the host hands its own model; state round trip by digest |
| against the host | sigma-level assessment: the engine against the host, read next to the host's own draws (a doubled batch, a one-code perturbation) | the same; and the form the engine is asked to reproduce is read from the launcher's real configuration, not assumed |
| across devices | compared above the noise floor, never by bits | the same |

## How a result travels from a pipeline to a host

A change made in a pipeline is one of two kinds ([EQUIVALENCE.md](EQUIVALENCE.md)).

- **Tier 1, the same bits.** A kernel that sums in the same order, a fused
  launch, a graph, a memory plan. Every host form gets it with the next build
  and its digests do not move; nothing is assessed again.
- **Tier 2, another accumulation order.** It is a named choice with a
  default, and it is assessed again for each host form that turns it on, with
  that host's own draws beside it. A pipeline's result under a Tier 2 choice
  is not a host's result until that assessment exists.

## The card

Each model's page opens with a card in one format, so that what exists on
each track can be read without reading the page.

| row | content |
|---|---|
| Contract | where the arithmetic is stated; the precision profiles |
| Native pipeline | where the loop lives |
| Host entries | which of the entries of [HOSTS.md](HOSTS.md) are open |
| Roles in the C ABI | the table above, for this model |
| Stages | update step, rollout, loop, data, evaluation: native, the host's, or none |
| The loop's imports | third-party packages the loop's process imports |
| Targets | which targets pass which checks |
| Not built | listed |

The cards: [π0.5](PI05.md), [the language-model policy](LM.md).
