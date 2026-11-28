"""Where the openpi PyTorch host's step time goes, by sub-structure, for same-window comparison with the engine's
sync profile (`FRT_TRAIN_SYNC_PROFILE=1 bench_step`).

The host runs on one stream, so CUDA events recorded at module boundaries split the step into consecutive segments:
the SigLIP tower (one call per camera), the joint transformer (layer i runs from the language model's
`layers[i].input_layernorm` to the expert's `layers[i].mlp`), the action head, and in the backward the same boundaries
from the modules' backward hooks. Under gradient checkpointing the recomputed forwards are seen as repeated forward
hooks and are reported separately (`recompute`), so the backward figures say how much of them is recomputation.
Clipping and the optimizer step are timed directly. Medians over the timed steps.

Usage: python tools/hosts/openpi/profile_host_openpi.py --checkpoint model.safetensors --batch 1 4 8 [--steps 4 --warmup 2]
       [--no-gradient-checkpointing] [--no-tf32] [--json out.jsonl]
"""

import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dump_reference_openpi import build_model, load_checkpoint, make_observation  # noqa: E402


class Boundaries:
    """Ordered (label, cuda event) pairs recorded on the current stream."""

    def __init__(self):
        self.events = []
        self.calls = {}

    def mark(self, label):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events.append((label, e))

    def nth(self, key):
        self.calls[key] = self.calls.get(key, 0) + 1
        return self.calls[key]

    def reset(self):
        self.events = []
        self.calls = {}

    def segments(self):
        torch.cuda.synchronize()
        out = []
        for (label, a), (_, b) in zip(self.events, self.events[1:], strict=False):
            out.append((label, a.elapsed_time(b)))
        return out


def install(model, bd):
    pwe = model.paligemma_with_expert
    tower = pwe.paligemma.vision_tower
    lm_layers = pwe.paligemma.language_model.layers
    ex_layers = pwe.gemma_expert.model.layers
    n_cams = 3

    # The tower's own module returns a ModelOutput, on which PyTorch does not run backward hooks; its first and last
    # tensor-returning sub-modules bound it instead: the embeddings (patch + position) and the final layer norm.
    embeddings = tower.vision_model.embeddings
    post_norm = tower.vision_model.post_layernorm

    def tower_pre(module, args):
        k = bd.nth("tower")
        cam = (k - 1) % n_cams
        bd.mark(f"{'fwd' if k <= n_cams else 'rc'}.siglip.cam{cam}")

    def tower_post(module, args, output):
        bd.mark("end.siglip")

    def tower_bwd_pre(module, grad_output):
        bd.mark("start.bwd.siglip")

    def tower_bwd(module, grad_input, grad_output):
        bd.mark("end.bwd.siglip")

    embeddings.register_forward_pre_hook(tower_pre)
    post_norm.register_forward_hook(tower_post)
    post_norm.register_full_backward_pre_hook(tower_bwd_pre)
    embeddings.register_full_backward_hook(tower_bwd)

    for i, (lm, ex) in enumerate(zip(lm_layers, ex_layers, strict=True)):

        def layer_pre(module, args, i=i):
            k = bd.nth(f"layer{i}")
            bd.mark(f"{'fwd' if k == 1 else 'rc'}.joint.{i}")

        def layer_post(module, args, output, i=i):
            bd.mark(f"end.joint.{i}")

        def layer_bwd_pre(module, grad_output, i=i):
            bd.mark(f"start.bwd.joint.{i}")

        def layer_bwd(module, grad_input, grad_output, i=i):
            bd.mark(f"end.bwd.joint.{i}")

        lm.input_layernorm.register_forward_pre_hook(layer_pre)
        ex.mlp.register_forward_hook(layer_post)
        ex.mlp.register_full_backward_pre_hook(layer_bwd_pre)
        lm.input_layernorm.register_full_backward_hook(layer_bwd)

    def head_pre(module, args):
        bd.mark("fwd.head" if bd.nth("head") == 1 else "rc.head")

    def head_bwd(module, grad_input, grad_output):
        bd.mark("end.bwd.head")

    model.action_out_proj.register_forward_pre_hook(head_pre)
    model.action_out_proj.register_full_backward_hook(head_bwd)


def refine(segments):
    """Charge each segment to the sub-structure that the boundary opening it belongs to."""
    acc = {
        k: 0.0
        for k in (
            "fwd.siglip",
            "fwd.joint",
            "fwd.other",
            "bwd.siglip.recompute",
            "bwd.siglip.grad",
            "bwd.joint.recompute",
            "bwd.joint.grad",
            "bwd.other",
            "clip",
            "adamw",
        )
    }
    phase = None
    state = None  # what the open segment is
    for label, ms in segments:
        # decide what the segment opened by `label` is
        if label == "step.forward":
            phase, state = "forward", "fwd.other"
        elif label == "step.backward":
            phase, state = "backward", "bwd.other"
        elif label == "step.clip":
            phase, state = "clip", "clip"
        elif label == "step.adamw":
            phase, state = "adamw", "adamw"
        elif label == "step.end":
            state = None
        elif phase == "forward":
            if label.startswith("fwd.siglip"):
                state = "fwd.siglip"
            elif label == "end.siglip":
                state = "fwd.other"
            elif label.startswith("fwd.joint"):
                state = "fwd.joint"
            elif label.startswith("end.joint"):
                state = "fwd.joint"  # the residual add and the next layer's start
            elif label == "fwd.head":
                state = "fwd.other"
        elif phase == "backward":
            if label == "end.bwd.head":
                state = "bwd.joint.grad"
            elif label.startswith("rc.joint"):
                state = "bwd.joint.recompute"
            elif label.startswith("end.joint"):
                state = "bwd.joint.grad"
            elif label.startswith("start.bwd.joint"):
                state = "bwd.joint.grad"
            elif label.startswith("end.bwd.joint"):
                state = "bwd.other" if label == "end.bwd.joint.0" else "bwd.joint.grad"  # below layer 0: the embeddings
            elif label == "start.bwd.siglip":
                state = "bwd.siglip.grad"
            elif label.startswith("rc.siglip"):
                state = "bwd.siglip.recompute"
            elif label == "end.siglip":
                state = "bwd.siglip.grad"
            elif label == "end.bwd.siglip":
                state = "bwd.other"
            elif label == "rc.head":
                state = "bwd.other"
        if state is not None:
            acc[state] += ms
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--valid-tokens", type=int, default=160)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", help="append one line per batch size here")
    ap.add_argument("--trace", action="store_true", help="print every boundary segment of the last timed step")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, config = build_model(device)
    load_checkpoint(model, args.checkpoint)
    model.train()
    if args.no_gradient_checkpointing:
        model.gradient_checkpointing_disable()
    if args.no_tf32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    bd = Boundaries()
    install(model, bd)
    gc = model.is_gradient_checkpointing_enabled()
    print(
        f"torch {torch.__version__}, device {torch.cuda.get_device_name(device)}, "
        f"tf32 {torch.backends.cuda.matmul.allow_tf32}, "
        f"gradient checkpointing {gc}"
    )

    for batch in args.batch:
        obs, actions, noise, time_ = make_observation(config, batch, args.seed, args.valid_tokens, device)
        per_step = []
        totals = []
        last_segments = None
        for step in range(args.warmup + args.steps):
            bd.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            bd.mark("step.forward")
            losses_el = model(obs, actions, noise=noise, time=time_)
            loss = losses_el.mean()
            bd.mark("step.backward")
            loss.backward()
            bd.mark("step.clip")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            bd.mark("step.adamw")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            bd.mark("step.end")
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            segs = bd.segments()
            if step >= args.warmup:
                per_step.append(refine(segs))
                totals.append(dt)
                last_segments = segs
        keys = list(per_step[0].keys())
        med = {k: statistics.median(s[k] for s in per_step) for k in keys}
        n_rc = sum(1 for label, _ in last_segments if label.startswith("rc."))
        print(
            f"batch {batch}: step median {statistics.median(totals):.1f} ms (wall, synchronized); "
            f"{n_rc} recompute boundaries per step"
        )
        fwd = med["fwd.siglip"] + med["fwd.joint"] + med["fwd.other"]
        bwd = sum(med[k] for k in keys if k.startswith("bwd."))
        print(
            f"  forward {fwd:.1f} = siglip {med['fwd.siglip']:.1f} + joint {med['fwd.joint']:.1f} "
            f"+ other {med['fwd.other']:.1f}"
        )
        print(
            f"  backward {bwd:.1f} = siglip grad {med['bwd.siglip.grad']:.1f} "
            f"(+ recompute {med['bwd.siglip.recompute']:.1f}) + joint grad {med['bwd.joint.grad']:.1f} "
            f"(+ recompute {med['bwd.joint.recompute']:.1f}) + other {med['bwd.other']:.1f}"
        )
        print(f"  clip {med['clip']:.1f}  adamw {med['adamw']:.1f}")
        if args.trace:
            for label, ms in last_segments:
                print(f"    {ms:8.2f} ms  {label}")
        if args.json:
            with open(args.json, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "batch": batch,
                            "step_ms": statistics.median(totals),
                            "gradient_checkpointing": gc,
                            "tf32": not args.no_tf32,
                            "segments_ms": med,
                            "torch": torch.__version__,
                        }
                    )
                    + "\n"
                )
        torch.cuda.reset_peak_memory_stats(device)


if __name__ == "__main__":
    main()
