"""The value function's stage of advantage-conditioned improvement: fitted to stored experience, then every frame marked.

One stage of RECAP's algorithm 1 (pi*0.6, arXiv 2511.14759). The value function is a vision-language model of the
policy's own design: here the pi0.5 backbone (the image tower and the language model of the given checkpoint, the
action expert dropped) with a linear head over the mean of its output tokens, trained whole. It maps a frame and the
task's instruction to a distribution over 201 bins of the return (eq. 1): the cross-entropy against the bin of the
frame's Monte-Carlo return, with the reward of eq. 5 scaled into [-1, 0] by the task's longest and worst episode
(`flashrt_train.rl.recap`).

    --steps N              fit: from the checkpoint's backbone, or from an earlier value function (`--value-in`: the
                           algorithm refits from the pre-trained one at every iteration); `--value-out` keeps the result
    --labels-out FILE      mark: every frame's value, its n-step advantage (`--n-step`; 0: the whole episode, as in the
                           pre-training), the per-task threshold that marks `--positive-share` of the frames it is set on
                           (`--threshold-on`: every frame, or the rollouts' alone), and the marks; the frames of
                           `--force-positive` sources are marked whatever their advantage (demonstrations, in the stages
                           after the pre-training)

The advantages are computed on the data the value function was fitted to, as in the paper. `--holdout-share` keeps a
share of the episodes out of the fit to read how the value function does on episodes it has not seen (the explained
variance of the return, in and out); a reading, not part of the method.

This stage runs on the host's model (openpi's PyTorch pi0.5, imported from PYTHONPATH), not on the engine: the engine
has no value objective.

    PYTHONPATH=<FlashRT-Train>:<openpi>/src python examples/recap_value.py --checkpoint <pi05 model.safetensors> \
        --libero <LIBERO> --data <set> [<set> ...] --steps 2000 --value-out value.pt --labels-out labels.npz --json value.jsonl
"""

import argparse
import json
import time

import numpy as np
import torch

from flashrt_train.hosts.openpi import value as host_value
from flashrt_train.rl import recap
from flashrt_train.rl.envs.libero import Prompts, Tasks
from flashrt_train.rl.experience import Experience

ORDER = 6  # key space of the fit's sample order


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="the pi0.5 safetensors file whose backbone the value function starts from")
    ap.add_argument("--value-in", default=None, help="a value function of an earlier stage to start from")
    ap.add_argument("--value-out", default=None)
    ap.add_argument("--libero", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--data", nargs="+", required=True, help="experience sets")
    ap.add_argument("--max-steps", type=int, default=480, help="a task's longest episode, in environment steps, if its data has none longer")
    ap.add_argument("--fail-cost", type=float, default=None, help="what a failed end costs, in environment steps (default: the longest episode)")
    ap.add_argument("--steps", type=int, default=0, help="optimizer steps of the fit (0: no fit)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=None, help="linear warm-up (default: a tenth of --steps)")
    ap.add_argument("--bf16-parameters", action="store_true",
                    help="the host's own form, bf16 parameters updated in place (default: fp32 parameters under a bf16 forward)")
    ap.add_argument("--keep-activations", action="store_true",
                    help="keep every layer's activations for the backward (default: gradient checkpointing, a layer's are recomputed)")
    ap.add_argument("--holdout-share", type=float, default=0.0, help="share of the episodes kept out of the fit, for the reading")
    ap.add_argument("--labels-out", default=None)
    ap.add_argument("--n-step", type=int, default=50, help="frames the advantage looks ahead (0: to the episode's end)")
    ap.add_argument("--positive-share", type=float, default=0.3)
    ap.add_argument("--threshold-on", default="all", choices=("all", "rollout"), help="the frames a task's threshold is set on")
    ap.add_argument("--force-positive", default="", help="comma-separated sources whose frames are marked whatever their advantage")
    ap.add_argument("--eval-batch", type=int, default=96)
    ap.add_argument("--text-tokens", type=int, default=48)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--json", default=None)
    return ap.parse_args()


class ValueFunction(torch.nn.Module):
    """The pi0.5 backbone over a frame's views and the instruction, and a head from the mean of its output tokens to
    the logits of the return's bins."""

    def __init__(self, checkpoint, bins=recap.BINS, masters=True, checkpointing=True):
        super().__init__()
        from openpi.models import pi0_config
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from safetensors import safe_open

        # masters: fp32 parameters under a bf16 forward, so that a step smaller than half a bf16 spacing is not rounded
        # away; else the host's own form, bf16 parameters updated in place
        self.masters = masters
        model = PI0Pytorch(pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False,
                                                dtype="float32" if masters else "bfloat16"))
        state = {}
        with safe_open(checkpoint, "pt", device="cpu") as f:
            for key in f.keys():
                state[key[6:] if key.startswith("model.") else key] = f.get_tensor(key)
        own = model.state_dict()
        tied = ("paligemma_with_expert.paligemma.lm_head.weight", "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight")
        for a, b in (tied, tied[::-1]):  # the embedding is tied to the language model head: a checkpoint may store either name
            if a in own and a not in state and b in state:
                state[a] = state[b]
        missing, _ = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if "paligemma_with_expert.paligemma" in m]
        if missing:
            raise ValueError(f"{checkpoint}: the backbone's {missing[:3]} are not in it")
        model.paligemma_with_expert.gemma_expert = None  # the action expert is not part of the value function
        self.pi0 = model
        self.backbone = model.paligemma_with_expert
        if checkpointing:  # per layer of the vision tower and the language model; the gradients are the same
            self.backbone.paligemma.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        width = self.backbone.paligemma.config.text_config.hidden_size
        self.head = torch.nn.Linear(width, bins)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def trained(self):
        return list(self.backbone.paligemma.parameters()) + list(self.head.parameters())

    def forward(self, views, tokens, masks):
        """views: per camera float32 [B, 3, 224, 224] in [-1, 1]; tokens int64 [B, T]; masks bool [B, T] -> logits [B, bins]."""
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        present = [torch.ones(len(tokens), dtype=torch.bool, device=tokens.device) for _ in views]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.masters):
            embs, pad, att = self.pi0.embed_prefix(views, present, tokens, masks)
            attention = self.pi0._prepare_attention_masks_4d(make_att_2d_masks(pad, att))  # noqa: SLF001
            (out, _), _ = self.backbone.forward(attention_mask=attention, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                                inputs_embeds=[embs, None], use_cache=False)
        weight = pad.to(torch.float32)[..., None]
        mean = (out.float() * weight).sum(dim=1) / weight.sum(dim=1)
        return self.head(mean)


def run(args):
    dev = torch.device("cuda", args.device)
    data = Experience(args.data)
    tasks = Tasks(args.libero, args.suite)
    text = {int(t): tasks.language(int(t)) for t in np.unique(data.task)}
    prompts = Prompts(args.tokenizer, args.text_tokens)
    # the return of every frame: eq. 5 per step, scaled by its task's longest and worst episode
    longest = {t: max(args.max_steps, max(e["length"] for e in data.episodes if e["task"] == t)) for t in text}
    returns, reward = np.empty(data.n, dtype=np.float32), np.empty(data.n, dtype=np.float32)
    for e in data.episodes:
        fail_cost = float(longest[e["task"]] if args.fail_cost is None else args.fail_cost)
        r = recap.rewards([1] * e["length"], e["success"], max_steps=longest[e["task"]], fail_cost=fail_cost)
        rows = slice(e["first"], e["first"] + e["length"])
        reward[rows], returns[rows] = r, recap.returns_to_go(r)
    held = np.zeros(len(data.episodes), dtype=bool)
    if args.holdout_share > 0:
        g = np.random.Generator(np.random.Philox(key=[args.seed, ORDER], counter=[0, 0, 0, 1]))
        held[g.permutation(len(data.episodes))[: max(1, int(round(args.holdout_share * len(data.episodes))))]] = True
    inside = np.flatnonzero(~held[data.episode])
    print(f"{data.n} frames of {len(data.episodes)} episodes ({sum(e['success'] for e in data.episodes)} successes), tasks {sorted(text)}; "
          f"returns in [{returns.min():.3f}, {returns.max():.3f}]; {int(held.sum())} episodes held out of the fit", flush=True)

    torch.manual_seed(args.seed)
    value = ValueFunction(args.checkpoint, masters=not args.bf16_parameters, checkpointing=not args.keep_activations).to(dev)
    if args.value_in:
        value.load_state_dict(torch.load(args.value_in, map_location=dev), strict=True)

    def batch(rows):
        frames = data.frames(rows)
        views = [torch.from_numpy(frames[name]).to(dev).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0 for name in ("image", "wrist_image")]
        tokens, masks = prompts([text[int(data.task[j])] for j in rows])
        return views, torch.from_numpy(tokens).to(dev), torch.from_numpy(masks).to(dev).bool()

    row = {"frames": data.n, "episodes": len(data.episodes), "held_out": int(held.sum()), "value_in": args.value_in}
    if args.steps:
        value.train()
        opt = torch.optim.AdamW(value.trained(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
        warmup = args.steps // 10 if args.warmup_steps is None else args.warmup_steps
        t0, window, orders = time.time(), [], {}
        for step in range(args.steps):
            rows = []
            while len(rows) < args.batch:  # the next frames of the epoch's order
                epoch, at = divmod(step * args.batch + len(rows), len(inside))
                if epoch not in orders:
                    orders = {epoch: np.random.Generator(np.random.Philox(key=[args.seed, ORDER], counter=[epoch, 0, 0, 0])).permutation(inside)}
                rows += orders[epoch][at:at + args.batch - len(rows)].tolist()
            for group_ in opt.param_groups:
                group_["lr"] = args.lr * min(1.0, (step + 1) / max(warmup, 1))
            views, tokens, masks = batch(rows)
            loss = host_value.distributional_loss(value(views, tokens, masks), torch.from_numpy(returns[rows]).to(dev)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(value.trained(), 1.0)
            opt.step()
            window.append(float(loss))
            if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                done = (step + 1) * args.batch
                print(f"[{step + 1:5d}] loss {np.mean(window):.4f}  grad norm {float(norm):.3f}  {done / len(inside):.2f} epochs  "
                      f"{done / (time.time() - t0):.1f} frames/s", flush=True)
                row.update({"fit_steps": step + 1, "fit_loss": float(np.mean(window)), "fit_s": time.time() - t0})
                window = []
        row["fit_peak_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
        print(f"fit: {row['fit_s']:.0f} s, {row['fit_peak_gib']:.1f} GiB of device memory at its peak", flush=True)
        if args.value_out:
            torch.save(value.state_dict(), args.value_out)

    if args.labels_out or args.holdout_share > 0:
        value.eval()
        t0, values = time.time(), np.empty(data.n, dtype=np.float32)
        with torch.no_grad():
            for lo in range(0, data.n, args.eval_batch):
                rows = list(range(lo, min(lo + args.eval_batch, data.n)))
                views, tokens, masks = batch(rows)
                values[rows] = host_value.expected_value(value(views, tokens, masks)).float().cpu().numpy()
        out_rows = np.flatnonzero(held[data.episode])

        def explained(rows):
            return 1.0 - float(np.var(returns[rows] - values[rows]) / max(float(np.var(returns[rows])), 1e-12)) if len(rows) else None

        row.update({"explained_in": explained(inside), "explained_out": explained(out_rows), "values_s": time.time() - t0})
        print(f"values of {data.n} frames in {row['values_s']:.0f} s; explained variance of the return: {row['explained_in']:+.3f} on the "
              f"fitted episodes" + (f", {row['explained_out']:+.3f} on the held-out ones" if len(out_rows) else ""), flush=True)
        if args.labels_out:
            advantage = np.empty(data.n, dtype=np.float32)
            for e in data.episodes:
                rows = slice(e["first"], e["first"] + e["length"])
                advantage[rows] = recap.n_step_advantages(reward[rows], values[rows], args.n_step or e["length"])
            source = np.array([data.episodes[i]["source"] for i in data.episode])
            forced = np.isin(source, [s for s in args.force_positive.split(",") if s])
            basis = (source == "rollout") if args.threshold_on == "rollout" else np.ones(data.n, dtype=bool)
            threshold = recap.thresholds(advantage[basis], data.task[basis].tolist(), args.positive_share)
            indicator = np.array([float(a) > threshold.get(int(t), float("inf")) for a, t in zip(advantage, data.task)]) | forced
            np.savez(args.labels_out, value=values, returns=returns, advantage=advantage, indicator=indicator.astype(np.int8),
                     thresholds=json.dumps({str(k): v for k, v in threshold.items()}))
            share = {s: float(indicator[source == s].mean()) for s in np.unique(source)}
            by_outcome = {ok: float(indicator[[data.episodes[i]["success"] == ok for i in data.episode]].mean())
                          for ok in (True, False) if any(e["success"] == ok for e in data.episodes)}
            row.update({"thresholds": {str(k): v for k, v in threshold.items()}, "marked_by_source": share,
                        "marked_in_successes": by_outcome.get(True), "marked_in_failures": by_outcome.get(False), "labels": args.labels_out})
            print(f"marks -> {args.labels_out}: thresholds {', '.join(f'task {k}: {v:+.4f}' for k, v in threshold.items())}; marked improved: "
                  + ", ".join(f"{100 * v:.0f}% of {s} frames" for s, v in share.items())
                  + "".join(f", {100 * v:.0f}% of the frames of {'successes' if ok else 'failures'}" for ok, v in by_outcome.items()), flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    run(parse())
