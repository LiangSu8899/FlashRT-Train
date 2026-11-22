"""Gradients of an update's loss through the Qwen3.5-family text decoder from the host's own implementation
(transformers and autograd), CPU: the reference a native backward is read against.

  dump_gradients_qwen3_5.py <checkpoint dir> <out dir> [--layers N] [--tokens 96] [--head 8] [--seed 0]

The checkpoint: the family's layout (a small model of dump_reference_qwen3_5.py tiny, or the first N layers of a
real one). Two runs of the same rows, a file each:
  reference_grads_float32.safetensors          the model in fp32
  reference_grads_stream_bfloat16.safetensors  the fp32_stream profile (dump_reference_qwen3_5.py): a bf16 model with
                                               its residual stream in fp32, the forward of a trainer under autocast
                                               that widens the embedding
The second is what a native backward of that profile is compared with; the first says how far the profile's own
rounding takes a gradient from the fp32 one, which is the scale a difference is read on.

The loss is the recipe's, written out (GRPO advantages given per row, REINFORCE on the sampler's recorded tokens with
score centering over the sampler's top-k head, token-mean over the generated rows):
  p_h, q_h   the model's and the sampler's probabilities at the head's tokens; rho = (1 - sum q) / (1 - sum p)
  loss = sum over generated rows of A * (-log p(target) + sum_h sg[q_h - rho p_h] log p_h) / generated rows
The sampler's heads are made here: the fp32 run's own distribution with noise on its logits.

The file: input_ids [n], position_ids [4, n], targets [n], generated [n] (uint8), advantages [n], head_ids [n, k],
head_log_probs [n, k], loss [1], log_probs [n] (of the targets), head_log_probs_model [n, k]; the adjoints g_embed,
g_layer_<i> (a layer's output), g_mix_<i> (its token mixer's output, before the residual: the stream between the
layer's two halves has the same adjoint), g_final [n, hidden] and g_logits [n, vocab], fp32; grad.<parameter> for every parameter of the decoder and
grad.lm_head.weight, in the parameter's dtype (the stream profile's gradients are bf16 values).
"""
import argparse
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dump_reference_qwen3_5 as D  # noqa: E402


def loss_of(logits, targets, generated, advantages, head_ids, head_lq, eps=1e-6):
    lp_all = torch.log_softmax(logits.float(), dim=-1)
    lp = lp_all.gather(-1, targets[:, None])[:, 0]
    lph = lp_all.gather(-1, head_ids)
    with torch.no_grad():
        p, q = lph.exp(), head_lq.exp()
        rho = (1 - q.sum(-1)).clamp_min(eps) / (1 - p.sum(-1)).clamp_min(eps)
        residual = q - rho[:, None] * p
    centering = (residual * lph).sum(-1)
    weight = generated.float() * advantages
    return (weight * (-lp + centering)).sum() / generated.float().sum(), lp, lph


def run(model, head, ids, pos, rows, stream, path):
    kept = {}

    def keep(name):
        def hook(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            t.retain_grad()
            kept[name] = t
        return hook

    hooks = [model.embed_tokens.register_forward_hook(keep("embed"))]
    for i, layer in enumerate(model.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer_{i}")))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        hooks.append(mixer.register_forward_hook(keep(f"mix_{i}")))
    head = head.clone().requires_grad_(True)
    for p in model.parameters():
        p.requires_grad_(True)
        p.grad = None
    final = model(input_ids=ids[None], position_ids=pos[:, None, :]).last_hidden_state
    final.retain_grad()
    logits = torch.nn.functional.linear(final.float(), head.float()) if stream else torch.nn.functional.linear(final, head)
    logits.retain_grad()
    if "head_ids" not in rows:  # the sampler's heads: this run's distribution with noise on the logits
        g = torch.Generator().manual_seed(rows["seed"])
        lq = torch.log_softmax(logits[0].detach().float() + 0.3 * torch.randn(logits[0].shape, generator=g), dim=-1)
        rows["head_log_probs"], rows["head_ids"] = lq.topk(rows["k"], dim=-1)
    loss, lp, lph = loss_of(logits[0], rows["targets"], rows["generated"], rows["advantages"], rows["head_ids"], rows["head_log_probs"])
    loss.backward()
    for h in hooks:
        h.remove()
    out = {"input_ids": ids, "position_ids": pos, "targets": rows["targets"], "generated": rows["generated"].to(torch.uint8), "advantages": rows["advantages"],
           "head_ids": rows["head_ids"], "head_log_probs": rows["head_log_probs"], "loss": loss.detach().float().reshape(1), "log_probs": lp.detach().float(),
           "head_log_probs_model": lph.detach().float(), "g_final": final.grad[0].float(), "g_logits": logits.grad[0].float()}
    for name, t in kept.items():
        out["g_" + name] = t.grad[0].float()
    # a parameter's gradient in the parameter's dtype: the stream profile's are bf16 values, stored as they are
    for name, p in model.named_parameters():
        out["grad." + name] = torch.zeros(p.shape, dtype=p.dtype) if p.grad is None else p.grad
    out["grad.lm_head.weight"] = head.grad
    save_file({k: v.contiguous() for k, v in out.items()}, path)
    norm = sum(float(v.double().pow(2).sum()) for k, v in out.items() if k.startswith("grad.")) ** 0.5
    print(path, f"loss {float(loss.detach()):+.6f}, gradient norm {norm:.5f}, adjoint rms: logits {float(out['g_logits'].pow(2).mean().sqrt()):.3e}, "
          f"final {float(out['g_final'].pow(2).mean().sqrt()):.3e}, embed {float(out['g_embed'].pow(2).mean().sqrt()):.3e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--head", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import json

    layers = a.layers or json.load(open(os.path.join(a.checkpoint, "config.json")))["text_config"]["num_hidden_layers"]
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(a.seed + 1)
    cfg, model, head, stored_f32 = D.load_layers(a.checkpoint, layers, torch.float32)
    ids = torch.randint(0, cfg.vocab_size, (a.tokens,), generator=g)  # the rows of dump_reference_qwen3_5.py at this seed
    pos = D.positions(a.tokens)
    targets = torch.cat([ids[1:], torch.randint(0, cfg.vocab_size, (1,), generator=g)])
    generated = torch.rand(a.tokens, generator=g) < 0.7
    advantages = torch.where(torch.rand(a.tokens, generator=g) < 0.5, torch.tensor(0.9354), torch.tensor(-0.9354))  # a group of 8 with 4 successes
    rows = {"targets": targets, "generated": generated, "advantages": advantages, "k": a.head, "seed": a.seed + 2}
    model = model.float().eval()
    for name, p in model.named_parameters():
        if name in stored_f32:
            p.data = stored_f32[name].clone()
    full = run(model, head.float(), ids, pos, rows, False, os.path.join(a.out, "reference_grads_float32.safetensors"))
    D.keep_stream_fp32(model)
    model = model.to(torch.bfloat16)
    stream = run(model, head.to(torch.bfloat16), ids, pos, rows, True, os.path.join(a.out, "reference_grads_stream_bfloat16.safetensors"))
    # how far the profile's rounding takes the gradients from the fp32 ones
    num = sum(float((stream[k].double() - full[k].double()).pow(2).sum()) for k in full if k.startswith("grad."))
    den = sum(float(full[k].double().pow(2).sum()) for k in full if k.startswith("grad."))
    print(f"the stream profile's gradients against the fp32 run's: rel-L2 {(num / den) ** 0.5:.3e} over all parameters")
    worst = sorted(((float((stream[k].double() - full[k].double()).pow(2).sum() / full[k].double().pow(2).sum().clamp_min(1e-30)) ** 0.5, k) for k in full if k.startswith("grad.")),
                   reverse=True)[:5]
    for r, k in worst:
        print(f"  {k}: rel-L2 {r:.3e}")


if __name__ == "__main__":
    main()
