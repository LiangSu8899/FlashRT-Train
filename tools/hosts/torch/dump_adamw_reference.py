"""One torch.optim.AdamW step on random tensors, saved before and after, for test_adamw_torch.

Fused cases (fused=True, bf16): the training recipe's tiny lr * weight_decay with a clip coefficient applied to the
grads the way clip_grad_norm_ does (bf16 in-place multiply), and a large weight decay at a later step. Foreach cases
(the default implementation when fused is not requested): the recipe on bf16 and on f32 parameters, the clip
coefficient applied as an f32 tensor the way a mixed-dtype clip_grad_norm_ does. Parameters include +0 and -0.

Usage: python tools/hosts/torch/dump_adamw_reference.py OUT_DIR
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file

N = 1 << 22
BETAS = (0.9, 0.95)
EPS = 1e-8
CASES = [
    {"name": "recipe", "lr": 2.5e-5 / 1001, "weight_decay": 1e-10, "step": 1, "clip_coefficient": 0.140625, "fused": True, "dtype": "bfloat16"},
    {"name": "decay", "lr": 1e-3, "weight_decay": 1e-2, "step": 1000, "clip_coefficient": 1.0, "fused": True, "dtype": "bfloat16"},
    {"name": "foreach_bf16", "lr": 2.5e-5 / 1001, "weight_decay": 1e-10, "step": 1, "clip_coefficient": 0.1406251, "fused": False, "dtype": "bfloat16"},
    {"name": "foreach_f32", "lr": 2.5e-5 / 1001, "weight_decay": 1e-10, "step": 1, "clip_coefficient": 0.1406251, "fused": False, "dtype": "float32"},
    {"name": "foreach_bf16_decay", "lr": 1e-3, "weight_decay": 1e-2, "step": 1000, "clip_coefficient": 1.0, "fused": False, "dtype": "bfloat16"},
    {"name": "foreach_f32_decay", "lr": 1e-3, "weight_decay": 1e-2, "step": 1000, "clip_coefficient": 1.0, "fused": False, "dtype": "float32"},
]


def main() -> None:
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device("cuda")
    tensors, meta = {}, {"torch": torch.__version__, "betas": BETAS, "eps": EPS}
    for case in CASES:
        name = case["name"]
        dtype = getattr(torch, case["dtype"])
        param0 = (torch.randn(N, device=device) * 0.05).to(dtype)
        param0[:1000] = 0.0
        param0[1000:2000] = -0.0
        grad0 = (torch.randn(N, device=device) * 2e-3).to(dtype)
        exp_avg0 = (torch.randn(N, device=device) * 2e-4).to(dtype)
        exp_avg_sq0 = (torch.rand(N, device=device) * 4e-8).to(dtype)

        param = torch.nn.Parameter(param0.clone())
        param.grad = grad0.clone()
        if case["clip_coefficient"] != 1.0:
            # fused cases: the all-bf16 clip multiplies by a bf16 coefficient; foreach cases: a mixed-dtype clip's f32 coefficient
            coefficient = torch.tensor(case["clip_coefficient"], dtype=torch.bfloat16 if case["fused"] else torch.float32, device=device)
            torch._foreach_mul_([param.grad], coefficient)
        optimizer = torch.optim.AdamW([param], lr=case["lr"], betas=BETAS, eps=EPS, weight_decay=case["weight_decay"], fused=case["fused"])
        state = optimizer.state[param]
        state["step"] = torch.tensor(float(case["step"] - 1), dtype=torch.float32, device=device)
        state["exp_avg"] = exp_avg0.clone()
        state["exp_avg_sq"] = exp_avg_sq0.clone()
        optimizer.step()
        assert float(state["step"]) == case["step"]

        for key, value in {
            "param0": param0,
            "grad0": grad0,
            "exp_avg0": exp_avg0,
            "exp_avg_sq0": exp_avg_sq0,
            "param1": param.detach(),
            "exp_avg1": state["exp_avg"],
            "exp_avg_sq1": state["exp_avg_sq"],
        }.items():
            tensors[f"{name}.{key}"] = value.contiguous().cpu()
        meta[name] = case
    save_file(tensors, os.path.join(out_dir, "adamw_torch.safetensors"))
    with open(os.path.join(out_dir, "adamw_torch.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {len(tensors)} tensors for {len(CASES)} cases to {out_dir} (torch {torch.__version__})")


if __name__ == "__main__":
    main()
