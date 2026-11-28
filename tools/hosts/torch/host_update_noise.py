"""Host-vs-host noise of the step-1 AdamW update shape g / (|g| + eps) for selected parameters.

Loads the gradients of the reference dump and of the doubled-batch dump (identical in exact arithmetic) and reports,
per parameter, rel-L2 of the gradients and of the update shapes, and how many update signs differ. Usage:
  python host_update_noise.py <dump_dir> <dup_dir> <substring> [<substring> ...]
"""
import glob, os, sys
import torch
from safetensors import safe_open

dump, dup, needles = sys.argv[1], sys.argv[2], sys.argv[3:]
eps = 1e-8

def load(d, needles):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "grads-*.safetensors"))):
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():
                if any(n in k for n in needles):
                    out[k] = fh.get_tensor(k).float()
    return out

a, b = load(dump, needles), load(dup, needles)
print(f"{'param':90s} {'n':>6s} {'grad rel_l2':>12s} {'upd rel_l2':>11s} {'sign flips':>10s} {'|g|<1e-3 rms':>12s}")
for k in sorted(a):
    if k not in b:
        print(k, "missing in dup"); continue
    g, h = a[k].flatten(), b[k].flatten()
    ug, uh = g / (g.abs() + eps), h / (h.abs() + eps)
    rel_g = ((g - h).norm() / g.norm()).item()
    rel_u = ((ug - uh).norm() / ug.norm()).item()
    flips = int((torch.sign(g) != torch.sign(h)).sum())
    small = int((g.abs() < 1e-3 * g.pow(2).mean().sqrt()).sum())
    print(f"{k[-90:]:90s} {g.numel():6d} {rel_g:12.3e} {rel_u:11.3e} {flips:10d} {small:12d}")
