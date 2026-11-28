"""The on-policy update's own arithmetic in the engine against a tensor framework's evaluation of the same expressions.

A loop without a framework forms its loss in the engine (`Trainer.flow_log_prob`, `Trainer.flow_ppo_backward`,
`native.ValueHead`, `Trainer.images_to_model`). The engine states that arithmetic operation by operation, each rounded
on its own in fp32 in the order a framework evaluates the expression. This tool holds it to that: the same inputs
through torch on the same device (the expressions written out below, the gradient by autograd) and through the engine,
compared bit for bit, signed zeros included:

  * a view's pixels as the model's images;
  * a transition's log-probability, element by element and summed, with the rows read in place and through an index;
  * the clipped surrogate's gradient at the velocity, on a batch that holds ties (a ratio of exactly 1), both clipped
    sides, zero advantages and zero weights, at several sizes of the scored part and scales;
  * the critic's clipped Huber loss and its gradient at the value.

Each has a control that must differ (one operand moved by one unit in the last place). The critic's network (its
products, its optimizer) is compared as a reading, not bit for bit: the engine runs one algorithm per layer whatever
the row count, a framework's library picks by shape.

    PYTHONPATH=<repo> FRT_TRAIN_LIB=build/libflashrt_train.so python tools/pi05/policy_update_check.py --checkpoint model.safetensors
"""

import argparse
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flashrt_train import device, native  # noqa: E402

HORIZON, ACTION_DIM = 10, 32


def bits(t):
    t = t.detach().contiguous().view(-1)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).cpu().numpy().view(np.uint16)
    return t.cpu().numpy().view(np.uint32)


def differing(got: np.ndarray, want: torch.Tensor) -> int:
    kind = np.uint32 if want.dtype == torch.float32 else np.uint16
    return int((np.ascontiguousarray(got).reshape(-1).view(kind) != bits(want)).sum())


# ---- the host framework's form of every expression ----

def host_images(views, dev):
    x = torch.from_numpy(np.ascontiguousarray(views)).to(dev)
    return (x.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(torch.bfloat16).contiguous()


def host_elements(v, x, x_next, a, b, s, base, horizon, dims):
    mean = a[:, None, None] * x + b[:, None, None] * v
    z = (x_next - mean) / s[:, None, None]
    lp = base[:, None, None] - 0.5 * z * z
    return lp[:, :horizon, :dims]


def host_joint(elements):
    flat = elements.reshape(elements.shape[0], -1)
    while flat.shape[1] > 1:
        n = flat.shape[1]
        pairs = flat[:, 0: n - n % 2: 2] + flat[:, 1::2]
        flat = torch.cat([pairs, flat[:, n - 1:]], dim=1) if n % 2 else pairs
    return flat[:, 0]


def host_surrogate(logp, old, advantage, clip):
    ratio = torch.exp(logp - old)
    unclipped = -advantage * ratio
    clipped = -advantage * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    return torch.max(unclipped, clipped), unclipped, clipped


def host_huber(error, delta):
    return torch.where(error.abs() < delta, 0.5 * error * error, delta * (error.abs() - 0.5 * delta))


def host_value_loss(value, old, returns, clip, delta):
    held = old + (value - old).clamp(-clip, clip)
    return torch.max(host_huber(returns - value, delta), host_huber(returns - held, delta))


def base_of(s: np.ndarray) -> np.ndarray:
    """(-log s) - log(2 pi) / 2 in fp32: the logarithm in double and rounded, the subtraction in fp32."""
    return (-np.log(s.astype(np.float64))).astype(np.float32) - np.float32(0.5 * math.log(2.0 * math.pi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda", args.device)
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):  # the framework's fp32 products in fp32 (some builds default to TF32)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
    trainer = native.Trainer(args.checkpoint, objective="policy", gemm_algo="invariant", suffix_len=HORIZON, frozen=["paligemma."], optimizer=False,
                             device=args.device, arena_bytes=6 << 30)
    rng = np.random.default_rng(args.seed)
    failures = []

    def report(name, bad, total, control=None):
        ok = bad == 0 and (control is None or control > 0)
        if not ok:
            failures.append(name)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {bad} of {total} values differ" + (f"; control differs in {control}" if control is not None else ""),
              flush=True)

    # ---- pixels ----
    views = rng.integers(0, 256, size=(3, 224, 224, 3), dtype=np.uint8)
    views[0].reshape(-1)[:256] = np.arange(256, dtype=np.uint8)  # every value once at least
    want = host_images(views, dev)
    out = device.Array(trainer, (3, 3, 224, 224), device.BF16)
    trainer.images_to_model(device.from_numpy(trainer, views), out, 3, 224, 224)
    got = out.numpy()
    control = differing(got, host_images(views ^ 1, dev))
    report("pixels to the model's images", differing(got, want), want.numel(), control)

    # ---- a store of transitions ----
    n, store = args.rows, args.rows * 2
    shape = (store, HORIZON, ACTION_DIM)
    x_h = rng.standard_normal(shape, dtype=np.float32)
    v_h = rng.standard_normal(shape, dtype=np.float32)
    steps_s = np.asarray([0.31, 0.22, 0.17, 0.11, 0.05], dtype=np.float32)
    steps_a = np.asarray([0.97, 0.98, 0.99, 0.995, 0.999], dtype=np.float32)
    steps_b = np.asarray([-0.21, -0.2, -0.19, -0.205, -0.2], dtype=np.float32)
    k = rng.integers(0, 5, size=store)
    a_h, b_h, s_h = steps_a[k], steps_b[k], steps_s[k]
    base_h = base_of(s_h)
    eps = rng.standard_normal(shape, dtype=np.float32)
    x_next_h = (a_h[:, None, None] * x_h + b_h[:, None, None] * v_h) + s_h[:, None, None] * eps
    coef_h = np.stack([a_h, b_h, s_h, base_h], axis=1).astype(np.float32)
    t = {name: torch.from_numpy(arr).to(dev) for name, arr in (("x", x_h), ("v", v_h), ("x_next", x_next_h), ("a", a_h), ("b", b_h), ("s", s_h),
                                                            ("base", base_h))}
    e = {name: device.from_numpy(trainer, arr) for name, arr in (("x", x_h), ("v", v_h), ("x_next", x_next_h), ("coef", coef_h))}

    for horizon, dims in ((10, 7), (HORIZON, ACTION_DIM), (1, 1), (3, 5)):
        want_el = host_elements(t["v"], t["x"], t["x_next"], t["a"], t["b"], t["s"], t["base"], horizon, dims)
        want_joint = host_joint(want_el)
        el, joint = device.Array(trainer, (store, horizon, dims)), device.Array(trainer, (store,))
        trainer.flow_log_prob(e["v"], e["x"], e["x_next"], e["coef"], store, horizon=horizon, dims=dims, elements=el, log_prob=joint)
        moved = x_next_h.copy()
        moved.view(np.uint32)[:] ^= 1
        el_c = device.Array(trainer, (store, horizon, dims))
        trainer.flow_log_prob(e["v"], e["x"], device.from_numpy(trainer, moved), e["coef"], store, horizon=horizon, dims=dims, elements=el_c)
        report(f"log-probability elements, scored part {horizon} x {dims}", differing(el.numpy(), want_el), want_el.numel(),
               differing(el_c.numpy(), want_el))
        report(f"log-probability, summed pair by pair, {horizon} x {dims}", differing(joint.numpy(), want_joint), want_joint.numel())

    # ---- the surrogate's gradient at the velocity, rows through an index ----
    horizon, dims = 10, 7
    idx_h = rng.permutation(store)[:n].astype(np.int64)
    idx_t, idx_e = torch.from_numpy(idx_h).to(dev), device.from_numpy(trainer, idx_h)
    old_all = host_joint(host_elements(t["v"], t["x"], t["x_next"], t["a"], t["b"], t["s"], t["base"], horizon, dims))
    # the update's velocity: the rollout's on a third of the rows (a ratio of exactly 1), moved a little or a lot on the others
    kind = rng.integers(0, 3, size=n)
    shift = np.where(kind == 0, 0.0, np.where(kind == 1, 1e-3, 3e-2)).astype(np.float32)
    v_new_h = v_h[idx_h] + shift[:, None, None] * rng.standard_normal((n, HORIZON, ACTION_DIM), dtype=np.float32)
    adv_h = rng.standard_normal(store, dtype=np.float32)
    adv_h[rng.integers(0, store, size=store // 8)] = 0.0
    adv_h[rng.integers(0, store, size=store // 16)] = -0.0
    weight_h = rng.uniform(0.5, 8.0, size=store).astype(np.float32)
    weight_h[rng.integers(0, store, size=store // 16)] = 0.0
    adv_t, weight_t = torch.from_numpy(adv_h).to(dev), torch.from_numpy(weight_h).to(dev)
    x_rows_e = e["x"].take(idx_e)
    v_new_e = device.from_numpy(trainer, v_new_h)
    stores = {"old": device.from_numpy(trainer, old_all.cpu().numpy()), "adv": device.from_numpy(trainer, adv_h),
              "weight": device.from_numpy(trainer, weight_h)}
    for clip, global_batch, world in ((0.2, 256, 1), (0.2, 96, 1), (0.1, 256, 2), (0.3, 1000, 1)):
        leaf = torch.from_numpy(v_new_h).to(dev).requires_grad_(True)
        logp = host_joint(host_elements(leaf, t["x"][idx_t], t["x_next"][idx_t], t["a"][idx_t], t["b"][idx_t], t["s"][idx_t], t["base"][idx_t],
                                        horizon, dims))
        per, unclipped, clipped = host_surrogate(logp, old_all[idx_t], adv_t[idx_t], clip)
        loss = (per * weight_t[idx_t]).sum() / global_batch
        (loss if world == 1 else loss * world).backward()
        # the factor on the sum of the losses, as the framework's backward forms it: 1 (times the world), times 1 / batch
        scale = np.float32(world) * (np.float32(1.0) / np.float32(global_batch))
        cot, stats = device.Array(trainer, (n, HORIZON, ACTION_DIM)), device.Array(trainer, (n, 3))
        trainer.flow_ppo_backward(v_new_e, x_rows_e, e["x_next"], e["coef"], stores["old"], stores["adv"], stores["weight"], n, cot,
                                  horizon=horizon, dims=dims, clip=clip, scale=float(scale), rows=idx_e, stats=stats)
        got, st = cot.numpy(), stats.numpy()
        cot_c = device.Array(trainer, (n, HORIZON, ACTION_DIM))
        trainer.flow_ppo_backward(v_new_e, x_rows_e, e["x_next"], e["coef"], stores["old"], stores["adv"], stores["weight"], n, cot_c,
                                  horizon=horizon, dims=dims, clip=clip, scale=float(np.nextafter(scale, np.float32(1.0))), rows=idx_e)
        with torch.no_grad():
            ties = int((unclipped == clipped).sum())
            sides = int((unclipped < clipped).sum())
            want_stats = torch.stack([per * weight_t[idx_t], (unclipped < clipped).float(), old_all[idx_t] - logp], dim=1)
        report(f"surrogate gradient at v, clip {clip}, batch {global_batch}, world {world} ({ties} ties, {sides} clipped of {n})",
               differing(got, leaf.grad), leaf.grad.numel(), differing(cot_c.numpy(), leaf.grad))
        report("  its per-decision readings (loss, clipped, old - new)", differing(st, want_stats), want_stats.numel())

    # ---- the critic's loss and its gradient at the value ----
    value_h = rng.standard_normal(n, dtype=np.float32) * 2.0
    old_v_h = (value_h + rng.standard_normal(n, dtype=np.float32) * 0.3).astype(np.float32)
    old_v_h[: n // 6] = value_h[: n // 6]  # a value that did not move: the two branches tie
    ret_h = rng.standard_normal(n, dtype=np.float32) * 6.0
    ret_h[n // 6: n // 4] = value_h[n // 6: n // 4]  # zero error
    w_h = rng.uniform(0.5, 8.0, size=n).astype(np.float32)
    for clip, delta, global_batch in ((0.2, 10.0, 256), (0.2, 1.0, 96), (0.05, 3.0, 64)):
        value = torch.from_numpy(value_h).to(dev).requires_grad_(True)
        old_v, ret, w = (torch.from_numpy(a).to(dev) for a in (old_v_h, ret_h, w_h))
        per = host_value_loss(value, old_v, ret, clip, delta)
        ((per * w).sum() / global_batch).backward()
        scale = np.float32(1.0) / np.float32(global_batch)
        g = np.empty(n, dtype=np.float32)
        stats = np.empty(n, dtype=np.float32)
        _clipped_huber(trainer, value_h, old_v_h, ret_h, w_h, clip, delta, float(scale), g, stats)
        g_c = np.empty(n, dtype=np.float32)
        _clipped_huber(trainer, value_h, old_v_h, ret_h, w_h, clip, delta, float(np.nextafter(scale, np.float32(1.0))), g_c, np.empty(n, dtype=np.float32))
        want_g = value.grad + 0.0  # the bias's sum starts from zero: a negative zero comes out positive
        report(f"value loss gradient at the value, clip {clip}, delta {delta}, batch {global_batch}", differing(g + np.float32(0.0), want_g), n,
               differing(g_c + np.float32(0.0), want_g))
        report("  its per-decision loss", differing(stats, (per * w).detach()), n)

    # ---- the critic's network: a reading ----
    dim, hidden = trainer.policy_feature_dim(), (1024, 512, 256)
    torch.manual_seed(args.seed)
    layers, last = [], dim
    for width in hidden:
        layers += [torch.nn.Linear(last, width), torch.nn.ReLU()]
        last = width
    layers.append(torch.nn.Linear(last, 1))
    net = torch.nn.Sequential(*layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    init = [p.detach().cpu().numpy() for p in net.parameters()]
    head = native.ValueHead(trainer, dim, hidden, init, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, max_grad_norm=1.0)
    rows = 512
    feat_h = rng.standard_normal((rows, dim), dtype=np.float32) * 0.5
    feat_t, feat_e = torch.from_numpy(feat_h).to(dev), device.from_numpy(trainer, feat_h)
    with torch.no_grad():
        want_values = net(feat_t).squeeze(-1)
    values_e = device.Array(trainer, (rows,))
    head.values(feat_e, rows, values_e)
    whole = values_e.numpy()
    # a row's value alone, in a short batch, through an index: the same bits
    parts = np.empty(rows, dtype=np.float32)
    one = device.Array(trainer, (1,))
    for r in range(0, 16):
        head.values(feat_e[r:r + 1], 1, one)
        parts[r] = one.numpy()[0]
    order = rng.permutation(rows).astype(np.int64)
    picked = device.Array(trainer, (rows,))
    head.values(feat_e, rows, picked, rows=device.from_numpy(trainer, order))
    report("critic: a row's value alone against the same row among 512", int((parts[:16].view(np.uint32) != whole[:16].view(np.uint32)).sum()), 16)
    report("critic: rows through an index against the rows in place", int((picked.numpy().view(np.uint32) != whole[order].view(np.uint32)).sum()), rows)
    gap = np.abs(whole - want_values.cpu().numpy())
    print(f"critic values against the framework's network: {int((whole.view(np.uint32) != bits(want_values)).sum())} of {rows} differ, "
          f"largest difference {gap.max():.3e} at values of rms {float(want_values.pow(2).mean().sqrt()):.3e}", flush=True)
    # three optimizer steps, each accumulated over two micro-batches
    old_values = device.from_numpy(trainer, whole)
    ret_h = (whole + rng.standard_normal(rows, dtype=np.float32)).astype(np.float32)
    w_h = rng.uniform(0.5, 4.0, size=rows).astype(np.float32)
    ret_e, w_e = device.from_numpy(trainer, ret_h), device.from_numpy(trainer, w_h)
    ret_t, w_t, old_t = torch.from_numpy(ret_h).to(dev), torch.from_numpy(w_h).to(dev), want_values.clone()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        head.zero_gradients()
        for lo in range(0, 128, 64):
            sl = slice(step * 128 + lo, step * 128 + lo + 64)
            per = host_value_loss(net(feat_t[sl]).squeeze(-1), old_t[sl], ret_t[sl], 0.2, 10.0)
            ((per * w_t[sl]).sum() / 128).backward()
            head.backward(feat_e[sl], old_values[sl], ret_e[sl], w_e[sl], 64, clip=0.2, delta=10.0, scale=1.0 / 128)
        host_norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        opt.step()
        norm = head.step(1e-4)
        now = head.read()
        worst = max(float(np.abs(a - p.detach().cpu().numpy()).max()) for a, p in zip(now, net.parameters()))
        moved = max(float(np.abs(p.detach().cpu().numpy() - a0).max()) for a0, p in zip(init, net.parameters()))
        print(f"critic step {step + 1}: gradient norm {norm:.6f} (framework {host_norm:.6f}); parameters differ from the framework's by at most "
              f"{worst:.3e}, the step itself moved them by up to {moved:.3e}", flush=True)
    print("POLICY_UPDATE " + ("PASS" if not failures else "FAIL: " + "; ".join(failures)), flush=True)
    return 1 if failures else 0


def _clipped_huber(trainer, value, old, returns, weight, clip, delta, scale, g_out, stats_out):
    """The value loss's kernel on host arrays, through a one-layer head whose output is the value itself: a weight of one
    and no bias on a feature that is the value."""
    n = value.shape[0]
    head = native.ValueHead(trainer, 1, (), [np.ones((1, 1), dtype=np.float32), np.zeros((1,), dtype=np.float32)], max_grad_norm=0.0)
    feat = device.from_numpy(trainer, value.reshape(n, 1))
    stats = device.Array(trainer, (n,))
    arrays = [device.from_numpy(trainer, a) for a in (old, returns, weight)]
    # the gradient at the value, row by row: with one row a call, d weight = g * value and d bias = g
    for r in range(n):
        head.zero_gradients()
        head.backward(feat[r:r + 1], arrays[0][r:r + 1], arrays[1][r:r + 1], arrays[2][r:r + 1], 1, clip=clip, delta=delta, scale=scale,
                      stats=stats[r:r + 1])
        g_out[r] = head.read(native.ValueHead.GRADIENT)[1][0]
    stats_out[:] = stats.numpy()


if __name__ == "__main__":
    sys.exit(main())
