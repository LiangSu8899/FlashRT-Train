#!/usr/bin/env python3
"""Read the data-parallel step against the one-device step on the same samples, beside measured noise.

Three things have to hold before "the DP step agrees with the single-device step" means anything, and this
script checks them in order:

  1. the launcher must be neutral. `dp_step.py --world 1` runs the same code path with no group and no
     reduction; its gradients and updated parameters are the reference here. The engine's own C++ gate
     (`test_backward_reference` against that dump) is what shows the Python path and the C++ path compute
     the same step - without that, any difference at eight ranks could belong to the harness;
  2. the yardstick must be a measured distribution, not a threshold someone wrote down. The scale used is the
     engine's own accumulation noise on this device: the `self_rel_l2` (one-code perturbation of the host's
     forward) and `algo_rel_l2` (a different GEMM algorithm) columns of Matrix A's M2 gate CSV. A parameter
     whose yardstick reaches 0.5 is noise-dominated and is counted apart, exactly as the native gate does;
  3. the ranks must agree with each other afterwards. Every rank's own digest of the reduced gradients is
     compared with rank 0's: with `shard_optimizer=off` every rank holds every updated parameter, and with it
     on, a rank only updates the byte range it owns - which is the question this reading answers rather than
     assumes.

Usage: python tools/dp_compare.py --control $D/world1_shard_off \
           --dp $D/world8_shard_off $D/world8_shard_on --yardstick $D/control_rows.csv \
           --json $D/dp_comparison.json

where each --dp / --control directory is a `benchmarks/dp_step.py` run, and --yardstick is the gate CSV written
by running the engine's own backward gate over the *control* dump with `FRT_TRAIN_GATE_CSV` set and its
one-code perturbation arm enabled (passing `noperturb` fills those columns with zero and every sigma then
divides by nothing - see docs/USAGE.md 2.5).
"""
import argparse
import csv
import json
import pathlib
import statistics

import torch
from safetensors.torch import load_file


def digests(path):
    doc = json.loads(pathlib.Path(path).read_text())
    rows = doc["digest_rows"]
    if isinstance(rows, dict):
        return {k: (v["grad_digest"], v.get("param_digest")) for k, v in rows.items()}
    return {r["name"]: (r["grad_digest"], r["param_digest"]) for r in rows}


def tensors(dump_dir, index):
    """Every tensor of one shard-set, read shard by shard so the file layout stays the writer's problem."""
    out = {}
    idx = json.loads((pathlib.Path(dump_dir) / index).read_text())
    by_shard = {}
    for name, shard in idx.items():
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        f = load_file(pathlib.Path(dump_dir) / shard)
        for n in names:
            out[n] = f[n]
        del f
    return out


def rel(a, b):
    diff = a.float() - b.float()
    return float(diff.norm() / a.float().norm().clamp_min(1e-30)), float(diff.abs().max())


def pct(values, q):
    """A nearest-rank percentile. statistics.quantile does not exist; statistics.quantiles interpolates
    between ranks, and these numbers are read as "the worst few parameters", so nearest-rank is the honest
    shape and it needs no assumption about the values between two samples."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, help="dp_step.py --world 1 (one device, no group)")
    ap.add_argument("--dp", nargs="+", required=True)
    ap.add_argument("--yardstick", required=True, help="Matrix A's M2 gate CSV on this device")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    control_dir = pathlib.Path(a.control) / "dump"
    ctrl_g = tensors(control_dir, "grads.index.json")
    ctrl_p = tensors(control_dir, "params_step1.index.json")
    ctrl_d = digests(pathlib.Path(a.control) / "rank0" / "rank.json")

    yard = {}
    with open(a.yardstick) as fh:
        for row in csv.DictReader(fh):
            yard[row["name"]] = max(float(row["self_rel_l2"]), float(row["algo_rel_l2"]))
    well = {n for n, v in yard.items() if v < 0.5}

    report = {"reference": {"control_digest_parameters": len(ctrl_d), "control_grad_tensors": len(ctrl_g),
                             "yardstick_csv": a.yardstick, "well_conditioned_parameters": len(well)},
              "settings": {}}
    for d in a.dp:
        p = pathlib.Path(d)
        dp_g = tensors(p / "dump", "grads.index.json")
        dp_p = tensors(p / "dump", "params_step1.index.json")
        rows, beyond, bitwise = [], 0, 0
        for n in sorted(dp_g):
            if n not in ctrl_g:
                continue
            g_rel, g_abs = rel(ctrl_g[n], dp_g[n])
            p_rel, _ = rel(ctrl_p[n], dp_p[n]) if n in ctrl_p and n in dp_p else (None, None)
            eq = bool(torch.equal(ctrl_g[n], dp_g[n]))
            bitwise += eq
            scale = yard.get(n, 0.0)
            sigma = g_rel / scale if scale > 0 else None
            if n in well and scale > 0 and g_rel > 2 * scale + 1e-2:
                beyond += 1
            rows.append({"name": n, "grad_rel_l2": g_rel, "grad_max_abs": g_abs, "param_rel_l2": p_rel,
                         "bitwise_grad": eq, "sigma_vs_engine_own_noise": sigma, "yardstick": scale})
        rels = [r["grad_rel_l2"] for r in rows]
        sig = [r["sigma_vs_engine_own_noise"] for r in rows if r["sigma_vs_engine_own_noise"] is not None]
        prels = [r["param_rel_l2"] for r in rows if r["param_rel_l2"] is not None]
        ranks = [json.loads(f.read_text()) for f in sorted((p).glob("rank*/rank.json"))]
        base = {r["name"]: r["grad_digest"] for r in ranks[0]["digest_rows"]} if ranks else {}
        agree = sum(1 for doc in ranks[1:]
                    if all(base.get(r["name"]) == r["grad_digest"] for r in doc["digest_rows"])) if ranks else 0
        base_p = {r["name"]: r["param_digest"] for r in ranks[0]["digest_rows"]} if ranks else {}
        agree_p = sum(1 for doc in ranks[1:]
                      if all(base_p.get(r["name"]) == r["param_digest"] for r in doc["digest_rows"])) if ranks else 0
        report["settings"][p.name] = {
            "grads_bitwise_equal_to_one_device": bitwise, "of": len(rows),
            "grad_rel_l2": {"median": statistics.median(rels), "p90": pct(rels, 0.9), "p99": pct(rels, 0.99),
                             "max": max(rels)},
            "param_rel_l2": {"median": statistics.median(prels), "p90": pct(prels, 0.9), "p99": pct(prels, 0.99),
                              "max": max(prels)} if prels else None,
            "in_sigma_of_the_engines_own_noise": ({"median": statistics.median(sig), "p90": pct(sig, 0.9),
                                                   "p99": pct(sig, 0.99), "max": max(sig)} if sig else None),
            "well_conditioned_beyond_2_sigma_plus_1e-2": beyond,
            "ranks": {"count": len(ranks), "grad_digests_matching_rank0": agree, "of": max(0, len(ranks) - 1),
                       "param_digests_matching_rank0": agree_p,
                       "per_rank_median_ms": [round(r["timed_median_ms"], 1) for r in ranks],
                       "step1_losses": [r["step1_loss_mean"] for r in ranks],
                       "step1_grad_total_norms": [r["step1_grad_total_norm"] for r in ranks]},
            "twenty_furthest_parameters": sorted(rows, key=lambda r: -(r["grad_rel_l2"]))[:20],
        }
    pathlib.Path(a.json).write_text(json.dumps(report, indent=1))
    for label, v in report["settings"].items():
        print(f"{label}: grads bitwise equal to one device {v['grads_bitwise_equal_to_one_device']}/{v['of']}; "
              f"grad rel-L2 median {v['grad_rel_l2']['median']:.3e} p99 {v['grad_rel_l2']['p99']:.3e} "
              f"max {v['grad_rel_l2']['max']:.3e}; in sigma of the engine's own noise "
              f"{json.dumps(v['in_sigma_of_the_engines_own_noise'])}; well-conditioned beyond 2 sigma + 1e-2: "
              f"{v['well_conditioned_beyond_2_sigma_plus_1e-2']}")
        r = v["ranks"]
        print(f"   ranks {r['count']}: grad digests matching rank 0 {r['grad_digests_matching_rank0']}/{r['of']}, "
              f"param digests matching {r['param_digests_matching_rank0']}/{r['of']}; "
              f"per-rank ms {r['per_rank_median_ms']}")
    print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
