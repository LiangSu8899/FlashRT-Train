#!/usr/bin/env python3
"""What this box's inter-device transport moves, at the size the engine's reduction needs.

The data-parallel step exchanges the whole gradient set every step: 6,736,578,240 bytes of bf16 for the 805
parameters the π0.5 loss reaches (the engine's own C ABI reports that number, and `test_c_abi` prints it).
Whether the backward can hide that is a property of the fabric, not of the code, so the fabric is measured
on its own: the same NCCL the engine links against, the same all-reduce, at the same size, over N devices,
with the transport the target header says this box needs.

This is a machine fact, not an engine reading: no precision point, no schedule, nothing of the step in it. It
exists because a data-parallel step time is only interpretable against the bytes it must move - the engine's
gradient set is one buffer of the whole model's gradients per step, so the exchange does not shrink when the
per-rank batch does, and "the ranks were waiting on the interconnect" is a claim about this box that has to be
measured on this box.

Usage: python -m torch.distributed.run --nproc-per-node 8 tools/fabric_probe.py --world 8 \
           --sizes 6.7e9 1.7e9 0.2e9 --iters 5 --out fabric.json
"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    ap.add_argument("--sizes", nargs="+", type=float, default=[6.7e9, 1.0e9, 0.1e9])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default="receipts/fabric.json")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    props = torch.cuda.get_device_properties(local)
    report = {"kind": "nccl_fabric", "rank": rank, "world": a.world, "device": props.name,
              "transport": {"NCCL_P2P_LEVEL": os.environ.get("NCCL_P2P_LEVEL", "(unset)"),
                            "NCCL_ALGO": os.environ.get("NCCL_ALGO", "(unset)")},
              "all_reduce": []}
    for nbytes in a.sizes:
        n = int(nbytes // 2)  # bf16, the dtype the engine reduces in
        t = torch.full((n,), 1.0, device=f"cuda:{local}", dtype=torch.bfloat16)
        for _ in range(2):  # the first calls warm the communicator and the topology
            dist.all_reduce(t)
        torch.cuda.synchronize()
        times = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            dist.all_reduce(t)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        med = statistics.median(times)
        # ring all-reduce moves 2*(W-1)/W of the payload through each rank's links
        moved = 2.0 * (a.world - 1) / a.world * n * 2
        report["all_reduce"].append({"bytes": n * 2, "median_ms": round(med, 1), "min_ms": round(min(times), 1),
                                     "max_ms": round(max(times), 1),
                                     "bus_gbytes_per_s": round(moved / (med / 1e3) / 1e9, 2),
                                     "effective_gbytes_per_s": round(n * 2 / (med / 1e3) / 1e9, 2)})
        del t
    dist.barrier()
    if rank == 0:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(report, open(a.out, "w"), indent=1)
        for r in report["all_reduce"]:
            print(f"rank 0 all_reduce {r['bytes']/1e9:.2f} GB: {r['median_ms']:8.1f} ms  "
                  f"bus {r['bus_gbytes_per_s']:6.2f} GB/s  apparent {r['effective_gbytes_per_s']:6.2f} GB/s")
        print(f"wrote {a.out}")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
