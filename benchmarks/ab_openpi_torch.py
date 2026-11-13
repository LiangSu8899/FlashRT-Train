"""Same-window interleaved A/B: the openpi PyTorch host in its training forms against the engine, on one GPU.

Every round runs each arm once as its own process over the whole batch envelope: the host with gradient
checkpointing on (its trainer's form), the engine, the host with checkpointing off; odd rounds run the arms in the
reverse order. One arm is tools/bench_host_openpi.py (TF32 on as its constructor sets it, foreach AdamW, clip 1.0) or
tests/bench_step (--activation-budget-gib auto) with the host's synthetic prompt pattern. Medians per arm and batch are
taken over the timed steps of all rounds; the ratio host / engine is reported per form and batch.

The experiment is confirmed from the arms' own headers before any number is printed: the engine's build commit, its
CUDA architectures and the SASS version its kernels loaded as (native code for this device, not PTX JIT), the host's
gradient checkpointing flags. The device is listed before, between and after the arms (other compute processes,
memory in use while no arm runs) and sampled during every arm (SM clock, power, temperature, throttle reasons).

Usage:
  python benchmarks/ab_openpi_torch.py --checkpoint $CKPT --engine-bin build/tests/bench_step --target cuda_sm90 \
      --batches 1 4 8 16 32 --rounds 3 --steps 6 --warmup 2 --out ab_dir [--nvsmi-index 0]

Prints, besides the log:
  verifier device: target=<id> arch=<sm_xx> sm_mhz=<N> power_w=<N> temp_c=<N> throttled=<true|false>
  verifier host_matrix: host=openpi_pytorch form=<gc_on|gc_off> target=<id> engine=<commit> host_ms=<x> engine_ms=<y> \
      interleaved=true batch=<b>
  verifier experiment: target=<id> engine=<commit> path=<name> fallback_ops=<N> device_other_processes=<N> \
      interleaved=true
"""

import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUERY = "clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.gpu,memory.used"
SW_POWER_CAP = 0x4
IDLE = 0x1


def nvsmi(*args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True).stdout


def idle_listing(index):
    """Other compute processes and memory in use while no arm of ours runs."""
    apps = [
        line
        for line in nvsmi(
            "--query-compute-apps=pid,used_memory", "--format=csv,noheader", "-i", str(index)
        ).splitlines()
        if line.strip()
    ]
    used = float(nvsmi("--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(index)).strip() or 0)
    return {"compute_apps": apps, "memory_used_mib": used}


class Sampler:
    def __init__(self, index):
        self.index, self.rows, self.stop = index, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            out = nvsmi(f"--query-gpu={QUERY}", "--format=csv,noheader,nounits", "-i", str(self.index)).strip()
            try:
                sm, power, temp, reasons, util, mem = [x.strip() for x in out.split(",")]
                self.rows.append(
                    {
                        "sm": float(sm),
                        "power": float(power),
                        "temp": float(temp),
                        "reasons": int(reasons, 16),
                        "util": float(util),
                        "mem": float(mem),
                    }
                )
            except ValueError:
                pass
            time.sleep(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        busy = [r for r in self.rows if r["util"] >= 50]  # the arm's compute, not its checkpoint loading
        if not busy:
            return {}
        reasons = 0
        for r in busy:
            reasons |= r["reasons"]
        return {
            "samples": len(busy),
            "sm_mhz": statistics.median(r["sm"] for r in busy),
            "sm_mhz_min": min(r["sm"] for r in busy),
            "power_w": statistics.median(r["power"] for r in busy),
            "temp_c": max(r["temp"] for r in busy),
            # the device's own memory while the arm computed: the engine prints no framework peak counter,
            # so this is the footprint reading for it (additive field, the A/B logic does not use it)
            "mem_gib_max": max(r["mem"] for r in busy) / 1024.0,
            "reasons_or": f"0x{reasons:x}",
            "sw_power_cap": bool(reasons & SW_POWER_CAP),
            "other_throttle": bool(reasons & ~(SW_POWER_CAP | IDLE)),
        }


def run_arm(name, cmd, env, log_dir, index, round_):
    log = log_dir / f"r{round_}_{name}.log"
    before = idle_listing(index)
    with Sampler(index) as sampler, open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    text = log.read_text()
    return {
        "name": name,
        "round": round_,
        "rc": rc,
        "log": str(log),
        "text": text,
        "device": sampler.summary(),
        "idle_before": before,
    }


def parse_host(text):
    steps, oom = {}, set()
    for m in re.finditer(r"^batch (\d+) step (\d+): ([\d.]+) ms loss [-\d.e]+(\s+\(warmup\))?$", text, re.M):
        if not m.group(4):
            steps.setdefault(int(m.group(1)), []).append(float(m.group(3)))
    for m in re.finditer(r"^batch (\d+): out of memory", text, re.M):
        oom.add(int(m.group(1)))
    gc = re.search(r"gradient checkpointing (\{[^}]*\})", text)
    return steps, oom, gc.group(1) if gc else None


def parse_engine(text, warmup):
    steps = []
    for m in re.finditer(r"^step (\d+): loss [-\d.e]+ total ([\d.]+) ms", text, re.M):
        if int(m.group(1)) >= warmup:
            steps.append(float(m.group(2)))
    header = re.search(
        r"^engine build: commit=(\S+) dirty=(\d) cuda_archs=(\S+) .*cc=(sm_\d+) sass=(sm_\d+) .*native=(\w+)",
        text,
        re.M,
    )
    oom = bool(re.search(r"out of memory|cudaErrorMemoryAllocation|arena", text, re.I)) and not steps
    return steps, header, oom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--target", required=True, help="the campaign's target id, e.g. cuda_sm90")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--forms", nargs="+", default=["gc_on", "gc_off"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6, help="timed steps per arm and batch")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--nvsmi-index", type=int, default=None, help="nvidia-smi index of the device (default: CUDA_VISIBLE_DEVICES)"
    )
    ap.add_argument("--engine-env", default="", help="extra KEY=VALUE,... for the engine arm (the form is set below)")
    ap.add_argument(
        "--engine-ref",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="another engine build timed in the same window (e.g. the parent commit); its commit is recorded, "
        "not required to be the repository's, and it is read against the engine arm, not the host",
    )
    ap.add_argument(
        "--ref-batches",
        type=int,
        nargs="+",
        default=None,
        help="the batches the reference engines run (default: all); the engine arm always runs the whole envelope",
    )
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = (
        args.nvsmi_index
        if args.nvsmi_index is not None
        else int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    )
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    listing_before = nvsmi()
    print(listing_before)
    print(f"device listing before the window (nvidia-smi index {index}): {json.dumps(idle_listing(index))}")
    engine_env = dict(
        os.environ,
        FRT_TRAIN_OBJECTIVE="flow_matching",
        FRT_TRAIN_PROFILE="openpi_bf16",
        FRT_TRAIN_ADAMW="foreach",
        FRT_TRAIN_TEXT_TOKENS="200",
        FRT_TRAIN_MAX_GRAD_NORM="1",
    )
    for kv in filter(None, args.engine_env.split(",")):
        k, v = kv.split("=", 1)
        engine_env[k] = v
    host_env = dict(os.environ)

    def host_cmd(form):
        cmd = [
            sys.executable,
            str(ROOT / "tools/bench_host_openpi.py"),
            "--checkpoint",
            args.checkpoint,
            "--batch",
            *map(str, args.batches),
            "--steps",
            str(args.steps),
            "--warmup",
            str(args.warmup),
        ]
        return cmd + (["--no-gradient-checkpointing"] if form == "gc_off" else [])

    arms = []
    engines = [("engine", args.engine_bin)] + [tuple(r.split("=", 1)) for r in args.engine_ref]
    engine_oom_at = {}
    for r in range(args.rounds):
        order = [f"host_{args.forms[0]}", "engine", *[f"host_{f}" for f in args.forms[1:]]]
        if r % 2:
            order = order[::-1]
        for name in order:
            if name == "engine":
                for label, binary in engines if r % 2 == 0 else engines[::-1]:
                    for b in args.batches:
                        if engine_oom_at.get(label) is not None and b >= engine_oom_at[label]:
                            continue
                        if label != "engine" and args.ref_batches is not None and b not in args.ref_batches:
                            continue
                        cmd = [
                            str(pathlib.Path(binary).resolve()),
                            args.checkpoint,
                            str(b),
                            str(args.steps + args.warmup),
                            str(args.warmup),
                            "--activation-budget-gib",
                            "auto",
                            "--text-valid-base",
                            "160",
                        ]
                        arm_name = f"engine_b{b}" if label == "engine" else f"ref_{label}_b{b}"
                        a = run_arm(arm_name, cmd, engine_env, out, index, r)
                        a["batch"], a["engine_label"] = b, label
                        arms.append(a)
                        steps, header, oom = parse_engine(a["text"], args.warmup)
                        if a["rc"] != 0 and not steps:
                            engine_oom_at[label] = b
                        print(
                            f"round {r} {arm_name}: rc {a['rc']} "
                            f"median {statistics.median(steps) if steps else float('nan'):.1f} ms "
                            f"device {a['device']}",
                            flush=True,
                        )
            else:
                form = name[len("host_") :]
                a = run_arm(name, host_cmd(form), host_env, out, index, r)
                a["form"] = form
                arms.append(a)
                steps, oom, gc = parse_host(a["text"])
                print(
                    f"round {r} {name}: rc {a['rc']} "
                    f"medians {{{', '.join(f'{b}: {statistics.median(v):.1f}' for b, v in steps.items())}}}"
                    f" oom {sorted(oom)} device {a['device']}",
                    flush=True,
                )
    listing_after = nvsmi()
    print(listing_after)
    print(f"device listing after the window (nvidia-smi index {index}): {json.dumps(idle_listing(index))}")

    # ---- confirm the experiment before reading any number
    problems = []
    engine_commits = set()
    ref_commits = {}
    for a in arms:
        if "engine_label" in a:
            steps, header, oom = parse_engine(a["text"], args.warmup)
            if header is None:
                problems.append(f"{a['log']}: no engine build header")
                continue
            if a["engine_label"] != "engine":
                ref_commits[a["engine_label"]] = header.group(1)
                if header.group(6) != "true" or header.group(2) != "0":
                    problems.append(f"{a['log']}: reference engine not native or built with uncommitted changes")
                continue
            engine_commits.add(header.group(1))
            if header.group(6) != "true":
                problems.append(f"{a['log']}: kernels not native ({header.group(4)} device, {header.group(5)} loaded)")
            if header.group(2) != "0":
                problems.append(f"{a['log']}: engine built with uncommitted changes")
            if not header.group(1).startswith(commit):
                problems.append(f"{a['log']}: engine built from {header.group(1)}, the repository is at {commit}")
        else:
            steps, oom, gc = parse_host(a["text"])
            want_on = a["form"] == "gc_on"
            if gc is None or (("'model': True" in gc) != want_on) or (("'vision_tower': True" in gc) != want_on):
                problems.append(f"{a['log']}: host gradient checkpointing flags {gc} do not match form {a['form']}")
    others = 0
    for a in arms:
        idle = a["idle_before"]
        others = max(others, len(idle["compute_apps"]) + (1 if idle["memory_used_mib"] > 1024 else 0))
    path = "engine:bench_step(native,auto-activation-budget)|host:bench_host_openpi(" + "+".join(args.forms) + ")"
    print(f"experiment confirmed: {not problems}; problems: {problems}")

    # ---- readings
    dev = [a["device"] for a in arms if a["device"]]
    sm = statistics.median(d["sm_mhz"] for d in dev)
    power = statistics.median(d["power_w"] for d in dev)
    temp = max(d["temp_c"] for d in dev)
    throttled = any(d["sw_power_cap"] or d["other_throttle"] for d in dev)
    print("per-arm device (median SM MHz, min, power W, max temp C, throttle reasons ORed):")
    for a in arms:
        d = a["device"]
        if d:
            print(
                f"  r{a['round']} {a['name']:14s} sm {d['sm_mhz']:.0f} (min {d['sm_mhz_min']:.0f}) "
                f"power {d['power_w']:.0f} "
                f"temp {d['temp_c']:.0f} reasons {d['reasons_or']}"
            )
    engine_steps, host_steps, host_oom, ref_steps = {}, {}, {}, {}
    for a in arms:
        if a.get("engine_label") == "engine":
            engine_steps.setdefault(a["batch"], []).extend(parse_engine(a["text"], args.warmup)[0])
        elif "engine_label" in a:
            ref_steps.setdefault((a["engine_label"], a["batch"]), []).extend(parse_engine(a["text"], args.warmup)[0])
        else:
            steps, oom, _ = parse_host(a["text"])
            for b, v in steps.items():
                host_steps.setdefault((a["form"], b), []).extend(v)
            for b in oom:
                host_oom.setdefault(a["form"], set()).add(b)
    rows = []
    print(
        f"{'batch':>5s} {'engine ms':>10s} " + " ".join(f"{'host ' + f + ' ms':>16s} {'ratio':>6s}" for f in args.forms)
    )
    for b in args.batches:
        e = statistics.median(engine_steps[b]) if engine_steps.get(b) else None
        row = {"batch": b, "engine_ms": e, "engine_steps": len(engine_steps.get(b, []))}
        cells = []
        for f in args.forms:
            h = statistics.median(host_steps[(f, b)]) if host_steps.get((f, b)) else None
            row[f"host_{f}_ms"] = h
            row[f"host_{f}_oom"] = b in host_oom.get(f, set())
            row[f"ratio_{f}"] = h / e if (h and e) else None
            cells.append(
                f"{(f'{h:.1f}' if h else ('OOM' if row[f'host_{f}_oom'] else '-')):>16s} "
                f"{(f'{h / e:.2f}' if (h and e) else '-'):>6s}"
            )
        rows.append(row)
        print(
            f"{b:5d} {(f'{e:.1f}' if e else ('OOM' if b >= engine_oom_at.get('engine', 1 << 30) else '-')):>10s} "
            + " ".join(cells)
        )
        for label, _ in engines[1:]:
            v = ref_steps.get((label, b))
            ref = statistics.median(v) if v else None
            row[f"ref_{label}_ms"] = ref
            row[f"ref_{label}_over_engine"] = ref / e if (ref and e) else None
    for label, _ in engines[1:]:
        print(
            f"reference engine {label} (commit {ref_commits.get(label, '?')[:12]}) against the engine arm, same window:"
        )
        for row in rows:
            ref, e = row.get(f"ref_{label}_ms"), row["engine_ms"]
            print(
                f"  batch {row['batch']:3d}: {label} {(f'{ref:.1f}' if ref else '-'):>8s} ms, engine "
                f"{(f'{e:.1f}' if e else '-'):>8s} ms, {label} / engine {(f'{ref / e:.3f}' if (ref and e) else '-')}"
            )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "target": args.target,
                "rows": rows,
                "problems": problems,
                "device_other_processes": others,
                "arms": [{k: v for k, v in a.items() if k != "text"} for a in arms],
            },
            indent=1,
        )
    )
    engine_id = sorted(engine_commits)[0][:12] if len(engine_commits) == 1 else "mixed"
    arch = "sm_" + "".join(
        re.findall(r"\d", nvsmi("--query-gpu=compute_cap", "--format=csv,noheader", "-i", str(index)).strip())
    )
    print(
        f"verifier device: target={args.target} arch={arch} sm_mhz={sm:.0f} power_w={power:.0f} temp_c={temp:.0f} "
        f"throttled={'true' if throttled else 'false'}"
    )
    for f in args.forms:
        for row in rows:
            if row[f"host_{f}_ms"] and row["engine_ms"]:
                print(
                    f"verifier host_matrix: host=openpi_pytorch form={f} target={args.target} engine={engine_id} "
                    f"host_ms={row[f'host_{f}_ms']:.1f} engine_ms={row['engine_ms']:.1f} interleaved=true "
                    f"batch={row['batch']}"
                )
    print(
        f"verifier experiment: target={args.target} engine={engine_id} path={path} fallback_ops={len(problems)} "
        f"device_other_processes={others} interleaved=true"
    )
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
