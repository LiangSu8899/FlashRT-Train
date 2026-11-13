"""Same-window interleaved A/B against the engine for the openpi JAX and LeRobot hosts, on one GPU.

The sibling of ab_openpi_torch.py for the two hosts that file does not cover. The window discipline is
shared with it and imported rather than copied: the device sampler that reads only while an arm
computes, the idle listing taken before each arm, the rounds whose arm order alternates (so no arm is
always first, which is the artifact that inflated two ratios in an earlier line of this work), and the
rule that an arm's own header confirms the experiment before any of its numbers are read. What differs
are the arms: a host form is a set of flags on that host's own bench tool, the engine form matched to
it is a set of environment variables on tests/native/bench_step, and both are stated below as data
(HOSTS, ENGINE_FORMS, MATCHED) rather than hard-coded per invocation.

Why two modes. Neither host bench catches an out-of-memory: the process dies at the batch that does
not fit, so one process walking the envelope cannot tell "this does not fit" from "this crashed".
`--mode envelope` runs one fresh process per arm and batch and reports the batch where each arm stops
fitting (first_oom_batch) - a result, not a dropped row. `--mode window` then times the batches the
envelope showed to fit, interleaved in one window, and prints the verifier lines. Timing an arm that
dies mid-envelope would mix a memory failure into a speed number.

The engine's partial-parameter forms (frozen=..., a PEFT adapter) are not visible in bench_step's own
output, so each arm records the FRT_TRAIN_* environment it ran with into its log, and the in-graph
parameter counts behind those forms are confirmed by the form probe named with --form-probe (the
test_partial_forms receipt, which prints them in this same build).

Usage:
  # 1) the memory boundary of every arm: one process per arm and batch
  python benchmarks/ab_host_forms.py --host lerobot --mode envelope --target cuda_sm89 \
      --checkpoint $CKPT/model.safetensors --host-checkpoint $CKPT --host-python $LE_ROBOT_PY \
      --engine-bin build/tests/bench_step --batches 1 4 8 12 --out out_dir
  # 2) the timing window over the batches that fit
  python benchmarks/ab_host_forms.py --host lerobot --mode window --target cuda_sm89 \
      --checkpoint ... --host-checkpoint ... --host-python ... --engine-bin ... \
      --batches 1 4 --forms bf16 fp32 --rounds 2 --out out_dir

Prints, besides the log:
  verifier device: target=<id> arch=<sm_xx> sm_mhz=<N> power_w=<N> temp_c=<N> throttled=<true|false>
  verifier host_matrix: host=<host> form=<form> target=<id> engine=<commit> host_ms=<x> engine_ms=<y> \
      interleaved=<true|false> batch=<b>
  verifier experiment: target=<id> engine=<commit> path=<name> fallback_ops=<N> device_other_processes=<N> \
      interleaved=<true|false>
and in envelope mode, per arm and batch `arm=<label> batch=<b> status=<ok|oom|error> median_ms=<x>
peak_gib=<y> device_memory_gib=<z>`, with `first_oom_batch=<b>` (empty when the whole envelope ran).
"""

import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ab_openpi_torch import idle_listing, nvsmi, parse_engine, run_arm  # noqa: E402  the shared window discipline

ROOT = pathlib.Path(__file__).resolve().parent.parent
OOM_SIGNATURE = re.compile(
    r"out of memory|RESOURCE_EXHAUSTED|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED|"
    r"oversized array|available memory for allocation",
    re.I,
)
STEP_LINE = re.compile(r"^batch (\d+) step (\d+): ([\d.]+) ms loss [-\d.e+]+", re.M)
SUMMARY_LINE = re.compile(r"^batch (\d+): median [\d.]+ ms over \d+ steps.*peak memory ([\d.]+) GiB", re.M)

# Each host: its bench tool, the flags that make each of its forms, and what its own header line has to
# say for that form to be confirmed. `expect` is read against the header, so a form that silently fell
# back to another one (an argument swallowed by a newer host, a config default) is caught before its
# milliseconds are used.
HOSTS = {
    "openpi_jax": {
        "tool": "tools/bench_host_openpi_jax.py",
        "host_checkpoint": False,
        "header": re.compile(
            r"jax ([\d.]+), device ([^,]+), model ready in (\d+) s, compute dtype (\w+), params fp32, augmentation (\w+)"
        ),
        "fields": ("jax", "device", "ready_s", "dtype", "params", "augmentation"),
        "forms": {
            "train_step": [],
            # compute_loss(train=False). The published A800 receipt ran this to show augmentation is free;
            # it is a reading of the host, not a cell of the matrix.
            "train_step_no_augmentation": ["--no-augmentation"],
        },
        "expect": {"train_step": {"augmentation": "True"}, "train_step_no_augmentation": {"augmentation": "False"}},
    },
    "lerobot": {
        "tool": "tools/bench_host_lerobot.py",
        "host_checkpoint": True,
        "header": re.compile(
            r"form: dtype (\w+) amp (\w+) checkpointing (\w+) compile (\w+) freeze_vision (\w+) expert_only (\w+) lora (\w+)"
        ),
        "fields": ("dtype", "amp", "checkpointing", "compile", "freeze_vision", "expert_only", "lora"),
        "forms": {
            "bf16": [],
            "bf16_gradient_checkpointing": ["--gradient-checkpointing"],
            "fp32": ["--dtype", "float32"],
            "fp32_amp": ["--dtype", "float32", "--amp"],
            "lora": ["--lora"],
            "train_expert_only": ["--train-expert-only"],
            "freeze_vision_encoder": ["--freeze-vision-encoder"],
        },
        "expect": {
            "bf16": {},
            "bf16_gradient_checkpointing": {"checkpointing": "True"},
            "fp32": {"dtype": "float32"},
            "fp32_amp": {"dtype": "float32", "amp": "True"},
            "lora": {"lora": "True"},
            "train_expert_only": {"expert_only": "True"},
            "freeze_vision_encoder": {"freeze_vision": "True"},
        },
    },
}
HOST_DEFAULTS = {"openpi_jax": {}, "lerobot": {"dtype": "bfloat16", "amp": "False", "checkpointing": "False",
                                               "compile": "False", "freeze_vision": "False", "expert_only": "False",
                                               "lora": "False"}}

# The engine's forms, as the environment tests/native/host_form.h reads. The base is the openpi PyTorch
# host's form; each entry below changes only what the host it is matched to changes.
ENGINE_BASE = {
    "FRT_TRAIN_OBJECTIVE": "flow_matching",
    "FRT_TRAIN_PROFILE": "openpi_bf16",
    "FRT_TRAIN_ADAMW": "foreach",
    "FRT_TRAIN_TEXT_TOKENS": "200",
    "FRT_TRAIN_MAX_GRAD_NORM": "1",
}
ENGINE_FORMS = {
    "openpi": {},
    "openpi_jax": {
        # the JAX host's own points: the adaptive-norm dense layers in bf16, fp32 masters and moments,
        # fp32 attention scores. The scores are set here because the host's form has them; this target's
        # bundle default (bf16, the eager rounding points) is priced by the vision-attention comparison
        # against the host's dump on this device, not assumed.
        "FRT_TRAIN_PROFILE": "openpi_jax",
        "FRT_TRAIN_ADAMW": "fused_fp32_master",
        "FRT_TRAIN_VISION_ATTENTION_LOGITS": "fp32",
    },
    "f32_autocast": {"FRT_TRAIN_PROFILE": "f32_autocast"},
    "freeze_vision": {"FRT_TRAIN_FROZEN": "vision_tower"},
    "expert_only": {"FRT_TRAIN_FROZEN": "paligemma."},
    # the adapter directory the host's own dumper wrote (dump_reference_openpi.py --lora saves the
    # initial factors under <out>/adapter), so base and adapter come from one build of one form
    "lora": {"FRT_TRAIN_ADAPTER": "<adapter-dir>"},
}

# Which engine form each host form is timed against: the same precision points, the same optimizer
# shape, the same trainable set. A host form with no entry is timed against the engine's openpi form,
# as the published LeRobot table does.
MATCHED = {
    "openpi_jax": {"train_step": "openpi_jax"},
    "lerobot": {
        "fp32": "f32_autocast",
        "fp32_amp": "f32_autocast",
        "lora": "lora",
        "train_expert_only": "expert_only",
        "freeze_vision_encoder": "freeze_vision",
    },
}


def host_command(args, host, form, batches):
    spec = HOSTS[host]
    ck = args.host_checkpoint if spec["host_checkpoint"] else args.checkpoint
    return [
        args.host_python,
        str(ROOT / spec["tool"]),
        "--checkpoint",
        ck,
        "--batch",
        *map(str, batches),
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--seed",
        str(args.seed),
    ] + spec["forms"][form]


def engine_command(args, batch):
    return [
        str(pathlib.Path(args.engine_bin).resolve()),
        args.checkpoint,
        str(batch),
        str(args.steps + args.warmup),
        str(args.warmup),
        "--activation-budget-gib",
        "auto",
        "--text-valid-base",
        "160",
    ]


def engine_env(args, form):
    env = dict(ENGINE_BASE)
    env.update(ENGINE_FORMS[form])
    if form == "lora":
        env["FRT_TRAIN_ADAPTER"] = str(args.adapter_dir)
    for kv in filter(None, args.engine_env.split(",")):
        k, v = kv.split("=", 1)
        env[k] = v
    return dict(os.environ, **env)


def parse_host(text, warmup):
    """{batch: [timed ms]} plus the peak each batch reported, from the host's own counters."""
    steps, peaks = {}, {}
    for m in STEP_LINE.finditer(text):
        if int(m.group(2)) >= warmup:
            steps.setdefault(int(m.group(1)), []).append(float(m.group(3)))
    for m in SUMMARY_LINE.finditer(text):
        peaks[int(m.group(1))] = float(m.group(2))
    return steps, peaks


def confirm(args, host, form, text, oom):
    """The host's own header, read against the form it was asked to run. None means confirmed."""
    spec = HOSTS[host]
    head = spec["header"].search(text)
    if head is None:
        # A host that dies of device memory before it prints its header did not fail to declare its form; it
        # never got that far. Calling that a broken confirmation would hide the real reading (the arm does not
        # fit this device) behind a formatting complaint.
        if oom:
            return None
        return f"no {host} header line: form {form} is not confirmed by the run's own output"
    fields = dict(zip(spec["fields"], head.groups()))
    want = dict(HOST_DEFAULTS[host])
    want.update(spec["expect"][form])
    bad = {k: (fields.get(k), v) for k, v in want.items() if fields.get(k) != v}
    return None if not bad else f"host header {bad} does not match form {form} (field, seen, wanted)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, choices=sorted(HOSTS))
    ap.add_argument("--mode", required=True, choices=["envelope", "window"])
    ap.add_argument("--target", required=True, help="the campaign's target id, e.g. cuda_sm89")
    ap.add_argument("--checkpoint", required=True, help="model.safetensors, what the engine loads")
    ap.add_argument("--host-checkpoint", help="a LeRobot checkpoint directory (config.json + model.safetensors)")
    ap.add_argument("--host-python", default=sys.executable, help="the interpreter the host is installed in")
    ap.add_argument("--engine-bin", required=True, help="built tests/bench_step")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--forms", nargs="+", default=None, help="host forms to run (default: all of the host's)")
    ap.add_argument("--engine-forms", nargs="+", default=None, help="engine forms (default: those the cells need)")
    ap.add_argument("--adapter-dir", default=None, help="the PEFT directory for the engine's lora form")
    ap.add_argument("--form-probe", default=None, help="the test_partial_forms receipt that confirms the engine forms")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--engine-env", default="", help="extra KEY=VALUE,... for every engine arm")
    ap.add_argument("--nvsmi-index", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = HOSTS[args.host]
    if spec["host_checkpoint"] and not args.host_checkpoint:
        ap.error(f"--host {args.host} needs --host-checkpoint (its own checkpoint directory)")
    forms = args.forms or list(spec["forms"])
    unknown = [f for f in forms if f not in spec["forms"]]
    if unknown:
        ap.error(f"forms of {args.host} unknown: {unknown}")
    needed = sorted({MATCHED[args.host].get(f, "openpi") for f in forms})
    engine_forms = args.engine_forms or needed
    bad_forms = [f for f in engine_forms if f not in ENGINE_FORMS]
    if bad_forms:
        ap.error(f"unknown engine forms: {bad_forms}")
    if "lora" in engine_forms and not args.adapter_dir:
        ap.error("the engine's lora form needs --adapter-dir")
    if "lora" in engine_forms and not pathlib.Path(args.adapter_dir).is_dir():
        ap.error(f"--adapter-dir {args.adapter_dir} is not a directory")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = (
        args.nvsmi_index
        if args.nvsmi_index is not None
        else int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    )
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    print(nvsmi())
    print(f"device listing before the window (nvidia-smi index {index}): {json.dumps(idle_listing(index))}")
    records = []
    engine_commits = set()

    def arm(kind, name, cmd, env, form=None, engine_form=None, round_=None, asked=()):
        a = run_arm(name, cmd, env, out, index, round_ if round_ is not None else 0)
        with open(a["log"], "a") as f:
            f.write("# form env: " + json.dumps({k: v for k, v in sorted(env.items()) if k.startswith("FRT_TRAIN_")}) + "\n")
        text = a["text"]
        rec = {"kind": kind, "arm": name, "form": form, "engine_form": engine_form, "round": round_, "rc": a["rc"],
               "log": a["log"], "device": a["device"], "idle_before": a["idle_before"], "problem": None,
               "medians": {}, "peaks": {}, "status": {}}
        if kind == "engine":
            steps, header, oom = parse_engine(text, args.warmup)
            if header is None:
                rec["problem"] = f"{a['log']}: no engine build header"
            else:
                engine_commits.add(header.group(1))
                if header.group(6) != "true":
                    rec["problem"] = f"{a['log']}: kernels not native ({header.group(4)} device, {header.group(5)} loaded)"
                elif header.group(2) != "0":
                    rec["problem"] = f"{a['log']}: engine built with uncommitted changes"
                elif not header.group(1).startswith(commit):
                    rec["problem"] = f"{a['log']}: engine built from {header.group(1)}, the repository is at {commit}"
            if steps:
                rec["medians"]["*"] = statistics.median(steps)
                rec["status"]["*"] = "ok"
            else:
                rec["status"]["*"] = "oom" if (oom or OOM_SIGNATURE.search(text)) else "error"
            rec["oom"] = oom
        else:
            steps, peaks = parse_host(text, args.warmup)
            for b, v in steps.items():
                rec["medians"][b] = statistics.median(v)
                rec["status"][b] = "ok"
            rec["peaks"] = peaks
            rec["problem"] = confirm(args, args.host, form, text, bool(OOM_SIGNATURE.search(text)))
            # a batch the arm was asked to run but produced no timed step for: the process died there (the
            # host benches do not catch an out-of-memory), or it failed for another reason the signature names
            for b in asked:
                if b not in rec["status"]:
                    rec["status"][b] = "oom" if OOM_SIGNATURE.search(text) else "error"
        rec["device_memory_gib"] = a["device"].get("mem_gib_max")
        records.append(rec)
        shown = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in rec["medians"].items()}
        print(
            f"{'round ' + str(round_) + ' ' if round_ is not None else ''}{name}: rc {a['rc']} "
            f"status {json.dumps(rec['status'])} medians {json.dumps(shown)} "
            f"peaks {json.dumps(rec['peaks'])} device_memory_gib {rec['device_memory_gib']} "
            f"device {json.dumps(a['device'])}" + (f"  PROBLEM: {rec['problem']}" if rec["problem"] else ""),
            flush=True,
        )
        return rec

    # ---- envelope: one fresh process per arm and batch, so a memory failure is a row, not a silence
    if args.mode == "envelope":
        # Memory grows with the batch, so once an arm fails at a size its larger sizes are not attempted:
        # each skipped batch would cost a full checkpoint load to confirm what the failing one already said.
        for ef in engine_forms:
            for b in args.batches:
                rec = arm("engine", f"engine_{ef}_b{b}", engine_command(args, b), engine_env(args, ef), engine_form=ef)
                if rec["status"]["*"] != "ok":
                    print(f"  engine_{ef}: stopping the envelope at batch {b} (memory grows with the batch)", flush=True)
                    break
        for f in forms:
            for b in args.batches:
                rec = arm("host", f"host_{f}_b{b}", host_command(args, args.host, f, [b]), dict(os.environ),
                          form=f, asked=[b])
                if rec["status"][b] != "ok":
                    print(f"  host_{f}: stopping the envelope at batch {b} (memory grows with the batch)", flush=True)
                    break
        first_oom = {}
        lines = []
        for ef in engine_forms:
            entries = [(b, r) for b in args.batches for r in records
                       if r["kind"] == "engine" and r["engine_form"] == ef and r["arm"].endswith(f"b{b}")]
            oom = [b for b, r in entries if r["status"]["*"] != "ok"]
            first_oom[f"engine_{ef}"] = min(oom) if oom else None
            for (b, r) in entries:
                lines.append(
                    f"arm=engine_{ef} batch={b} status={r['status']['*']} "
                    f"median_ms={fmt(r['medians'].get('*'))} peak_gib={fmt(r['peaks'].get(b))} "
                    f"device_memory_gib={fmt(r['device_memory_gib'])}"
                )
            lines.append(
                f"arm=engine_{ef} batches_attempted={[b for b, _ in entries]} "
                f"first_oom_batch={first_oom['engine_' + ef]}"
            )
        for f in forms:
            entries = [(b, r) for b in args.batches for r in records
                       if r["kind"] == "host" and r["form"] == f and r["arm"].endswith(f"b{b}")]
            # an arm can stop fitting (a device fact) or fail for a reason that has nothing to do with memory
            # (a host that refuses a configuration). Reporting the second as the first teaches a wrong lesson.
            oom = [b for b, r in entries if r["status"].get(b) == "oom"]
            err = [b for b, r in entries if r["status"].get(b) == "error"]
            first_oom[f"host_{f}"] = min(oom) if oom else None
            if err:
                first_oom[f"host_{f} error_at"] = min(err)
            for (b, r) in entries:
                lines.append(
                    f"arm=host_{f} batch={b} status={r['status'].get(b)} median_ms={fmt(r['medians'].get(b))} "
                    f"peak_gib={fmt(r['peaks'].get(b))} device_memory_gib={fmt(r['device_memory_gib'])}"
                )
            lines.append(
                f"arm=host_{f} batches_attempted={[b for b, _ in entries]} first_oom_batch={first_oom['host_' + f]}"
            )
        for line in lines:
            print(line)
        problems = [r["problem"] for r in records if r["problem"]]
        print(f"envelope complete: {len(records)} arms, problems {problems}")
        (out / "envelope.json").write_text(json.dumps(
            {"commit": commit, "target": args.target, "host": args.host, "batches": args.batches,
             "first_oom_batch": first_oom, "problems": problems, "arms": without_text(records)}, indent=1))
        return 1 if problems else 0

    # ---- window: the batches that fit, arm order alternated by round
    for r in range(args.rounds):
        order = [("host", f) for f in forms] + [("engine", ef) for ef in engine_forms]
        if r % 2:
            order = order[::-1]
        for kind, name in order:
            if kind == "host":
                arm("host", f"host_{name}", host_command(args, args.host, name, args.batches),
                    dict(os.environ), form=name, round_=r, asked=args.batches)
            else:
                for b in args.batches:
                    arm("engine", f"engine_{name}_b{b}", engine_command(args, b), engine_env(args, name),
                        engine_form=name, round_=r)

    problems = [r["problem"] for r in records if r["problem"]]
    not_ok = [(r["arm"], k, v) for r in records for k, v in r["status"].items() if v != "ok"]
    if not_ok:
        problems.append(f"arms not ok inside the window (the envelope said these fit): {not_ok}")
    others = max(
        [len(r["idle_before"]["compute_apps"]) + (1 if r["idle_before"]["memory_used_mib"] > 1024 else 0) for r in records],
        default=0,
    )
    dev = [r["device"] for r in records if r["device"]]
    sm = statistics.median(d["sm_mhz"] for d in dev) if dev else 0
    power = statistics.median(d["power_w"] for d in dev) if dev else 0
    temp = max([d["temp_c"] for d in dev], default=0)
    throttled = any(d.get("sw_power_cap") or d.get("other_throttle") for d in dev)
    print(nvsmi())
    print(f"device listing after the window (nvidia-smi index {index}): {json.dumps(idle_listing(index))}")
    engine_id = sorted(engine_commits)[0][:12] if len(engine_commits) == 1 else "mixed"
    host_tool = pathlib.Path(HOSTS[args.host]["tool"]).stem
    path = f"engine:bench_step({'+'.join(engine_forms)})|host:{host_tool}({'+'.join(forms)})"
    if args.form_probe:
        path += f"|engine-form-probe:{pathlib.Path(args.form_probe).name}"
    print(f"experiment confirmed: {not problems}; problems: {problems}")

    arch = "sm_" + "".join(re.findall(r"\d", nvsmi("--query-gpu=compute_cap", "--format=csv,noheader", "-i", str(index)).strip()))
    print(
        f"verifier device: target={args.target} arch={arch} sm_mhz={sm:.0f} power_w={power:.0f} "
        f"temp_c={temp:.0f} throttled={'true' if throttled else 'false'}"
    )
    rows = []
    for f in forms:
        ef = MATCHED[args.host].get(f, "openpi")
        for b in args.batches:
            h_vals, h_rounds = [], {}
            for r in records:
                if r["kind"] == "host" and r["form"] == f:
                    text = pathlib.Path(r["log"]).read_text()
                    steps, _ = parse_host(text, args.warmup)
                    if b in steps:
                        h_vals.extend(steps[b])
                        h_rounds[r["round"]] = statistics.median(steps[b])
            e_vals, e_rounds = [], {}
            for r in records:
                if r["kind"] == "engine" and r["engine_form"] == ef and r["arm"].endswith(f"_b{b}"):
                    one = parse_engine(pathlib.Path(r["log"]).read_text(), args.warmup)[0]
                    if one:
                        e_vals.extend(one)
                        e_rounds[r["round"]] = statistics.median(one)
            if not h_vals or not e_vals:
                print(f"batch {b} {f}: no reading (host {len(h_vals)} steps, engine {len(e_vals)} steps)")
                continue
            h, e = statistics.median(h_vals), statistics.median(e_vals)
            rows.append({"host_form": f, "engine_form": ef, "batch": b, "host_ms": h, "engine_ms": e,
                         "ratio": h / e, "host_per_round": h_rounds, "engine_per_round": e_rounds,
                         "host_samples": len(h_vals), "engine_samples": len(e_vals)})
            print(
                f"batch {b:3d} {f:28s} host {h:8.1f} ms | engine[{ef}] {e:7.1f} ms | host/engine {h / e:5.2f} | "
                f"per round host {json.dumps({k: round(v, 1) for k, v in h_rounds.items()})} "
                f"engine {json.dumps({k: round(v, 1) for k, v in e_rounds.items()})}"
            )
            print(
                f"verifier host_matrix: host={args.host} form={f} target={args.target} engine={engine_id} "
                f"host_ms={h:.1f} engine_ms={e:.1f} interleaved={'true' if args.rounds > 1 else 'false'} batch={b}"
            )
    print(
        f"verifier experiment: target={args.target} engine={engine_id} path={path} fallback_ops={len(problems)} "
        f"device_other_processes={others} interleaved={'true' if args.rounds > 1 else 'false'}"
    )
    (out / "window.json").write_text(json.dumps(
        {"commit": commit, "target": args.target, "host": args.host, "forms": forms, "engine_forms": engine_forms,
         "batches": args.batches, "rows": rows, "problems": problems, "device_other_processes": others,
         "engine_commits": sorted(engine_commits), "form_probe": args.form_probe,
         "arms": without_text(records)}, indent=1))
    return 1 if problems else 0


def fmt(v):
    return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def without_text(records):
    return [{k: v for k, v in r.items() if k != "text"} for r in records]


if __name__ == "__main__":
    sys.exit(main())
