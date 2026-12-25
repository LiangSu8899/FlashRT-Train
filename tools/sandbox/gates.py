"""Every check that needs no simulator and no dataset, in one command: what to run first on a new card or after a change.

Four tiers, each run only where what it needs is at hand:

  cpu       the formula tests of the packages (pytest); every path the documents name exists (doc_paths.py)
  kernels   the kernel-level tests against host evaluations of the stated arithmetic, each with its control:
            a device and a build, no checkpoint
  pi05      with `--checkpoint` (a pi0.5 safetensors file): the training step's digest (against `--anchor` when
            given), the C ABI, width invariance, the policy schedule's gates, the update's arithmetic against a tensor
            framework when one is installed, iterations of the on-policy loop on the synthetic environment with the
            records on the device and in host memory (the same lines), the framework-free executable against the
            binding
  lm        with `--lm-models` (the directory tools/sandbox/make_lm_models.py made): the language-model pipeline's
            tests on the small models, and with `--reference-lib` the update's bits under seven configurations
            against that library's; with two devices or more the shares on their devices against all on one (two
            shares; four with four devices: the decoder and the step)

The first line names the build's target and architecture (from its CMakeCache.txt). A gate passes when its command exits 0 (and, where a line is compared, the lines agree). The last line printed is a
receipt: `sandbox gates: passed=<n> failed=<n> skipped=<n>`, and the exit code is the number of failures.

    PYTHONPATH=<repo> python tools/sandbox/gates.py --build build [--checkpoint model.safetensors] [--lm-models DIR]
        [--anchor "grads params exp_avg exp_avg_sq"] [--reference-lib other/libflashrt_train.so] [--only kernels,pi05]
"""

import argparse
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
KERNELS = ("test_backward_math", "test_kernels_forward", "test_kernels_backward", "test_attention", "test_reduction_order", "test_policy_update",
           "test_paged_attention", "test_causal_attention", "test_same_sums", "test_gated_delta", "test_gated_delta_backward", "test_stream_linear",
           "test_inference_forms", "test_stated_attention", "test_compact_keys", "test_backward_one_pass", "test_direct_rows", "test_few_rows_linear",
           "test_weights_after_step")
# lm_step_check's configurations whose step must be the same bits under two libraries (or one library and a switch)
LM_STEP = ("--model {m}/tiny4v --shares 1 --tower", "--model {m}/tiny4v --shares 2 --tower",
           "--model {m}/tiny4v --shares 2 --tower --file --state-dir {s} --grad-host-bytes 1",
           "--model {m}/tiny4v --shares 1 --tower --state-dir {s} --grad-host-bytes 40000000",
           "--model {m}/tiny4v --shares 2 --tower --state-dir {s} --grad-host-bytes 40000000", "--model {m}/tiny4v --shares 2 --tower --long",
           "--model {m}/tiny4 --shares 1 --long")
# lm_step_check's configurations whose step, in the batch's order, must be the same bits on one replica and on three
LM_REPLICAS = ("--model {m}/tiny4v --shares 1 --tower", "--model {m}/tiny4v --shares 2 --tower", "--model {m}/tiny4v --shares 2 --tower --file",
               "--model {m}/tiny4 --shares 1 --long")


class Gates:
    def __init__(self, args):
        self.args, self.results = args, []
        self.build = pathlib.Path(args.build).resolve() if args.build else None
        self.lib = self.build / "libflashrt_train.so" if self.build else None
        self.env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
        if self.lib:
            self.env["FRT_TRAIN_LIB"] = str(self.lib)

    def record(self, tier, name, status, detail="", seconds=0.0):
        self.results.append((tier, name, status))
        print(f"[{status:4s}] {tier:7s} {name}{': ' + detail if detail else ''}" + (f"  ({seconds:.0f} s)" if seconds >= 1 else ""), flush=True)

    def run(self, tier, name, command, *, env=None, expect=None, timeout=3600):
        """Runs a command; PASS on exit 0 (and `expect(output)` true). Returns the output."""
        t0 = time.time()
        try:
            done = subprocess.run([str(c) for c in command], capture_output=True, text=True, env=env or self.env, timeout=timeout, cwd=ROOT)
            out, code = done.stdout + done.stderr, done.returncode
        except subprocess.TimeoutExpired as e:
            out, code = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else "", -1
        lines = [line for line in out.strip().splitlines() if line.strip() and "Warning" not in line]
        last = lines[-1][:150] if lines else ""
        ok = code == 0 and (expect is None or expect(out))
        skipped = ok and re.search(r"^\w+ SKIPPED: ", out, re.M) is not None  # the program could not run its checks on this device and says why
        self.record(tier, name, "SKIP" if skipped else "PASS" if ok else "FAIL", last if ok else f"exit {code}; {last}", time.time() - t0)
        return out

    def skip(self, tier, name, why):
        self.record(tier, name, "SKIP", why)

    def wanted(self, tier):
        return not self.args.only or tier in self.args.only.split(",")

    # ---- tiers ----
    def cpu(self):
        self.run("cpu", "the documents' paths exist", [sys.executable, "tools/sandbox/doc_paths.py"], expect=lambda o: "DOC_PATHS PASS" in o)
        if importlib.util.find_spec("pytest") is None:
            return self.skip("cpu", "formula tests", "pytest is not installed")
        self.run("cpu", "formula tests", [sys.executable, "-m", "pytest", "tests/rl", "tests/hosts", "tests/test_train_state.py", "-q", "-p", "no:cacheprovider"])

    def kernels(self):
        if not self.build:
            return self.skip("kernels", "kernel tests", "no --build")
        for name in KERNELS:
            binary = self.build / "tests" / name
            if binary.exists():
                self.run("kernels", name, [binary])
            else:
                self.skip("kernels", name, "not built")

    def pi05(self):
        a, tests = self.args, (self.build / "tests") if self.build else None
        if not (a.checkpoint and self.build):
            return self.skip("pi05", "the pi0.5 gates", "they need --build and --checkpoint")
        out = self.run("pi05", "step digest", [tests / "step_digest", a.checkpoint])
        digest = re.findall(r"(?:grads|params|exp_avg|exp_avg_sq) ([0-9a-f]{16})", out)
        if a.anchor:
            self.record("pi05", "step digest against the anchor", "PASS" if digest == a.anchor.split() else "FAIL", " ".join(digest))
        for name in ("test_c_abi", "test_width_invariance", "test_policy_rollout", "test_absent_camera"):
            self.run("pi05", name, [tests / name, a.checkpoint], expect=lambda o: "FAIL" not in o)
        if importlib.util.find_spec("torch") is not None:
            self.run("pi05", "the update's arithmetic against torch", [sys.executable, "tools/pi05/policy_update_check.py", "--checkpoint", a.checkpoint],
                     expect=lambda o: "POLICY_UPDATE PASS" in o)
        else:
            self.skip("pi05", "the update's arithmetic against torch", "torch is not installed (tests/native/kernels/test_policy_update covers the kernels)")
        self.run("pi05", "a sample beside prompts of every length", [sys.executable, "tools/pi05/policy_text_rows_check.py", "--checkpoint", a.checkpoint],
                 expect=lambda o: "POLICY_TEXT_ROWS PASS" in o)
        loop = [sys.executable, "tools/pi05/policy_iteration.py", "--checkpoint", a.checkpoint, "--envs", "8", "--chunks", "6", "--global-batch", "16",
                "--micro-batch", "8", "--arena-gib", str(a.arena_gib), "--iterations", "2"]

        def lines(o):
            return [re.sub(r"; rollout .*", "", line) for line in o.splitlines() if re.match(r"\[\d+\] (rollout|replay|update)", line)]

        on_device = lines(self.run("pi05", "the loop, records on the device", loop, expect=lambda o: " 0 of " in o and "rror" not in o))
        in_host = lines(self.run("pi05", "the loop, records in host memory", [*loop, "--records", "host"], expect=lambda o: "rror" not in o))
        same = bool(on_device) and on_device == in_host
        self.record("pi05", "the two placements print the same lines", "PASS" if same else "FAIL", f"{len(on_device)} lines")
        if (self.build / "train_pi05").exists():
            # the whole model trains there: the arena is what the device has left (0), not the loop's
            self.run("pi05", "the executable against the binding", [sys.executable, "tools/pi05/train_app_check.py", "--checkpoint", a.checkpoint, "--batch", "1",
                                                                     "--arena-gib", "0"], expect=lambda o: "TRAIN_APP PASS" in o)
        else:
            self.skip("pi05", "the executable against the binding", "train_pi05 is not built")

    def lm(self):
        a, tests = self.args, (self.build / "tests") if self.build else None
        if not (a.lm_models and self.build):
            return self.skip("lm", "the language-model gates", "they need --build and --lm-models (tools/sandbox/make_lm_models.py)")
        m = pathlib.Path(a.lm_models).resolve()
        tiny, tiny_v = m / "tiny4", m / "tiny4v"
        for name, command in (("test_lm_forward", [tiny]), ("test_lm_decode", [tiny]), ("test_lm_draft", [tiny]),
                              ("test_lm_vision", [tiny_v, tiny_v / "reference_tower.safetensors"])):
            self.run("lm", name, [tests / name, *command], expect=lambda o: "FAIL" not in o)
        with tempfile.TemporaryDirectory(prefix="frt_gates_") as scratch:
            self.run("lm", "test_lm_optimizer", [tests / "test_lm_optimizer", tiny, scratch], expect=lambda o: "FAIL" not in o)
            if (tiny / "reference_grads_stream_bfloat16.safetensors").exists():
                self.run("lm", "test_lm_update", [tests / "test_lm_update", tiny, "1", tiny / "reference_grads_float32.safetensors"],
                         expect=lambda o: "FAIL" not in o)
            else:
                self.skip("lm", "test_lm_update", "no reference_grads_stream_bfloat16.safetensors (the host could not write it on the machine that made the models)")

            def bits(lib, config, **switches):
                env = dict(self.env, FRT_TRAIN_LIB=str(lib), **switches)
                done = subprocess.run([sys.executable, "tools/lm/lm_step_check.py", *config.format(m=m, s=os.path.join(scratch, "states")).split()],
                                      capture_output=True, text=True, env=env, cwd=ROOT, timeout=900)
                found = [re.sub(r"; the gradients.*", "", line) for line in (done.stdout + done.stderr).splitlines() if "step's bits" in line]
                return found[0] if found else None

            differ = []
            for config in LM_REPLICAS:
                one, three = bits(self.lib, config + " --replicas 1"), bits(self.lib, config + " --replicas 3")
                if one is None or one != three:
                    differ.append(config.format(m="", s=""))
            self.record("lm", "the step in the batch's order: one replica and three", "FAIL" if differ else "PASS",
                        f"{len(differ)} differ: {differ[0]}" if differ else f"the same bits under {len(LM_REPLICAS)} configurations")
            # a trajectory's two images, a group of the tower's backward each: on the tower alone and shared with its copies
            config = "--model {m}/tiny4v --shares 1 --tower"
            alone, shared = (bits(self.lib, config + helpers, FRT_TRAIN_LM_TOWER_GROUP="1") for helpers in ("", " --tower-helpers 0,0"))
            self.record("lm", "the step with the tower's images shared by its copies", "PASS" if alone is not None and alone == shared else "FAIL",
                        "the same bits" if alone is not None and alone == shared else f"{alone} against {shared}")
            self.run("lm", "the tower's copies after a step", [sys.executable, "tools/lm/lm_step_check.py", *config.format(m=m).split(), "--tower-helpers", "0,0", "--copy", "0"],
                     env=dict(self.env, FRT_TRAIN_LM_TOWER_GROUP="1"), expect=lambda o: "all ok" in o)
            devices, wide = visible_devices(), m / "tiny4wv"
            if devices < 2:
                self.skip("lm", "the shares on their devices", "one device")
            else:
                self.run("lm", "test_lm_shares (two shares)", [tests / "test_lm_shares", tiny, "0", "bf16", "0,1"], expect=lambda o: "FAIL" not in o)
            if devices < 4 or not wide.exists():
                self.skip("lm", "four shares on their devices", "they need four devices and tiny4w, tiny4wv")
            else:
                self.run("lm", "test_lm_shares (four shares)", [tests / "test_lm_shares", m / "tiny4w", "0", "bf16", "0,1,2,3"], expect=lambda o: "FAIL" not in o)
                config = "--model {m}/tiny4wv --shares 4 --tower --share-devices "
                one, four = bits(self.lib, config + "0,0,0,0"), bits(self.lib, config + "0,1,2,3")
                self.record("lm", "the step on four shares: on four devices and on one", "PASS" if one is not None and one == four else "FAIL",
                            "the same bits" if one is not None and one == four else f"{one} against {four}")
            if not a.reference_lib:
                return self.skip("lm", "the step's bits under seven configurations", "no --reference-lib to compare with")

            differ = []
            for config in LM_STEP:
                want, got = bits(a.reference_lib, config), bits(self.lib, config)
                if want is None or want != got:
                    differ.append(config.format(m="", s=""))
            self.record("lm", "the step's bits under seven configurations", "FAIL" if differ else "PASS",
                        f"{len(differ)} differ: {differ[0]}" if differ else "the same as the reference library's")


def visible_devices():
    """The CUDA devices this process would see (CUDA_VISIBLE_DEVICES, else nvidia-smi's list)."""
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed is not None:
        return len([d for d in listed.split(",") if d.strip()])
    try:
        return sum(1 for line in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout.splitlines() if line.startswith("GPU "))
    except (OSError, subprocess.SubprocessError):
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None, help="the build directory (libflashrt_train.so, tests/, train_pi05)")
    ap.add_argument("--checkpoint", default=None, help="a pi0.5 model.safetensors")
    ap.add_argument("--anchor", default=None, help="the step digest's four values to compare with (grads params exp_avg exp_avg_sq)")
    ap.add_argument("--lm-models", default=None, help="the directory tools/sandbox/make_lm_models.py made")
    ap.add_argument("--reference-lib", default=None, help="another build's library: the language model's step must be the same bits")
    ap.add_argument("--arena-gib", type=float, default=8.0, help="the on-policy loop's activation arena")
    ap.add_argument("--only", default=None, help="comma-separated tiers: cpu, kernels, pi05, lm")
    args = ap.parse_args()
    gates = Gates(args)
    cache = gates.build / "CMakeCache.txt" if gates.build else None
    if cache is not None and cache.exists():  # what the build is for: the card class whose choices it holds, the kernels' architecture
        built = dict(re.findall(r"^(FRT_TRAIN_TARGET|CMAKE_CUDA_ARCHITECTURES):[A-Z]+=(.*)$", cache.read_text(), re.M))
        print(f"build: target {built.get('FRT_TRAIN_TARGET', '?')}, CUDA architecture {built.get('CMAKE_CUDA_ARCHITECTURES', '?')}", flush=True)
    for tier in ("cpu", "kernels", "pi05", "lm"):
        if gates.wanted(tier):
            getattr(gates, tier)()
    count = {status: sum(1 for *_, s in gates.results if s == status) for status in ("PASS", "FAIL", "SKIP")}
    print(f"sandbox gates: passed={count['PASS']} failed={count['FAIL']} skipped={count['SKIP']}", flush=True)
    return count["FAIL"]


if __name__ == "__main__":
    sys.exit(main())
