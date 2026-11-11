"""Provenance of the forward kernels shared with FlashRT (native/kernels/MANIFEST.json).

A kernel listed in the manifest must be byte-identical to its FlashRT source: the manifest records the source
repository, the commit, and per kernel the local path, the source path and the sha256. That identity is what makes
the training step's forward bitwise with FlashRT's inference pipeline on the same target.

  --check [--source <FlashRT checkout>]   every listed kernel's local bytes match the recorded sha256, and, with a
                                          checkout at the recorded commit, the source file's bytes too (exit 1 on any
                                          drift). Prints: verifier provenance: manifest=<path> kernels=<N> verified=<N>
  --scan --source <FlashRT checkout>      every local kernel file (native/kernels, recursively) hashed against every
                                          kernel file of the checkout: lists the identical ones (the candidates the
                                          manifest should list) and whether the manifest lists exactly those
"""

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "native" / "kernels" / "MANIFEST.json"
SUFFIXES = {".cu", ".cuh", ".h", ".hpp", ".cpp"}


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout_commit(source: pathlib.Path) -> str:
    return subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--source", help="a FlashRT checkout")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    kernels = manifest.get("kernels", [])
    rel = MANIFEST.relative_to(ROOT)
    source = pathlib.Path(args.source) if args.source else None
    status = 0
    if source is not None and manifest.get("source_commit"):
        at = checkout_commit(source)
        if at != manifest["source_commit"]:
            print(
                f"source checkout at {at}, manifest records {manifest['source_commit']}: source bytes are not compared"
            )
            source = None if args.check else source
    if args.scan:
        if source is None:
            ap.error("--scan needs --source")
        index = {}
        for p in source.rglob("*"):
            if p.is_file() and p.suffix in SUFFIXES and ".git" not in p.parts:
                index.setdefault(sha256(p), []).append(str(p.relative_to(source)))
        local = sorted(p for p in (ROOT / "native" / "kernels").rglob("*") if p.is_file() and p.suffix in SUFFIXES)
        identical = {}
        for p in local:
            hits = index.get(sha256(p))
            print(
                f"  {p.relative_to(ROOT)}: {'identical to ' + ', '.join(hits) if hits else 'no identical source file'}"
            )
            if hits:
                identical[str(p.relative_to(ROOT))] = hits
        listed = {k["path"] for k in kernels}
        print(
            f"scan: {len(local)} local kernel files against {sum(len(v) for v in index.values())} source files at "
            f"{checkout_commit(source)}: {len(identical)} identical; the manifest lists {len(listed)}"
        )
        if set(identical) != listed:
            print("scan: the manifest does not list exactly the identical files")
            status = 1
    if args.check:
        verified = 0
        for k in kernels:
            ok = (ROOT / k["path"]).is_file() and sha256(ROOT / k["path"]) == k["sha256"]
            if ok and source is not None:
                src = source / k["source_path"]
                ok = src.is_file() and sha256(src) == k["sha256"]
            print(f"  [{'ok' if ok else 'DRIFT'}] {k['path']} <- {k.get('source_path')}")
            verified += int(ok)
        if verified < len(kernels):
            status = 1
        print(f"verifier provenance: manifest={rel} kernels={len(kernels)} verified={verified}")
    return status


if __name__ == "__main__":
    sys.exit(main())
