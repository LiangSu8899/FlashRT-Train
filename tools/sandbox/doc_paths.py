"""Every path the documents name exists in the tree.

Reads README.md, AGENTS.md, CONTRIBUTING.md and docs/*.md (ROADMAP.md apart: it names what is not built) for paths
under the repository's top-level directories, in code spans, code blocks and links, and checks each against the tree.
A path with a placeholder (`<model>`, `{a,b}`, `*`) is checked up to the placeholder; a path without a suffix may name
a file by its stem (a test by its source). The last line is `DOC_PATHS PASS` or `DOC_PATHS FAIL`, the exit code the
number of paths that are missing.

    python tools/sandbox/doc_paths.py
"""

import glob
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOP = ("native", "apps", "flashrt_train", "examples", "tests", "tools", "benchmarks", "docs")
PATH = re.compile(r"(?<![A-Za-z0-9_./<>-])((?:" + "|".join(TOP) + r")/[A-Za-z0-9_./<>{},*-]+)")
# binaries named by a test directory and not by their source's stem
# paths of another repository (FlashRT's), named as its own
ELSEWHERE = {"docs/pi05_isomorphic.md"}
BUILT = {"test_kernels_forward", "test_kernels_backward", "test_weights_load", "test_forward_reference", "test_backward_reference", "test_step_reference"}


def exists(path: str) -> bool:
    path = path.rstrip(".,:;")
    cut = re.search(r"[<{*]", path)
    if cut:  # up to the placeholder: the directory that holds it
        path = path[:cut.start()].rsplit("/", 1)[0]
    target = ROOT / path
    if target.exists() or path in ELSEWHERE or pathlib.PurePosixPath(path).name in BUILT:
        return True
    return not pathlib.PurePosixPath(path).suffix and bool(glob.glob(str(target) + ".*"))


def main() -> int:
    documents = [ROOT / name for name in ("README.md", "AGENTS.md", "CONTRIBUTING.md")] + sorted(p for p in (ROOT / "docs").glob("*.md") if p.name != "ROADMAP.md")
    missing, count = [], 0
    for document in documents:
        base = document.parent.relative_to(ROOT)
        for number, line in enumerate(document.read_text().splitlines(), 1):
            for path in PATH.findall(line):
                count += 1
                # a link inside docs/ is relative to docs/
                if not exists(path) and not (str(base) != "." and exists(f"{base}/{path}")):
                    missing.append(f"{document.relative_to(ROOT)}:{number}: {path}")
    for entry in missing:
        print(entry)
    print(f"{count} paths in {len(documents)} documents, {len(missing)} missing")
    print("DOC_PATHS PASS" if not missing else "DOC_PATHS FAIL")
    return len(missing)


if __name__ == "__main__":
    sys.exit(main())
