"""Engine hooks, env-gated; with this directory on PYTHONPATH every Python process that imports the hooked vLLM module
(the engine's workers are spawned processes) gets the patch. Nothing is imported otherwise.
  FRT_PAGED_ATTN=1          the paged attention kernel for decode and verify steps (frt_paged_attn.py)
  FRT_DRAFT_SHORTLIST=file  the speculative drafter proposes from a short list of the vocabulary (frt_draft.py)
  FRT_MM_BLOCK_HASH=1       prefix-cache hashes of blocks completed while decoding cover every image (frt_block_hash.py)
Python runs one sitecustomize, the first on the path: the next one on the path (a host's own, when this directory is put
before it) is run from here."""
import os

_HOOKS = {}
if os.environ.get("FRT_PAGED_ATTN") == "1":
    _HOOKS["vllm.v1.attention.backends.flash_attn"] = ("frt_paged_attn", "frt_paged")
if os.environ.get("FRT_DRAFT_SHORTLIST"):
    _HOOKS["vllm.v1.spec_decode.llm_base_proposer"] = ("frt_draft", "frt_draft")
if os.environ.get("FRT_MM_BLOCK_HASH") == "1":
    _HOOKS["vllm.v1.core.kv_cache_utils"] = ("frt_block_hash", "frt_block_hash")

if _HOOKS:
    import importlib
    import importlib.abc
    import importlib.util
    import sys

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _HOOKS:
                return None
            hook, tag = _HOOKS.pop(name)
            if not _HOOKS:
                sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                try:
                    importlib.import_module(hook).install(module)
                except Exception as e:  # noqa: BLE001: the engine must still start
                    print(f"[{tag}] hook failed: {e!r}", flush=True)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


def _chain():
    import importlib.util
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        path = os.path.join(entry or ".", "sitecustomize.py")
        if os.path.abspath(entry or ".") != here and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_next_sitecustomize", path)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


_chain()
