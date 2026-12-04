"""What the nodes run in place of `python -m sparkstreamer` (one copy per torchrun rank).

It is the repository's own command with one addition: once the frozen MiniMax-H3 base has been
sharded over the GPUs, the memory PyTorch kept from the unsharded copy is given back to the GPU
(`gc.collect()` + `torch.cuda.empty_cache()`).

Why: source-length inference loads the whole base (about 66 GB) on every GPU and then shards
it; PyTorch keeps the freed part cached. On 80 GB GPUs (8x A100 80 GB, measured 2026-12-05) that
leaves about 5 GB free on each card, NCCL cannot allocate the buffers of the first
sequence-parallel all_to_all, and the run stops with "NCCL Error 1: unhandled cuda error"
(NCCL_DEBUG=WARN shows "Cuda failure 2 'out of memory'"). After the release each card has about
55 GB free and the run completes. GPUs with more memory are unaffected either way.
"""
import os
import runpy
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
sys.path.insert(0, os.getcwd())  # the SparkDiffusion checkout (the nodes run with cwd = repo)

_TARGET = "sparkstreamer.backends.minimax_h3.full_inference"


def _patch(module) -> None:
    original = getattr(module, "build_source_student", None)
    if original is None:  # a repository version without this function: run it unchanged
        return

    def build_source_student(*args, **kwargs):
        import gc

        import torch

        result = original(*args, **kwargs)
        gc.collect()
        torch.cuda.empty_cache()
        return result

    module.build_source_student = build_source_student


def _install() -> None:
    import importlib.abc
    import importlib.util

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                _patch(module)

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, Finder())


if __name__ == "__main__":
    _install()
    sys.argv[0] = "sparkstreamer"
    runpy.run_module("sparkstreamer", run_name="__main__", alter_sys=True)
