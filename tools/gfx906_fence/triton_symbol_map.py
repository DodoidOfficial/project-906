"""Map Triton code-object addresses to kernel names, so the graph inventory can be read.

Why this exists. ``hip_trace.c`` can enumerate a captured CUDA/HIP graph and name kernels whose
host stub lives in a shared library (``dladdr`` finds ``void at::native::...``). It cannot name a
Triton kernel: those are loaded as *module* functions, so ``dladdr`` has nothing to say and the
inventory prints ``# kernel 1 module:0x7f8af884d430``. On the engine's own sparse-decode call
path that was 6 of 9 nodes -- a bill of materials where most of the line items are anonymous is
not a bill of materials. Addresses are also per-process, so they do not identify a kernel across
runs, which is the only thing makes a name useful.

Triton 3.8 gives us a supported way to close the loop instead of monkeypatching its internals:

    knobs.runtime.kernel_load_end_hook(module, function, name, metadata_group, hash)

``function`` is the same handle the HIP layer launches and the same integer the shim prints. So
this module records that triple and appends it to the trace as

    # sym func=0x7f8af884d430 mod=0x5d2c0 name=_qsa_sparse_paged_gqa_splitk_kernel hash=...

which the report joins against the inventory. The map lands in the SAME file as the trace because
the artifact should be self-describing: a trace whose symbol table lives somewhere else is a trace
that gets read without its symbols.

Two dump points, not one. Boot warmup loads most kernels, but ``20261125-2045`` logged ten
"JIT compilation during inference" warnings after server-ready, including the sparse split-K
kernel. A map written only after warmup would therefore be missing exactly the kernels that first
requests compile late, and a missing symbol reads as "not in the graph". So: dump on demand, and
dump again at exit.

Nothing here needs a boot, a GPU lease, or multi-GPU: it is a callback and a file writer.
"""
from __future__ import annotations

import atexit
import os
import threading
import traceback

_lock = threading.Lock()
_syms: dict[int, tuple[str, int, str]] = {}   # func -> (name, module, hash)
_installed = False
_dumps = 0
_hook_errors = 0


def _trace_path() -> str | None:
    """Resolve GFX906_HIP_TRACE_FILE the same way the shim does ('%p' -> pid)."""
    p = os.environ.get("GFX906_HIP_TRACE_FILE", "")
    if not p:
        return None
    return p.replace("%p", str(os.getpid())) if "%p" in p else p


def _hook(module, function, name, metadata_group=None, digest=None):
    global _hook_errors
    try:
        with _lock:
            _syms[int(function)] = (str(name), int(module) if module else 0,
                                    str(digest or ""))
    except Exception:
        # A symbol map must never break a kernel load. Count the loss instead: a map that is
        # quietly incomplete produces anonymous inventory lines, which is the bug this whole
        # module exists to remove.
        _hook_errors += 1


def install() -> bool:
    """Register the Triton load hook. Idempotent; returns True if the hook is active."""
    global _installed
    if _installed:
        return True
    try:
        from triton import knobs
        knobs.runtime.kernel_load_end_hook.add(_hook)
        _installed = True
    except Exception:
        sys_err = traceback.format_exc().strip().splitlines()[-1]
        try:
            print(f"[triton-symbol-map] install FAILED: {sys_err}", flush=True)
        except Exception:
            pass
        _installed = False
    return _installed


def dump(path: str | None = None, reason: str = "dump") -> int:
    """Append '# sym func=0x.. name=..' records. Returns the number written."""
    global _dumps
    target = path or _trace_path()
    if not target:
        return 0
    with _lock:
        items = sorted(_syms.items())
        _dumps += 1
        n = len(items)
        nerr = _hook_errors
        tag = _dumps
    try:
        lines = [f"# symmap pid={os.getpid()} n={n} dumps={tag} reason={reason}"
                 + (f" hook_errors={nerr}" if nerr else "")]
        lines += [f"# sym func=0x{f:x} mod=0x{m:x} name={nm} hash={h}"
                  for f, (nm, m, h) in items]
        # O_APPEND like the shim: several ranks and forked children share a path pattern and a
        # truncating open here would erase the trace the map is meant to annotate.
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, ("\n".join(lines) + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        return 0
    return n


def maybe_dump(reason: str = "checkpoint") -> None:
    """Dump if the operator asked for a map at all (either env switch)."""
    if os.environ.get("VLLM_GFX906_TRITON_MAP", "") or os.environ.get("GFX906_HIP_TRACE_FILE"):
        try:
            dump(path=os.environ.get("VLLM_GFX906_TRITON_MAP") or None, reason=reason)
        except Exception:
            pass


def bootstrap() -> None:
    """Install the hook and guarantee an exit-time dump. Call as early as possible.

    Early matters: kernels loaded before install() are invisible to the hook, and the map then
    lacks them while the inventory still lists their addresses -- anonymous lines again.
    """
    if not install():
        return
    atexit.register(lambda: dump(reason="atexit"))


if __name__ == "__main__":
    bootstrap()
    import runpy
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("usage: triton_symbol_map.py SCRIPT [args...]")
    script = sys.argv[1]
    # Drop our own argv[0] and the script path: the target's argparse must see exactly the
    # arguments meant for it, or it dies on 'unrecognized arguments' and the run looks like a
    # broken instrument rather than a broken command line.
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
