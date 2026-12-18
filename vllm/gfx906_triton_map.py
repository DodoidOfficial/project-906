# SPDX-License-Identifier: Apache-2.0
"""Address -> kernel-name map for Triton loads, so a captured graph can be read as a list of
kernels rather than a list of pointers.

Companion to ``tools/gfx906_fence/hip_trace.c``. That shim enumerates the nodes of a captured
CUDA/HIP graph and names a kernel when ``dladdr`` can find a host stub. It cannot name a Triton
kernel: those are module functions, so the inventory printed ``module:0x7f8af884d430`` for 6 of
the 9 nodes on the engine's own sparse-decode call path. Addresses are per-process, so such a
line identifies nothing in the next run either -- which makes the inventory a list of mysteries
instead of a bill of materials.

Triton 3.8 provides a supported hook, called after every kernel image is loaded::

    knobs.runtime.kernel_load_end_hook(module, function, name, metadata_group, hash)

``function`` is the same handle the HIP layer launches and the same integer the shim prints, so
recording the pair is enough. Records are appended to ``$GFX906_HIP_TRACE_FILE`` (the shim's own
file, so the trace carries its own symbol table -- a map in a separate artifact is a map that
gets read without it) in the same ``# sym func=0x.. name=..`` format the shim emits for
``hipModuleGetFunction``. One format, two producers, one joiner
(``tools/gfx906_fence/join_inventory.py``).

Why this lives in ``vllm/`` and not only in ``tools/``: it must be installed in each TP8 worker
process before that worker compiles or loads anything, and worker launch is ``fork`` *or*
``spawn`` depending on environment -- a hook registered only in the API-server process is simply
absent from a spawned worker, and the failure is invisible (the inventory still has nodes, they
are just anonymous). Importing here, from ``vllm/v1/worker/gpu_worker.py``, makes installation a
property of the code path instead of a property of the launcher.

Enabled only when asked for: ``VLLM_GFX906_TRITON_MAP=1``, or any ``GFX906_HIP_TRACE_FILE``.
"""  # noqa: E501
from __future__ import annotations

import atexit
import os
import sys
import threading

_lock = threading.Lock()
_syms: dict[int, tuple[str, int, str]] = {}   # func -> (name, module, hash)
_installed = False
_writer_started = False
_dumps = 0
_hook_errors = 0


def enabled() -> bool:
    """True when an operator asked for a symbol map, by either switch.

    ``GFX906_HIP_TRACE_FILE`` alone counts: the map is only useful next to a trace, and requiring
    both switches produced traces with inventories and no symbols -- the worst outcome, because
    it looks like the graph contains anonymous work.
    """
    return bool(os.environ.get("VLLM_GFX906_TRITON_MAP", "")
                or os.environ.get("GFX906_HIP_TRACE_FILE", ""))


def _trace_path() -> str | None:
    """Resolve ``GFX906_HIP_TRACE_FILE`` the way the shim does: ``%p`` -> pid.

    TP8 means eight ranks inheriting one path. The shim substitutes its pid; if this side did
    not, eight processes would append to one file while each believed it owned the map.
    """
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
        # Never break a kernel load over a naming convenience. But count the loss and print it
        # in the map header: a silently incomplete map reproduces exactly the anonymous-inventory
        # problem this module exists to remove.
        _hook_errors += 1


def install() -> bool:
    """Register the Triton load hook. Idempotent; False if Triton refused the hook."""
    global _installed
    if _installed:
        return True
    try:
        from triton import knobs
        knobs.runtime.kernel_load_end_hook.add(_hook)
        _installed = True
    except Exception as exc:                       # pragma: no cover - defensive
        try:
            print(f"[gfx906-triton-map] install failed: {exc!r}", flush=True)
        except Exception:
            pass
        _installed = False
    return _installed


def dump(path: str | None = None, reason: str = "dump") -> int:
    """Append ``# symmap`` + ``# sym`` records. Returns entries written (0 if nowhere to write)."""
    global _dumps
    target = path or _trace_path()
    if not target:
        return 0
    with _lock:
        items = sorted(_syms.items())
        _dumps += 1
        n, nerr, tag = len(items), _hook_errors, _dumps
    try:
        lines = [f"# symmap pid={os.getpid()} n={n} dumps={tag} reason={reason}"
                 + (f" hook_errors={nerr}" if nerr else "")]
        lines += [f"# sym func=0x{f:x} mod=0x{m:x} name={nm} hash={h}"
                  for f, (nm, m, h) in items]
        # O_APPEND, matching the shim. Several ranks and forked children share the file pattern,
        # and a truncating open here would erase the very trace the map annotates.
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, ("\n".join(lines) + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        return 0
    return n


def _periodic_enabled() -> float:
    try:
        return float(os.environ.get("VLLM_GFX906_TRITON_MAP_EVERY", "5"))
    except ValueError:
        return 5.0


def _start_writer(period: float) -> None:
    """Rewrite the map whenever it grew. Independent of how the process dies.

    atexit alone was the first version, and it lost the map: the in-situ bench (anything using
    aiter's SharedSignalPool) tears down through os._exit, and a capture probe is killed on a
    timeout by design. A symbol table that survives only a polite exit is not an instrument.
    """
    global _writer_started
    if _writer_started or period <= 0:
        return
    _writer_started = True
    dump(reason="bootstrap")          # establish the file before any kernel exists

    def _loop():
        import time
        last = -1
        while True:
            time.sleep(period)
            with _lock:
                n = len(_syms)
            if n != last:
                try:
                    dump(reason="periodic")
                    last = n
                except Exception:
                    pass

    threading.Thread(target=_loop, daemon=True, name="gfx906-symmap").start()


def bootstrap(period: float | None = None) -> bool:
    """Install the hook, dump periodically and at exit. Call as early as the process can.

    Early matters: a kernel loaded before install() is invisible to the hook, and the map then
    lacks a name for an address the inventory still lists -- anonymous again, and the reader has
    no way to tell "not Triton" from "loaded too early".
    """
    if not install():
        return False
    atexit.register(lambda: dump(reason="atexit"))
    # Threads do not survive fork, but the hook (a Python object) does. Restart the writer in
    # every child, or a forked TP8 worker names its kernels in memory and writes nothing.
    os.register_at_fork(after_in_child=lambda: _start_writer(_periodic_enabled()))
    _start_writer(_periodic_enabled() if period is None else period)
    return True


def bootstrap_if_enabled() -> bool:
    """bootstrap() when an operator asked for it; never import Triton otherwise."""
    if not enabled():
        return False
    try:
        return bootstrap()
    except Exception:                               # pragma: no cover - defensive
        return False


def mark(text: str) -> None:
    """Write one ``# mark ...`` line into the HIP trace, from Python.

    Why this exists: the shim can enumerate and name every captured graph, but it cannot say WHICH
    capture phase a graph belongs to. That matters because the all-reduce algorithm is chosen by
    Python on the capture path and then frozen into the graph -- so "which graphs use the pull
    two-shot" is only answerable if the inventory knows whether a graph is a target-model decode, a
    drafter decode, or a prefill. vLLM logs those phases to its own log with no correlation to the
    trace, and trace records carry no timestamps.

    Gated on the trace path, NOT on the symbol map being enabled: marks are for whoever reads the
    inventory, and tracing can be on with the map off. Never raises -- a marker that can break the
    engine is a marker that will not be installed.
    """
    try:
        target = _trace_path()
        if not target:
            return
        line = f"# mark pid={os.getpid()} {text}\n".encode()
        _append_line(target, line)
    except Exception as exc:
        # Never raise into the engine, and never fail quietly: the first version of this function
        # swallowed FileNotFoundError because the trace DIRECTORY did not exist, so every mark was
        # dropped and the inventory read as if marks had never been asked for.
        global _mark_warned
        if not _mark_warned:
            _mark_warned = True
            print(f"[gfx906-triton-map] mark() failed (once): {exc!r} target={target!r}",
                  file=sys.stderr, flush=True)


_mark_warned = False


def _append_line(target: str, line: bytes) -> None:
    """One O_APPEND write, creating the parent directory if needed.

    O_APPEND matters: the shim writes graph records to the same file with the same flag, and a
    non-appending writer truncates everything the shim already recorded -- a bug that once made the
    inventory look like the shim had produced nothing at all.
    """
    try:
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    except FileNotFoundError:
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def symbol_map() -> dict[int, str]:
    """Snapshot of what has been learned (for tests and for in-process reporting)."""
    with _lock:
        return {f: nm for f, (nm, _m, _h) in _syms.items()}
