# SPDX-License-Identifier: Apache-2.0
"""Attribute the TRANSIENT peak activation memory of the profiling pass.

WHAT THE NUMBER ACTUALLY IS
---------------------------
``gpu_worker`` prints ``peak_activation_memory``. It is not a resident
tensor. ``vllm/utils/mem_utils.py`` defines it as::

    transient_peak_headroom = after_profile.torch_peak - after_profile.torch_allocated

i.e. the gap between the highest allocation PyTorch ever reached *during* the
profiling forward pass and what was still allocated when the pass ended. On
this box that is ~1.39 GiB at a 2048-token chunk.

Two consequences, one of which already cost a wrong guess:

* A snapshot taken *after* the pass cannot see it -- the blocks have been
  freed. Anything that searches the post-pass heap for a persistent buffer of
  that size finds nothing.
* The "1.18 GiB = fp32 all-vocab logits at chunk 2048" hypothesis was refuted
  on two independent grounds: vLLM computes logits only for the last token of
  each request (``logits_indices = query_start_loc[1:] - 1``), and the number
  is a transient peak rather than a buffer at all.

HOW THIS ATTRIBUTES IT
----------------------
Record the caching allocator's alloc/free timeline *across* the pass, then
replay that timeline offline to find the instant of maximum live bytes and
report which allocation stacks were live at that instant.

    # record (adds VLLM_GFX906_MEM_ATTRIB to the environment of the server)
    VLLM_GFX906_MEM_ATTRIB=/tmp/glm_mem.pickle vllm serve ...

    # analyse (no GPU needed)
    python -m vllm.gfx906_mem_attrib /tmp/glm_mem.pickle

Disabled, every entry point returns immediately and nothing is recorded, so an
unset variable cannot change serving behaviour.

INSTRUMENT DISCIPLINE
---------------------
This module prints what it did in every case, including failure, and refuses
to let a zero-event recording read as "no transient". An instrument that
silently produces nothing looks exactly like a component that costs nothing;
that mistake has been made in this workspace before (the AR census that "never
reached"), so the failure modes here are loud.
"""

from __future__ import annotations

import os
import pickle
import sys
from contextlib import contextmanager

ENV_PATH = "VLLM_GFX906_MEM_ATTRIB"

#: Frees appear as free_requested/free_completed in the event timeline, not
#: "free". Missing them silently makes the running total only ever grow, which
#: produces a large fake peak (observed: 16.2 GiB instead of the real 1.33 GiB).
FREE_ACTIONS = ("free_requested", "free_completed", "free")
ENV_ENTRIES = "VLLM_GFX906_MEM_ATTRIB_ENTRIES"
DEFAULT_ENTRIES = 4_000_000

_LOG_PREFIX = "[gfx906-mem-attrib]"


def _log(msg: str) -> None:
    print(f"{_LOG_PREFIX} {msg}", file=sys.stderr, flush=True)


def enabled() -> bool:
    return bool(os.environ.get(ENV_PATH))


def actual_path() -> str | None:
    """The per-process output path.

    vLLM runs one worker process per rank and every one of them sees the same
    environment, so a single path would be written by 8 processes and only the
    last would survive. The pid is therefore part of the filename.
    """
    base = os.environ.get(ENV_PATH)
    if not base:
        return None
    root, ext = os.path.splitext(base)
    return f"{root}.{os.getpid()}{ext or '.pickle'}"


@contextmanager
def record():
    """Record the allocator timeline for the enclosed block. No-op if unset."""
    path = actual_path()
    if not path:
        yield
        return

    try:
        import torch
    except Exception as exc:  # pragma: no cover - torch is a hard dep here
        _log(f"torch import failed ({exc!r}); NO DATA WILL BE PRODUCED")
        yield
        return

    api = getattr(getattr(torch, "cuda", None), "memory", None)
    api = getattr(api, "_record_memory_history", None)
    dump = getattr(getattr(torch.cuda.memory, "_dump_snapshot", None), "__call__", None)
    if api is None or dump is None:
        _log(
            "torch.cuda.memory._record_memory_history / _dump_snapshot are not "
            "available in this build -- NO DATA WILL BE PRODUCED"
        )
        yield
        return

    entries = DEFAULT_ENTRIES
    raw = os.environ.get(ENV_ENTRIES)
    if raw:
        try:
            entries = int(raw)
        except ValueError:
            _log(f"{ENV_ENTRIES}={raw!r} is not an integer; using {DEFAULT_ENTRIES}")

    try:
        api(max_entries=entries)
    except Exception as exc:
        _log(f"failed to start recording ({exc!r}); NO DATA WILL BE PRODUCED")
        yield
        return

    _log(f"recording started (max_entries={entries}) -> {path}")
    wrote = False
    try:
        yield
    finally:
        try:
            torch.cuda.memory._dump_snapshot(path)
            wrote = True
        except Exception as exc:
            _log(f"dump FAILED ({exc!r}); no file written")
        finally:
            try:
                api(enabled=False)
            except Exception:
                pass

    if wrote:
        try:
            events = _load_events(path)
            n = sum(len(t) for t in events)
        except Exception as exc:
            _log(f"wrote {path} but could not read it back ({exc!r})")
            return
        _log(f"wrote {path} ({n} timed events)")
        if n == 0:
            _log(
                "ZERO events recorded -- the instrument did not fire. Do NOT read "
                "this as 'there is no transient'; the recording is simply empty."
            )


def _load_snapshot(path: str):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_events(path: str) -> list[list[dict]]:
    """Return the per-device alloc/free event timelines from a snapshot."""
    snap = _load_snapshot(path)
    traces = None
    if isinstance(snap, dict):
        traces = snap.get("device_traces")
    # Older/newer torch may hand back an object with the same attribute.
    if traces is None:
        traces = getattr(snap, "device_traces", None)
    if traces is None:
        raise ValueError("snapshot has no 'device_traces' key")
    # A single-device trace may be returned unwrapped.
    if traces and isinstance(traces[0], dict):
        traces = [traces]
    return [t for t in traces if t]


#: Frames belonging to the recorder itself. The innermost frames of every
#: allocation are this machinery, so taking frames[0] attributes everything to
#: "torch::unwind::unwind()".
_NOISE = ("unwind", "CapturedTraceback", "gather_with_cpp", "memory_snapshot",
          "CUDACachingAllocator")


def _fmt(f: dict) -> str:
    name = (f.get("name") or "?")
    fn = f.get("filename") or ""
    line = f.get("line")
    base = os.path.basename(fn) if fn else "?"
    # Keep C++ template noise out of the label.
    short = name.split("(")[0][:60]
    return f"{base}:{line} {short}" if line else f"{base} {short}"


def _frame_label(frames) -> str:
    if not frames:
        return "<no stack>"
    if not isinstance(frames[0], dict):
        return str(frames[0])
    # 1) the innermost real Python frame is the useful attribution
    for f in frames:
        fn = f.get("filename") or ""
        if fn.endswith(".py") and "memory_snapshot" not in fn:
            return _fmt(f)
    # 2) otherwise the innermost non-recorder frame (C++ / no python stack)
    for f in frames:
        name = f.get("name") or ""
        fn = f.get("filename") or ""
        if not any(n in name or n in fn for n in _NOISE):
            return _fmt(f)
    return _fmt(frames[0])


def replay_peak(events: list[dict]):
    """Replay one device's timeline. Return (peak_bytes, live_at_peak, n_events).

    ``live_at_peak`` maps a frame label -> bytes live at the peak instant, so
    the total across labels equals ``peak_bytes`` (a true partition, not an
    overlapping sum).
    """
    live: dict[int, tuple[int, str]] = {}
    total = 0
    peak = 0
    peak_live: dict[int, tuple[int, str]] = {}
    n = 0
    for ev in events:
        action = ev.get("action")
        if action == "alloc":
            addr = ev.get("addr")
            size = int(ev.get("size") or 0)
            label = _frame_label(ev.get("frames"))
            # The allocator reuses addresses. If an address is re-allocated
            # without an observed free, the old block must still be credited or
            # the running total drifts upward forever.
            prev = live.get(addr)
            if prev is not None:
                total -= prev[0]
            live[addr] = (size, label)
            total += size
            n += 1
            if total > peak:
                peak = total
                peak_live = dict(live)
        elif action in FREE_ACTIONS:
            prev = live.pop(ev.get("addr"), None)
            if prev is not None:
                total -= prev[0]
    by_label: dict[str, int] = {}
    for size, label in peak_live.values():
        by_label[label] = by_label.get(label, 0) + size
    return peak, by_label, n


def analyze(path: str, top: int = 15) -> int:
    """Print the attribution report. Returns a process exit code."""
    if not os.path.exists(path):
        _log(f"{path} does not exist -- was {ENV_PATH} set when the server booted?")
        return 2
    try:
        traces = _load_events(path)
    except Exception as exc:
        _log(f"could not read {path}: {exc!r}")
        return 1
    if not traces:
        _log(f"{path} contains no device traces; the recording is empty")
        return 1

    total_events = sum(len(t) for t in traces)
    print(f"{_LOG_PREFIX} {path}: {len(traces)} device trace(s), {total_events} events")
    if total_events == 0:
        _log(
            "ZERO events -- the instrument did not fire. Refusing to report a "
            "peak from an empty recording."
        )
        return 1

    worst = (0, {}, -1)
    for i, trace in enumerate(traces):
        peak, by_label, n = replay_peak(trace)
        print(
            f"  device[{i}]: {n} allocations, peak live {_gib(peak):.3f} GiB"
        )
        if peak > worst[0]:
            worst = (peak, by_label, i)

    peak, by_label, dev = worst
    if peak <= 0:
        _log("no positive peak found; recording looks unusable")
        return 1

    print()
    print(f"PEAK on device[{dev}]: {_gib(peak):.3f} GiB live simultaneously")
    print(f"{'bytes GiB':>10}  {'%':>6}  attribution (top allocation stack)")
    print(f"{'-'*10}  {'-'*6}  {'-'*60}")
    for label, size in sorted(by_label.items(), key=lambda kv: -kv[1])[:top]:
        print(f"{_gib(size):>10.3f}  {size / peak * 100:>5.1f}%  {label}")
    total_labelled = sum(by_label.values())
    if total_labelled != peak:
        _log(
            f"attribution is NOT a partition: labelled {_gib(total_labelled):.3f} GiB "
            f"vs peak {_gib(peak):.3f} GiB. Do not quote these percentages."
        )
    shown = sum(s for _, s in sorted(by_label.items(), key=lambda kv: -kv[1])[:top])
    rest = peak - shown
    if rest > 0:
        extra = max(0, len(by_label) - top)
        print(f"{_gib(rest):>10.3f}  {rest / peak * 100:>5.1f}%  <{extra} more stacks>")
    print()
    print(
        "Note: this peak is the allocator's peak DURING the run. The boot line's\n"
        "'peak activation' is (torch_peak - torch_allocated) measured AFTER the\n"
        "pass, so the two differ by whatever stayed alive. Compare them, do not\n"
        "assume equality."
    )
    return 0


def _gib(n: int) -> float:
    return n / (1 << 30)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"usage: python -m vllm.gfx906_mem_attrib <snapshot.pickle> [top]")
        raise SystemExit(2)
    raise SystemExit(analyze(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15))
