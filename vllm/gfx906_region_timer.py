# SPDX-License-Identifier: Apache-2.0
"""Per-region DEVICE time, measured in situ, without a profiler.

Why this exists, and why it is not the graph-segment timer
---------------------------------------------------------
The step timer says `span=62.2 ms`; offline microbenchmarks sum to ~20 ms. Nothing in between has
ever attributed device time to a piece of the model, which is the actual reason ~42 ms is
"unattributed" -- the gap is an instrumentation gap, not yet a finding about the workload.

The direct instrument (event-record nodes inserted into a captured graph, so a replay reports its
own per-segment device times) was built and is in `tools/gfx906_fence/hip_trace.c`. It works up to
the last step and then the runtime says no: the instrumented clone IS the graph being replayed
(handle identity verified -- `[hip-trace] seg: instrumented exec=0x6e4c4b60` matched
`graph launch handle=0x6e4c4b60`), yet `hipEventElapsedTime` on events recorded by graph event
nodes returns 600 (invalid handle) forever. Plain `hipEventRecord` timings work fine on this ROCm
(the step timer uses them); events recorded *from inside a graph* do not yield elapsed times. That
is a runtime limitation, and the segment timer's output says so rather than reporting zeros.

So this module brackets NAMED REGIONS instead of graph segments, using the recording path that
does work. It answers a slightly different and still decisive question: for the real model at real
shapes, how much DEVICE time does each region take, and does the sum reach `span`? If it does not,
the missing time is not in any region -- which is the fork in the road the seam deltas could not
resolve, because a seam delta is a marginal cost and regions are a ledger.

The caveat that has to travel with every number
-----------------------------------------------
**Regions exist only in eager execution.** Inside a captured CUDA graph the Python regions are not
executed at replay time, so brackets are skipped while capturing (`is_current_stream_capturing`).
Numbers therefore come from an eager run: per-region DEVICE time is still the device doing those
kernels at those shapes, but host-side gaps between regions are eager gaps, not graph gaps. Read
per-region device milliseconds as comparable to offline prices; do NOT expect them to sum to the
graph-captured `span`, and do not compare an eager total against a graph total and call the
difference a finding.

Never synchronizes
------------------
Pairs are recorded on the current stream and polled with `query()`; elapsed time is computed only
once both endpoints are done. A `synchronize()` inside `execute_model` would change the very
pipelining under measurement -- which is how one earlier "host-bound" claim on this box had to be
retracted. A timer that paces the step measures its own pacing.
"""  # noqa: E501
from __future__ import annotations

import os
import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Any

_ENABLED = os.environ.get("VLLM_GFX906_REGION_TIMER", "") == "1"
_EVERY = int(os.environ.get("VLLM_GFX906_REGION_EVERY", "200") or 200)
_MAX_INFLIGHT = int(os.environ.get("VLLM_GFX906_REGION_MAX", "4096") or 4096)

_lock = threading.Lock()
_pending: list[tuple[str, Any, Any]] = []
_ms: dict[str, list[float]] = defaultdict(list)
#: depth 0 = top-level region, depth >= 1 = nested inside one. Summing across depths double
#: counts (a decoder_layer sample CONTAINS its self_attn and mlp samples), and presenting an
#: overlapping sum as a partition is a rule this project already has -- it just needed enforcing
#: in the one report that was most likely to be quoted.
_msd: dict[tuple[str, int], list[float]] = defaultdict(list)
_depth: dict[int, int] = {}
_counts: dict[str, int] = defaultdict(int)
_regions = 0
_skipped_capture = 0
_steps = 0
_last_report = 0
_started = False
_errors = {"_begin_errors": 0, "_end_errors": 0, "_dropped_backlog": 0, "_poller_errors": 0}
# begun vs regions: "hooks never fired" and "samples never collected" look identical from the
# outside (an empty report) and need opposite fixes. The first engine run produced exactly that
# empty report and the diagnosis took three runs because nothing distinguished the two.
_begun = 0
_ticks = 0


def _bump(key: str) -> None:
    """Count an internal failure. Cheap, lock-free-enough for a diagnostic."""
    try:
        _errors[key] += 1
    except Exception:
        pass


def enabled() -> bool:
    return _ENABLED


def _drain(force: bool = False) -> None:
    """Move completed event pairs into the aggregates. Never blocks.

    `force` is for teardown: without a final drain the last `--every` steps' work is simply never
    reported, and a report that silently stops early looks like a stable measurement.
    """
    global _regions
    if not _pending:
        return
    keep: list[tuple[Any, ...]] = []
    done: list[tuple[str, int, float]] = []
    for item in _pending:
        name, a, b, depth = item
        try:
            if a.query() and b.query():
                done.append((name, depth, a.elapsed_time(b)))
            elif not force:
                keep.append(item)
        except Exception:
            pass                      # a dropped pair is a smaller sample, never a wrong sample
    global _regions, _last_report
    with _lock:
        _pending[:] = keep
        for name, depth, ms in done:
            _ms[name].append(ms)
            _msd[(name, depth)].append(ms)
            _counts[name] += 1
            _regions += 1
        due = (_regions - _last_report) >= _EVERY
        _last_report = _regions
    if due:
        # Triggered by completed regions rather than by a step counter: the report cadence then
        # follows real measurement volume, and the module needs no hook into the step timer to
        # know when a step ended. Coupling them would also have meant choosing which of the four
        # generator paths in gfx906_step_timer owns a step -- a question this does not need to
        # answer to do its job.
        report("volume")


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    v = sorted(vals)
    i = min(len(v) - 1, max(0, int(q * (len(v) - 1))))
    return v[i]


def report(reason: str = "periodic") -> None:
    """Print one line per region. Machine-readable, self-describing, no column counting."""
    _drain(force=(reason != "periodic"))
    with _lock:
        snap = {k: list(v) for k, v in _ms.items()}
        steps = _steps
        skipped = _skipped_capture
    with _lock:
        begun0, ticks0, pend0 = _begun, _ticks, len(_pending)
    if not snap:
        # This branch is the ONLY thing that prints when the instrument finds nothing, so it has
        # to carry the same diagnostics as the success path. The first three engine runs printed
        # this line and told us nothing: "regions=0" cannot distinguish hooks-never-fired from
        # samples-never-collected, and those need opposite fixes.
        print(f"[region-timer] reason={reason} steps={steps} regions=0 "
              f"skipped_in_capture={skipped} begun={begun0} poller_ticks={ticks0} "
              f"pending={pend0}", flush=True)
        if begun0 == 0:
            print("  diagnosis: nothing was begun. The hooked modules are not on the executed "
                  "path -- check the 'hook <label>' lines against the modules this model actually "
                  "runs, or the model may not have run a forward at all.", flush=True)
        elif ticks0 == 0:
            print("  diagnosis: regions were begun but the collector never ticked: this process "
                  "has no poller thread (fork inherits flags, not threads).", flush=True)
        elif pend0 > 0:
            print(f"  diagnosis: {pend0} event pairs begun but never completed -- the end events "
                  "are not being reached (exceptions inside regions) or not being recorded.",
                  flush=True)
        else:
            print("  diagnosis: begun>0, poller alive, nothing pending and nothing completed -- "
                  "the event pairs are recorded but never report as done, which means they are "
                  "being recorded on a stream that is not this device's active stream.", flush=True)
        return
    errs = {k: v for k, v in _errors.items() if v}
    with _lock:
        begun, ticks = _begun, _ticks
        pend = len(_pending)
    print(f"[region-timer] reason={reason} steps={steps} "
          f"skipped_in_capture={skipped} begun={begun} poller_ticks={ticks} pending={pend}"
          + (f" internal_errors={errs}" if errs else ""), flush=True)
    if begun == 0:
        print("  diagnosis: NO region was ever begun -- the hooks are not on the executed path "
              "(module names matched the wrong submodules), not a collection problem.", flush=True)
    elif regions_done() == 0 and ticks > 0:
        print("  diagnosis: regions were begun but none completed -- poller is running "
              f"({ticks} ticks) and {pend} pairs are pending, so the event pairs are not "
              "finishing (never recorded, or recorded on a stream that is not being driven).",
              flush=True)
    elif ticks == 0:
        print("  diagnosis: poller never ticked -- the collector thread is not running in this "
              "process (fork inherits the 'started' flag but not the thread).", flush=True)
    print("  device ms per region -- med is the number to read; sum is NOT expected to equal a "
          "graph-captured span (regions only exist in eager)", flush=True)
    # Drop cleared-but-still-keyed regions. report() empties the value lists, so the next report
    # would otherwise print `n=0 med_ms=nan` lines and poison the sums with NaN -- a report that
    # prints NaN is one grep away from being misread as "zero".
    snap = {k: v for k, v in snap.items() if v}
    if not snap:
        return
    # One snapshot of (label, depth) -> samples drives everything below. `depth` is printed on
    # every line because the ledger cannot otherwise be read: a reader has to know whether `mlp`
    # sits INSIDE `decoder_layer` (contained, must not be added to a partition) or is called
    # outside it (a genuine sibling).
    msd = _msd_snapshot()
    depths: dict[str, set] = defaultdict(set)
    for (_nm, _dp) in msd:
        depths[_nm].add(_dp)
    # Depth 0 partitions the measured step; every deeper sample is contained in one of those.
    top: dict[str, list[float]] = defaultdict(list)
    for (nm, dp), v in msd.items():
        if dp == 0:
            top[nm] = v
    tot = sum(_pct(v, 0.5) for v in top.values())
    # OVERLAPPING on purpose: parents contain children, so this exceeds the step. It exists so a
    # reader can SEE the overlap (all > top) instead of assuming their sum is a partition.
    nested_tot = sum(_pct(v, 0.5) for v in snap.values())
    for name in sorted(snap, key=lambda n: -_pct(snap[n], 0.5) * len(snap[n])):
        v = snap[name]
        print(f"  region={name} n={len(v)} depth={sorted(depths.get(name, []))} "
              f"med_ms={_pct(v, 0.5):.3f} p90_ms={_pct(v, 0.9):.3f} sum_ms={sum(v):.1f}",
              flush=True)
    # The label has to match the arithmetic. An earlier version captioned a single sum "top-level
    # only" while accumulating every depth: the number agreed with its own caption by accident.
    print(f"  top_region_med_sum_ms={tot:.3f}  (depth-0 regions only: these partition the "
          f"measured step)", flush=True)
    print(f"  all_region_med_sum_ms={nested_tot:.3f}  (OVERLAPPING: decoder_layer contains its "
          "own self_attn and mlp; for spotting nesting, never for adding up)", flush=True)
    if top:
        print("  depth-0 regions (these DO partition the measured step):", flush=True)
        for name in sorted(top, key=lambda n: -_pct(top[n], 0.5)):
            v = top[name]
            print(f"    top={name} n={len(v)} depth=0 med_ms={_pct(v, 0.5):.3f} "
                  f"share={_pct(v, 0.5) / max(tot, 1e-9) * 100:.0f}%", flush=True)
    for k in snap:
        _ms[k].clear()
    with _lock:
        _msd.clear()


def note_step() -> None:
    """Count a step and print every `_EVERY` steps. Called from the step timer's tick."""
    global _steps
    with _lock:
        _steps += 1
        n = _steps
    if n % max(1, _EVERY) == 0:
        report("periodic")
    else:
        _drain()


@contextmanager
def region(name: str):
    """Bracket a region with timing events. Thin sugar over begin()/end().

    It used to duplicate them, and when begin() grew a nesting depth in its token the two drifted:
    region() kept building a 3-tuple, end() read token[3], and every bracketed region raised
    IndexError into a bare `except` -- 41 errors, no samples, and a report that still looked fine
    apart from being empty. One implementation, two spellings.

    The body is deliberately NOT wrapped in a broad except: a timer may swallow its own
    bookkeeping failures, never the failure of the code it measures.
    """
    tok = begin(name)
    try:
        yield
    finally:
        end(tok)


#: Module leaf-names worth a region in GLM-5.3-Flash. Matched on the LAST component of the
#: qualified name, so every layer's `self_attn` reports as one region instead of 45.
DEFAULT_MODULE_NAMES = (
    "self_attn", "cross_attn", "mlp", "indexer", "linear_attn", "kda",
    "mla", "mhc_pre", "mhc_post", "pre_mlp", "shared_expert",
)


def begin(name: str):
    """Open a region. Returns a token for end(), or None when not measuring.

    Why a functional form exists at all: `with region(...)` needs the wrapped body re-indented,
    and every engine site worth instrumenting sits deep inside a function with several return
    paths. Two calls that bracket existing code beat restructuring four files first.
    """
    if not _ENABLED:
        return None
    try:
        import torch
        if torch.cuda.is_current_stream_capturing():
            global _skipped_capture
            with _lock:
                _skipped_capture += 1
            return None
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        global _begun
        tid = threading.get_ident()
        with _lock:
            _begun += 1
            d = _depth.get(tid, 0)
            _depth[tid] = d + 1
        return (a, b, name, d)
    except Exception:
        _bump("_begin_errors")
        return None


def end(token) -> None:
    """Close a begin() token. Never raises, never fails silently.

    The token is (start_event, end_event, name, depth). When it was a 2-tuple while this function
    read token[2], every hook sample raised IndexError into a bare `except: pass` and the module
    reported nothing while looking healthy -- the silent-timer failure this file keeps promising
    not to have. Bookkeeping errors are counted and printed in the report line.
    """
    if token is None:
        return
    try:
        token[1].record()
        tid = threading.get_ident()
        with _lock:
            # Close the nesting level, but never below zero: an unbalanced pair (region raised,
            # post hook never ran) would otherwise drift depth upward forever and every later
            # sample would look nested, quietly emptying the top-level partition.
            d = _depth.get(tid, 1) - 1
            _depth[tid] = d if d > 0 else 0
            if len(_pending) < _MAX_INFLIGHT:
                _pending.append((token[2], token[0], token[1], token[3]))
            else:
                _bump("_dropped_backlog")
    except Exception:
        _bump("_end_errors")


def install_module_hooks(model, names=DEFAULT_MODULE_NAMES) -> int:
    """Bracket named submodules with region timers. Returns the number of modules hooked.

    Hooks rather than edited call sites: a forward pre hook and a forward hook give the same
    brackets, survive multiple return paths, and label each region with the module's own qualified
    name -- the label a reader can go find in source. Decoder layers are hooked unconditionally,
    because on the first engine run the *named* leaves matched modules that never executed and the
    report was an undiagnosable zero.

    Not measured: exceptions. If a module raises, its post hook never runs, the pair stays pending
    and reports nothing. A missing sample beats a half-measured interval.
    """
    if not _ENABLED or model is None:
        return 0
    import re as _re
    try:
        n = 0
        want = set(names)
        labels: list[str] = []
        for qual, mod in model.named_modules():
            leaf = qual.rsplit(".", 1)[-1] if qual else ""
            is_layer = _re.search(r"(^|\.)layers\.\d+$", qual) is not None
            if leaf not in want and not is_layer:
                continue
            label = "decoder_layer" if is_layer else (f"{leaf}@{qual}" if qual else leaf)
            labels.append(label)

            def _pre(m, args, _lbl=label):
                # The token has to travel between the two hooks, and a pre hook's return value is
                # an argument rewrite, not a carrier -- so it is stashed on the module and cleared
                # by the post hook. Re-entrant forwards of the same module would clobber the slot
                # and lose one sample, which is the safe direction.
                setattr(m, "_gfx906_tok", begin(_lbl))
                return None

            def _post(m, args, out):
                tok = getattr(m, "_gfx906_tok", None)
                m._gfx906_tok = None
                end(tok)
                return None

            mod.register_forward_pre_hook(_pre)
            mod.register_forward_hook(_post)
            n += 1
        print(f"[region-timer] module hooks installed on {n} modules "
              f"(names={','.join(sorted(want))}); eager-only: hooks skip during graph capture",
              flush=True)
        # Print WHAT matched. A count alone hid that 9 modules had been hooked, none executed, and
        # every later report was empty for a reason visible only by reading the module tree.
        for lbl in labels[:12]:
            print(f"  hook {lbl}", flush=True)
        if len(labels) > 12:
            print(f"  hook ... {len(labels) - 12} more", flush=True)
        return n
    except Exception as exc:
        print(f"[region-timer] module hook install failed: {exc!r}", flush=True)
        return 0


def install_module_hooks_if_enabled(model) -> int:
    try:
        return install_module_hooks(model)
    except Exception:
        return 0


def _msd_snapshot() -> dict[tuple[str, int], list[float]]:
    with _lock:
        return {k: list(v) for k, v in _msd.items()}


def regions_done() -> int:
    with _lock:
        return _regions


def stats() -> dict[str, Any]:
    with _lock:
        return {"regions_done": _regions, "steps": _steps, "errors": dict(_errors),
                "skipped_in_capture": _skipped_capture, "pending": len(_pending),
                "counts": dict(_counts)}


_poller_started = False


def _start_poller() -> None:
    """Collect completed event pairs on a timer. Without this the module deadlocks by design.

    The report trigger lives inside _drain() ("report every _EVERY completed regions"), and
    _drain() is called by report(). With no external caller, nothing drains, so the counter never
    grows, so the report is never due, so nothing drains -- which is exactly what happened on the
    first engine run: hooks installed on nine modules per rank, samples recorded all boot, and the
    only output was `regions=0` at exit. A sampling instrument needs its own cadence owner; it
    cannot rely on the thing it is sampling to come and read it.

    Threads do not survive fork, so this is restarted in every child (the TP8 workers are forked
    from the API-server process, which is where the hooks were installed).
    """
    global _poller_started
    if _poller_started or not _ENABLED:
        return
    _poller_started = True

    def _loop():
        import time
        while True:
            try:
                time.sleep(float(os.environ.get("VLLM_GFX906_REGION_POLL", "2") or 2))
            except ValueError:
                time.sleep(2.0)
            global _ticks
            _ticks += 1
            try:
                _drain()
            except Exception:
                _bump("_poller_errors")

    threading.Thread(target=_loop, daemon=True, name="gfx906-region-timer").start()


def install_atexit() -> None:
    """Final report at teardown. Idempotent."""
    global _started
    if _started or not _ENABLED:
        return
    _started = True
    import atexit
    atexit.register(lambda: report("atexit"))
    os.register_at_fork(after_in_child=lambda: _start_poller())
    _start_poller()


install_atexit()
