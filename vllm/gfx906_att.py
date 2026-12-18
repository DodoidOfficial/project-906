# SPDX-License-Identifier: Apache-2.0
"""In-situ ATT span bracketing for a vLLM worker.

The ATT collector (`tools/gfx906_fence/att/att_collector.cpp`, preloaded as `att_collector.so`) records
per-kernel device timestamps, but it only records between `att_begin` and `att_end`. Nothing in vLLM
calls those, so a window would boot, run, and produce nothing -- which on this box is indistinguishable
from "the kernels were fast". This module is the call site, and it is written so that every way it can
fail to measure prints a named reason.

Design decisions, each forced by a measurement rather than by taste:

* **One bracket around a span of steps, never per step.** Per-cycle re-arming was measured and is
  unreliable on this runtime: 20 per-step brackets produced records in 8 of 20 cycles at one CU target
  and 1 of 20 with a wider mask, with the first cycle taking everything. A single bracket around 40
  replays produced 1760 records, all with nonzero duration. So per-step boundaries come from dividing by
  the traced step count (the graph inventory already gives per-step kernel counts), not from re-arming.
* **Arm only after the compute queue exists.** HIP creates the queue lazily on first device use; arming
  earlier attaches the trace to a queue that never runs kernels, which returns success and yields an
  empty buffer. vLLM warms up before serving, so arming at a step index rather than at import is both
  simpler and correct -- and the default start index is past warmup for the same reason.
* **Argument order is `att_init(se_mask, target_cu, simd_sentinel, buffer_mb)`**, with `qidx` an
  `att_begin` argument. Passing them in the wrong order silently sets `se_mask=0`, which produces zero
  wave records from real work while every return code says success. Do not "tidy" this signature.
* **Never synchronize, never raise, never run under capture.** A sync inside the step loop would pace
  the very thing being measured; an exception would take down a TP8 worker mid-window.
"""

from __future__ import annotations

import ctypes
import os

_ENABLED = False
_TRIED = False
_LIB = None
_QIDX = 0
_STEPS_TARGET = 0
_STEPS_LEFT = 0
_STEPS_SEEN = 0
_ARMED = False
_GAVE_UP = False
_INIT_DONE = False
_ARM_AT = 0
_RANK_QUIETED = False


def _log(msg: str) -> None:
    # pid on every line: eight ranks share one window log, and the report splits per device by pid.
    print(f"[att-hook] pid={os.getpid()} {msg}", flush=True)


def gfx906_att_init() -> None:
    """Call once at worker start. Reads the env and reports what it found; never raises."""
    # _GAVE_UP must be in this list. Without it the INERT assignment below creates a LOCAL, the module
    # flag stays False, and the warning reprints on every step of every rank instead of once -- and
    # gfx906_att_state() lies about having given up. Found by the gate, not by reading.
    global _ENABLED, _GAVE_UP, _LIB, _QIDX, _STEPS_TARGET
    try:
        _ENABLED = os.environ.get("VLLM_GFX906_ATT", "0") == "1"
        if not _ENABLED:
            return
        _QIDX = int(os.environ.get("VLLM_GFX906_ATT_QIDX", "0"))
        _STEPS_TARGET = max(1, int(os.environ.get("VLLM_GFX906_ATT_STEPS", "20")))
        lib = ctypes.CDLL(None)
        if not hasattr(lib, "att_init") or not hasattr(lib, "att_begin"):
            # This is the failure that must not be quiet: an enabled flag with no shim in the global
            # namespace means either LD_PRELOAD was never set or it was REPLACED rather than appended.
            _log("ENABLED but att symbols are NOT in the global namespace -> INSTRUMENTATION INERT. "
                 "att_collector.so is not preloaded (LD_PRELOAD must APPEND, never replace). "
                 "No kernel timings will exist for this run.")
            _GAVE_UP = True
            return
        lib.att_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        lib.att_begin.argtypes = [ctypes.c_int]
        lib.att_begin.restype = ctypes.c_int
        lib.att_end.argtypes = [ctypes.c_char_p]
        lib.att_end.restype = ctypes.c_int
        _LIB = lib
        _log(f"enabled: span={_STEPS_TARGET} steps, qidx={_QIDX}, "
             f"start={os.environ.get('VLLM_GFX906_ATT_START', '20')}, "
             f"se_mask={os.environ.get('VLLM_GFX906_ATT_SE_MASK', '1')}, "
             f"target_cu={os.environ.get('VLLM_GFX906_ATT_TARGET_CU', '0')}, "
             f"buffer_mb={os.environ.get('VLLM_GFX906_ATT_BUFFER_MB', '32')}")
    except Exception as exc:  # pragma: no cover - instrument must never break the worker
        _GAVE_UP = True
        _log(f"init failed ({type(exc).__name__}: {exc}) -> INSTRUMENTATION INERT")


_RANK = None


def _tp_rank() -> int:
    """TP rank of this worker, resolved once and cached.

    All eight ranks run identical captured graphs, so tracing all eight buys a census eight times over and
    pays for it in pinned host pages and log volume. `VLLM_GFX906_ATT_RANKS` picks who gets traced.
    """
    global _RANK
    if _RANK is None:
        try:
            from vllm.distributed.parallel_state import get_tp_group
            _RANK = int(get_tp_group().rank_in_group)
        except Exception:
            _RANK = int(os.environ.get("VLLM_GFX906_ATT_ASSUME_RANK", "0"))
    return _RANK


def _rank_selected() -> bool:
    want = os.environ.get("VLLM_GFX906_ATT_RANKS", "all").strip()
    if want in ("", "all"):
        return True
    ranks = {r.strip() for r in want.split(",") if r.strip()}
    return str(_tp_rank()) in ranks


def _should_arm(seen: int, tokens: int | None) -> tuple[bool, str]:
    """Decide whether this step starts the traced span, and say why in the log line.

    Two triggers, because the two regimes have different bottlenecks and only one of them is a decode step.
    The floors computed from the checkpoint put decode ~10x off its byte floor (latency-bound) and prefill
    ~3x off fp16 FMA peak (compute-bound, no MFMA) -- so a census aimed at decode says nothing about a
    40 s prefill, and vice versa.

      step    : arm at VLLM_GFX906_ATT_START-th executed step (decode; default start 400, past warmup).
      prefill : arm at the first step whose scheduled-token count reaches MIN_TOKENS, i.e. a chunked
                prefill step. Capture and warmup forwards are small-batch, so a token threshold selects
                prefill without needing to know how many warmup steps happened -- which the worker does
                not tell us and which changes with every compile config.
    """
    trig = os.environ.get("VLLM_GFX906_ATT_TRIGGER", "step")
    if trig == "prefill":
        want = int(os.environ.get("VLLM_GFX906_ATT_MIN_TOKENS", "1024"))
        floor = int(os.environ.get("VLLM_GFX906_ATT_MIN_STEPS", "3"))
        if seen >= floor and tokens is not None and tokens >= want:
            return True, f"prefill trigger tokens={tokens}>={want} at step={seen}"
        return False, ""
    start_at = int(os.environ.get("VLLM_GFX906_ATT_START", "400"))
    if seen >= start_at:
        return True, f"step trigger step={seen}>={start_at}"
    return False, ""


def gfx906_att_step(scheduled_tokens: int | None = None) -> None:  # noqa: C901
    """Call once per executed step, at the TOP of the step (before executing it).

    Arming happens at the top of the first traced step and closing at the top of the step after the last
    traced one, so exactly `VLLM_GFX906_ATT_STEPS` steps run inside the bracket. Capture steps are skipped
    entirely -- arming inside a CUDA-graph capture would put HSA bookkeeping into the captured graph and
    the trace window would be meaningless.
    """
    global _TRIED, _ARMED, _STEPS_LEFT, _GAVE_UP, _STEPS_SEEN, _INIT_DONE, _ARM_AT, _RANK_QUIETED
    if not _INIT_DONE:
        # Lazy so the worker needs exactly one call site and cannot forget the init half of the pair.
        _INIT_DONE = True
        _TRIED = True
        gfx906_att_init()
    if not _ENABLED or _GAVE_UP or _LIB is None or gfx906_att_capturing():
        return
    if not _rank_selected():
        # Deliberately silent after the first report: eight ranks x thousands of steps of "not my turn"
        # is log noise that hides the lines that matter. The init line already said who is traced.
        if not _RANK_QUIETED:
            _RANK_QUIETED = True
            _log(f"skipped: rank={_tp_rank()} not in VLLM_GFX906_ATT_RANKS "
                 f"(this rank produces NO kernel timings by request)")
        return
    try:
        _STEPS_SEEN += 1
        if not _ARMED:
            ok, why = _should_arm(_STEPS_SEEN, scheduled_tokens)
            if not ok:
                return
            se_mask = int(os.environ.get("VLLM_GFX906_ATT_SE_MASK", "1"), 0)
            target_cu = int(os.environ.get("VLLM_GFX906_ATT_TARGET_CU", "0"))
            buffer_mb = int(os.environ.get("VLLM_GFX906_ATT_BUFFER_MB", "32"))
            # Order is load-bearing; see the module docstring.
            _LIB.att_init(se_mask, target_cu, -1, buffer_mb)
            rc = _LIB.att_begin(_QIDX)
            if rc not in (0, -8):
                _GAVE_UP = True
                _log(f"att_begin refused rc={rc} -> giving up after one attempt; this window has NO "
                     "kernel timings, which is an instrument failure, not a fast step.")
                return
            _ARMED = True
            _ARM_AT = _STEPS_SEEN
            _STEPS_LEFT = _STEPS_TARGET
            _log(f"ARMED at step={_STEPS_SEEN} (span={_STEPS_TARGET} steps) [{why}]")
            return
        _STEPS_LEFT -= 1
        if _STEPS_LEFT > 0:
            return
        rc = _LIB.att_end(b"span")
        _ARMED = False
        _GAVE_UP = True  # one span per worker per run; re-arming is the measured-unreliable path
        # steps_traced is what the report divides by. Without it the per-step column is unquotable.
        _log(f"SPAN CLOSED rc={rc} steps_traced={_STEPS_TARGET} "
             f"first_step={_ARM_AT} last_step={_ARM_AT + _STEPS_TARGET - 1}")
    except Exception as exc:  # pragma: no cover
        _GAVE_UP = True
        _log(f"step hook failed ({type(exc).__name__}: {exc}) -> span abandoned")


def gfx906_att_capturing() -> bool:
    """Capture state without synchronizing anything."""
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def gfx906_att_state() -> dict:
    """Introspection for tests and for the window log's final summary."""
    return {
        "enabled": _ENABLED,
        "lib_found": _LIB is not None,
        "armed": _ARMED,
        "gave_up": _GAVE_UP,
        "steps_seen": _STEPS_SEEN,
        "steps_target": _STEPS_TARGET,
        "tried": _TRIED,
    }
