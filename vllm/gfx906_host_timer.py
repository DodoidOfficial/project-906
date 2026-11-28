# SPDX-License-Identifier: Apache-2.0
"""Host-side region timer for the engine loop. Opt-in: ``VLLM_GFX906_HOST_TIMER=1``.

Why this exists
===============
Window ``20261128-1636`` (``sparse_cg`` vs ``no_spec``, one boot) measured the wall step
against the device step:

    k=2:  wall 47.97 ms/step   span 40.99 ms   ->  +6.98 ms (+17.0%)
    k=0:  wall 33.95 ms/step   span 33.66 ms   ->  +0.29 ms (+0.9%)

``span`` is an event pair on the step's own stream, so host work between one step's
end-event and the next step's begin-event is outside it. Something on the speculative path
costs ~7 ms of host time per step and no instrument we own can say *which part*. This is
that instrument: ``time.perf_counter()`` around named engine-loop regions, in the
engine-core process, needing none of the profiling machinery that is blocked on this box
(per-dispatch tracing, ``rocprofv3``, ATT).

The property that makes it trustworthy
======================================
The device-stamp gap estimator in ``gfx906_step_timer.py`` was **retired** because its gap
sum exceeded the pass wall time (0.075 s of "gaps" inside 0.058 s of wall): overlapping or
stale stamps had been added up as if they were disjoint. This module cannot over-report by
construction, and says so out loud rather than relying on the reader:

* A step is opened with one wall-clock read and closed with another; every region is
  measured *inside* that interval, and the per-step attributed total is kept beside the
  per-step wall total.
* At close, attributed > wall is counted as ``over_attribution`` and **reported as an
  anomaly**, never silently absorbed into a median.
* A region opened with no step open is counted (``outside_step``) and dropped. A region
  still open at close is counted (``open_at_close``). A step opened twice is counted
  (``unclosed_step``). Nesting is counted (``nested``) because nested regions would make
  "attributed" double-count -- nesting is a wiring bug here, not a feature.
* Coverage is printed on every report: ``attributed X of Y ms (Z%)`` with the named
  remainder being *host work outside every region*, which is a result, not a failure.
* Below ``VLLM_GFX906_HOST_TIMER_MIN`` samples it refuses to print aggregates: "insufficient
  samples" beats a confident median off four steps.
* It prices itself: the median cost of an empty region is printed with the numbers, so the
  reader knows what the instrument adds.

Medians do not add. The per-step attributed figure is measured per step, not summed from
per-region medians, and the report says which is which.

What it is not
==============
Not a device profiler (it cannot see inside a captured graph -- that is the residue
question, §Q2 of the external brief), and not a replacement for the span: the two are meant
to be read together, ``host step total`` against ``span_decode_ms`` against ``tpot_med_ms``.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import threading
import time
from typing import Any

_ENABLED = (os.environ.get("VLLM_GFX906_HOST_TIMER", "") or "") == "1"
_EVERY = int(os.environ.get("VLLM_GFX906_HOST_TIMER_EVERY", "200") or 200)
_MIN = int(os.environ.get("VLLM_GFX906_HOST_TIMER_MIN", "32") or 32)
_CAP = int(os.environ.get("VLLM_GFX906_HOST_TIMER_CAP", "20000") or 20000)
# Slack for the closing comparison. Attributed can legitimately exceed wall by nanoseconds
# on a single reading because the two perf_counter calls bracket the region reads; anything
# larger is a wiring bug and must be reported as one.
_TOL_MS = 0.001

# Bound here at import so a test can spy on the clock by replacing the module attribute.
_pc = time.perf_counter

_totals: list[float] = []
_attrib: list[float] = []
_regions: dict[str, list[float]] = {}
_costs: list[float] = []           # self-cost: an empty region, timed
_counts: dict[str, int] = {}
_labels: dict[str, Any] = {}
_step: dict[str, Any] | None = None
_reported = 0


def _bump(key: str) -> None:
    _counts[key] = _counts.get(key, 0) + 1


def enabled() -> bool:
    return _ENABLED


def reset() -> None:
    """Drop everything. Tests, and any caller that must not inherit a prior phase."""
    global _step, _reported
    _totals.clear()
    _attrib.clear()
    _regions.clear()
    _costs.clear()
    _counts.clear()
    _labels.clear()
    _step = None
    _reported = 0


def note(label: str, value: Any) -> None:
    """Provenance for the report header (spec depth, step_fn, tp size). Last write wins."""
    if _ENABLED:
        _labels[label] = value


def capturing() -> bool:
    """True while this process is capturing a CUDA graph.

    The engine loop never captures, but the worker imports this module too and a timing
    call inside a capture would bake a region into the graph. Checked once per step, not
    once per region, because the check is a driver call.
    """
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class _Null:
    """Returned when disabled: a single shared object, so the disabled path allocates
    nothing and cannot be confused with a real region (tests check identity)."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


_NULL = _Null()


def step_begin(labels: dict[str, Any] | None = None) -> None:
    if not _ENABLED:
        return
    global _step
    if _step is not None:
        # Overlapping steps would make every "inside the step" claim false.
        _bump("unclosed_step")
    _step = {"t0": _pc(), "regions": {}, "attrib": 0.0, "depth": 0,
             "capturing": capturing()}
    if labels:
        _labels.update(labels)


def step_end() -> None:
    if not _ENABLED:
        return
    global _step, _reported
    st = _step
    if st is None:
        _bump("close_without_open")
        return
    _step = None
    total = (_pc() - st["t0"]) * 1e3
    if st["depth"]:
        _bump("open_at_close")
    if st["capturing"]:
        _bump("capture_skips")
        return                     # never record timings from a capture pass
    attr = st["attrib"]
    if attr > total + _TOL_MS:
        # The retired instrument's exact failure mode, named at the moment it happens.
        _bump("over_attribution")
    _totals.append(total)
    _attrib.append(min(attr, total))
    for name, vals in st["regions"].items():
        _regions.setdefault(name, []).extend(vals)
    if len(_totals) % _EVERY == 0:
        _reported += 1
        report(f"every {_EVERY} steps")


def region(name: str):
    """Time a host-side region inside the open step. No-op object when disabled."""
    if not _ENABLED:
        return _NULL
    return _Region(name)


class _Region:
    """A measured region. A class rather than a contextmanager generator so the enabled
    path costs one allocation and two clock reads, and so nesting is detectable."""

    __slots__ = ("_name", "_t0", "_st")

    def __init__(self, name: str) -> None:
        self._name = name
        self._t0 = 0.0
        self._st: dict[str, Any] | None = None

    def __enter__(self) -> None:
        if not _ENABLED:
            return None
        st = _step
        if st is None or st["capturing"]:
            if st is None:
                _bump("outside_step")
            return None
        if st["depth"]:
            _bump("nested")       # would make "attributed" double-count
        st["depth"] += 1
        self._st = st
        self._t0 = _pc()
        return None

    def __exit__(self, *exc: Any) -> bool:
        st = self._st
        if st is None:
            return False
        self._st = None
        dt = (_pc() - self._t0) * 1e3
        st["depth"] -= 1
        st["regions"].setdefault(self._name, []).append(dt)
        st["attrib"] += dt
        return False


@contextlib.contextmanager
def self_cost_probe() -> Any:
    """Time an empty region, to price the instrument on the box it runs on."""
    if not _ENABLED:
        yield None
        return
    t0 = _pc()
    yield None
    _costs.append((_pc() - t0) * 1e6)      # microseconds


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def stats() -> dict[str, Any]:
    """Machine-readable view, so a gate can assert on content instead of scraping text."""
    return {
        "enabled": _ENABLED,
        "steps": len(_totals),
        "total_med_ms": _pct(_totals, 0.5),
        "total_p95_ms": _pct(_totals, 0.95),
        "attrib_med_ms": _pct(_attrib, 0.5),
        "coverage": (_pct(_attrib, 0.5) / _pct(_totals, 0.5)) if _totals else None,
        "regions": {n: {"n": len(v), "med_ms": _pct(v, 0.5), "p95_ms": _pct(v, 0.95),
                        "max_ms": max(v) if v else None}
                    for n, v in _regions.items()},
        "counters": dict(_counts),
        "labels": dict(_labels),
        "self_cost_med_us": _pct(_costs, 0.5),
    }


def report(reason: str = "final", logger: Any = None) -> dict[str, Any]:
    """Print the report. Returns the same dict it printed, for tests and for logs."""
    st = stats()
    if logger is None:
        try:
            from vllm.logger import init_logger
            logger = init_logger("vllm.gfx906_host_timer")
        except Exception:                                   # pragma: no cover
            import sys
            print(f"[host-timer] (no logger) report={reason}", file=sys.stderr)
            return st
    head = (f"[host-timer] report={reason} steps={st['steps']} "
            f"pid={os.getpid()} tid={threading.get_ident()}")
    if _labels:
        head += "  " + " ".join(f"{k}={v}" for k, v in sorted(_labels.items()))
    logger.info(head)
    if st["steps"] < _MIN:
        # Refuse to be a number. A median off four steps is how a broken instrument gets
        # believed: it always looks like a measurement.
        logger.info(f"[host-timer]   INSUFFICIENT SAMPLES (n={st['steps']} < {_MIN}): "
                    f"no aggregate printed. Increase VLLM_GFX906_HOST_TIMER_MIN only if "
                    f"the run is genuinely that short.")
        return st
    tm, am = st["total_med_ms"], st["attrib_med_ms"]
    logger.info(f"[host-timer]   step total (wall, host): med {tm:.3f} ms "
                f"p95 {st['total_p95_ms']:.3f} max {max(_totals):.3f} n={st['steps']}")
    for name in sorted(_regions, key=lambda n: -_pct(_regions[n], 0.5)):
        r = st["regions"][name]
        logger.info(f"[host-timer]   region {name:<22s} med {r['med_ms']:8.3f} ms "
                    f"p95 {r['p95_ms']:8.3f} max {r['max_ms']:8.3f} n={r['n']} "
                    f"({100.0 * r['med_ms'] / tm:5.1f}% of step median)")
    logger.info(f"[host-timer]   attributed med {am:.3f} ms of {tm:.3f} ms step = "
                f"{100.0 * (am / tm) if tm else float('nan'):.1f}%; the remainder is host "
                f"work OUTSIDE every named region (IPC, waiting, or regions not named yet)")
    if "wait_model" in _regions and tm:
        nw = tm - _pct(_regions["wait_model"], 0.5)
        logger.info(f"[host-timer]   step EXCLUDING wait_model: {nw:.3f} ms -- this is the "
                    f"figure to compare against the wall-minus-span gap")
    logger.info(f"[host-timer]   instrument cost: empty region med "
                f"{st['self_cost_med_us']:.2f} us (n={len(_costs)})")
    # Anomalies, printed always (including the good news): a silent anomaly counter is how
    # the retired gap instrument stayed believed for a window.
    bad = {k: v for k, v in st["counters"].items() if v}
    logger.info("[host-timer]   counters: "
                + (", ".join(f"{k}={v}" for k, v in sorted(bad.items()))
                   if bad else "clean (no nesting, no stray regions, no over-attribution)"))
    if "over_attribution" in bad:
        logger.warning(f"[host-timer]   {bad['over_attribution']} step(s) where attributed "
                       f"> wall: regions overlap or a step was opened twice. Treat the "
                       f"region split for this pass as UNTRUSTWORTHY.")
    return st


def install() -> None:
    """Register the at-exit report. Called from the engine core on construction."""
    if _ENABLED:
        atexit.register(lambda: report("at exit"))
