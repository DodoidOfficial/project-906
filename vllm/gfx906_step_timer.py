# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Per-region ms/step budget instrumentation (LAB-6 / #50).

The fork's A/B discipline leads with **ms/step** because acceptance and t/s are
chaotic on this stack, but every spec-decode argument so far has had to infer the
step budget from totals (tokens/step x t/s) instead of measuring it in parts. This
module measures the parts.

Design constraints, both from #50's gate:

* **Graph-safe.** Only ``time.perf_counter()`` on the calling thread: no CUDA
  calls, no synchronisation, no allocations. Nothing here can perturb capture or
  replay, and a region that happens to be inside a captured graph still measures
  the *host* dispatch around it (which is what a replay costs on this stack --
  see the launch-overhead findings in DEVLOG-tp2-dense.md S7).
* **Opt-in and cheap.** ``VLLM_GFX906_STEP_TIMER=1`` enables it; disabled, each
  region is one ``if`` and a shared no-op context manager, so the overhead is a
  branch (~40 ns). Enabled, it is two perf_counter calls plus a float add per
  region (~1 us), i.e. <1 % of a ~40 ms MTP step with five regions.

What ``wall=`` means -- read this before quoting a number
  ``wall=`` is ``time.perf_counter()`` around ``execute_model`` with **no device
  synchronisation**, so it is HOST SUBMISSION time. On a host-bound step the two
  agree and the number is fine; on a step whose launches got cheap it silently
  stops meaning anything about the GPU. That is not hypothetical: on 2026-11-22 the
  fused mHC arm reported ``wall=33.9 ms/step`` while client-side throughput said the
  GPU was still taking ~107 ms, and a "~70 t/s" claim was published off the 33.9.
  The measured number was 17.9 t/s. Any step whose host dispatch is faster than its
  GPU work -- which is precisely the goal of every optimisation in this directory --
  will produce a ``wall=`` that understates the step.

  ``VLLM_GFX906_STEP_TIMER_SYNC=1`` ends the ambiguity by synchronising the device
  at the end of each timed step, so ``wall=`` includes GPU completion. Two things
  follow, and both are printed rather than left to memory: the report line carries
  ``mode=synced`` or ``mode=host-only``, and a synced run is no longer a serving
  measurement, because the sync destroys host/GPU overlap. Use synced mode to learn
  what the GPU costs; use host-only mode (and client-side TPOT) to learn what the
  user experiences. Never compare a synced number to an unsynced one.

Reporting: every ``VLLM_GFX906_STEP_TIMER_EVERY`` steps (default 100) a one-line
table is emitted at INFO with the mean ms per region, plus the unattributed
remainder against the measured step wall. The remainder is the point: if the
regions do not sum to the step, the missing time is somewhere nobody has hooked
yet.

Where the hooks live (2026-10-26, and this map is the point of the module):

* ``prep_inputs`` and ``attn_metadata`` are hooked in **both** runners -- the V1
  ``v1/worker/gpu_model_runner.py`` and the V2 ``v1/worker/gpu/model_runner.py``,
  which is the default since 0.30. Instrumenting only V1 produced a report where
  every region was zero and ``unaccounted`` was the whole step; the gate (region
  sum versus step wall) is what caught it.
* ``gen_draft`` is V1-only. In V2 drafting happens inside the speculator
  (``v1/worker/gpu/spec_decode/speculator.py:74`` ``propose``), which subclasses
  override, so a hook needs a wrapper per implementation rather than one call site.
* ``ctx_kv`` is not hooked: our FA backend has
  ``forward_includes_kv_cache_update = False`` and the write runs inside the
  compiled/captured model, where a Python hook would only ever fire in eager
  mode -- measuring it that way would understate production.

Typical use from a bench or a serving run::

    VLLM_GFX906_STEP_TIMER=1 VLLM_GFX906_STEP_TIMER_EVERY=50 vllm serve ...
"""

import os
import atexit
import time
from collections.abc import Iterator
from contextlib import contextmanager

from vllm.logger import init_logger

logger = init_logger(__name__)

# Reporting order; anything a future hook adds is appended after these rather
# than silently dropped from the line.
_REGIONS = (
    "prep_inputs",
    "attn_metadata",
    "ctx_kv",
    "gen_draft",
)


def _flag(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _device_sync() -> str:
    """Block until the device is idle. Returns an outcome tag, never raises.

    Kept separate from the timer so tests can substitute it and so the capture guard
    exists in exactly one place: synchronising a stream while it is being captured
    invalidates the capture, which would break every run that merely turned on a
    stopwatch. Same reasoning for the no-device case -- this module is imported on
    CPU-only hosts and in unit tests.
    """
    try:
        import torch
    except Exception:  # pragma: no cover - torch is a hard dependency in serving
        return "no-torch"
    try:
        if not torch.cuda.is_available():
            return "no-device"
        if torch.cuda.is_current_stream_capturing():
            return "capturing"
        torch.cuda.synchronize()
    except Exception:  # pragma: no cover - never fail a step for a stopwatch
        return "error"
    return "synced"


class _StepTimer:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sums: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.steps = 0
        self.last_report_step = 0
        self.enabled = _flag("VLLM_GFX906_STEP_TIMER", "0") == "1"
        self.sync = _flag("VLLM_GFX906_STEP_TIMER_SYNC", "0") == "1"
        try:
            self.every = max(1, int(_flag("VLLM_GFX906_STEP_TIMER_EVERY", "100")))
        except ValueError:
            self.every = 100
        # Wall-clock cadence, not just step cadence, and this is why it exists: a
        # 32k/64-token bench produced ~200 steps total, warm-up ate the first 100, so a
        # step-only cadence emitted exactly ONE report -- at teardown, 18 s after the
        # driver had already built the summary. Both dense baselines therefore recorded
        # step_ms_mean=None and run_window.sh repeated the entire pass: six boots spent
        # to re-derive a stopwatch artifact (20261124-0532 -> 20261124-0632). Elapsed
        # time makes a short bench measurable; the teardown flush below makes it
        # impossible to miss.
        try:
            self.report_seconds = max(1.0, float(
                _flag("VLLM_GFX906_STEP_TIMER_SECONDS", "15")))
        except ValueError:
            self.report_seconds = 15.0
        self.last_report_wall = time.monotonic()
        self.finalized = False
        # Per-window diagnostics: how many steps actually got a device sync, and why
        # the ones that did not ("capturing" during warmup, "no-device" on CPU).
        # A synced run where every sync was skipped would otherwise be reported as
        # if it measured GPU time.
        self.syncs = 0
        self.sync_skips: dict[str, int] = {}
        self.in_step = False

    @contextmanager
    def region(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sums[name] = self.sums.get(name, 0.0) + (time.perf_counter() - start)
            self.calls[name] = self.calls.get(name, 0) + 1

    @contextmanager
    def step(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.in_step = True
        try:
            with self.region("step_wall"):
                yield
                if self.sync:
                    # Inside the timed region on purpose: a sync after the clock
                    # stops would measure exactly what it is meant to fix.
                    outcome = _device_sync()
                    if outcome == "synced":
                        self.syncs += 1
                    else:
                        self.sync_skips[outcome] = self.sync_skips.get(outcome, 0) + 1
        finally:
            self.in_step = False
        self.steps += 1
        now = time.monotonic()
        if (self.steps >= self.last_report_step + self.every
                or now - self.last_report_wall >= self.report_seconds):
            self.report()
            self.last_report_step = self.steps
            self.last_report_wall = now

    def report(self, final: bool = False) -> None:
        if not self.enabled or self.steps == 0:
            return
        window = self.steps - self.last_report_step
        if window <= 0:
            return
        wall = self.sums.get("step_wall", 0.0) / window * 1e3
        accounted = 0.0
        parts = []
        names = [n for n in _REGIONS if n in self.sums]
        names += sorted(n for n in self.sums if n not in _REGIONS and n != "step_wall")
        for name in names:
            per_step = self.sums[name] / window * 1e3
            accounted += per_step
            parts.append(f"{name}={per_step:.2f}")
        parts.append(f"unaccounted={wall - accounted:.2f}")
        # The line must declare which quantity it measured. Every past A/B in this
        # directory quotes `wall=`, and the ones that were host-bound happened to be
        # right, so nothing in the log distinguished a real step cost from a cheap
        # submission.
        if self.sync:
            if self.syncs:
                mode = "synced"
            else:
                mode = "host-only(sync-requested-but-never-ran)"
        else:
            mode = "host-only"
        if self.sync_skips:
            mode += "(skips:" + ",".join(
                f"{k}={v}" for k, v in sorted(self.sync_skips.items())) + ")"
        logger.info(
            "gfx906 steptimer: steps=%d window=%d wall=%.2f ms/step mode=%s%s  %s",
            self.steps,
            window,
            wall,
            mode,
            " final=1" if final else "",
            " ".join(parts),
        )
        # The window restarts so a long run keeps reporting recent behaviour.
        self.sums.clear()
        self.calls.clear()
        self.syncs = 0
        self.sync_skips = {}


TIMER = _StepTimer()


def _flush_on_exit() -> None:
    """Never let the last window die with the process.

    The driver's summary is built from these lines, and a window that reports nothing
    is indistinguishable from an arm that measured nothing -- which is how a healthy
    126 ms/step baseline got recorded as None and re-run six times. `final=1` is the
    token the harness waits for.
    """
    try:
        if (TIMER.enabled and not TIMER.finalized
                and TIMER.steps > TIMER.last_report_step):
            TIMER.report(final=True)
            TIMER.finalized = True
    except Exception:  # a stopwatch never gets to break shutdown
        pass


atexit.register(_flush_on_exit)


def enabled() -> bool:
    return TIMER.enabled


def region(name: str):
    """Time a named region. No-op unless ``VLLM_GFX906_STEP_TIMER=1``."""
    return TIMER.region(name)


def step():
    """Bracket one engine step; drives the periodic report."""
    return TIMER.step()
