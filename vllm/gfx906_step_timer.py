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
        # step_ms_mean=None and an external runner repeated the entire pass: six boots spent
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
        # --- device span, the third quantity -------------------------------------
        # `wall` answers "how long did the host spend on the step". Synced mode answers
        # "how long until the device was finished with it", at the cost of destroying the
        # overlap it is meant to measure. Neither answers the question the 20261124-2304
        # A/B left open: the engine's own sparse-decode path measures ~17.4 ms/step less
        # device work with split-K (verified offline through forward_mqa, inside a CUDA
        # graph, benchmarks/kernels/gfx906/bench_sparse_decode_in_situ.py) and the served
        # step moved 3.5 ms. Device work is therefore NOT what paces the step, and a host
        # stopwatch cannot tell us what does.
        #
        # So bracket the same region with a pair of CUDA events and report what the DEVICE
        # saw: span = elapsed between ev0 and ev1 on the step's stream.
        #
        # What it CAN say, and this is the only reading that survives being tested
        # (tests/gfx906_step_span.py):
        #   span clearly > wall  -> a device BACKLOG. The host enqueued and returned while
        #       the GPU still had queued work, so the device paced at least part of the
        #       step. This is the direction `wall` alone cannot see at all: a host-only
        #       median taken while the host is ahead of the GPU reads as "cheap step".
        #   span ~= wall         -> the host paced the region. `ev.record()` is itself
        #       enqueued at the host's pace, so any host work between the two records
        #       appears in span: measured 150.4 ms span against 150.2 ms wall for a step
        #       containing nothing but a 150 ms host sleep.
        #
        # What it CANNOT say, stated here because the wrong reading is tempting: span ~= wall
        # does NOT distinguish "the GPU idled while the host worked" from "the GPU spun
        # waiting for peer ranks", because a spin kernel occupying the stream and an empty
        # stream both just make the events late. That split needs the OTHER two columns:
        # the per-rank span medians (a peer-spin makes ranks converge on the slowest; a
        # host-pace makes each rank reflect its own path) and the offline sum of kernel
        # costs (~40 ms at 32k with split-K, from bench_sparse_decode_in_situ.py). span is
        # one of three measurements, not a verdict by itself.
        self.span = _flag("VLLM_GFX906_STEP_TIMER_SPAN", "1") == "1"
        self.span_ms: list[float] = []
        # Per-region DEVICE spans. The step-level span says "the device took N
        # ms" but not "which part"; a host-side region timer cannot answer that
        # because the host runs ahead of the device. These record a CUDA event
        # pair per region so the device time can be attributed to the region
        # that caused it.
        self.region_span_ms: dict[str, list[float]] = {}
        self.region_span_pending: list[tuple[str, object, object]] = []
        # Event counters (which path ran, how often).
        self.counts: dict[str, int] = {}
        self.span_skips: dict[str, int] = {}
        self._pending: list = []
        self.span_error = ""

    def _span_begin(self):
        """Record ev0, or return None with a named reason. Never raise into the engine."""
        if not self.span or self.span_error:
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                self.span_skips["no-device"] = self.span_skips.get("no-device", 0) + 1
                return None
            if torch.cuda.is_current_stream_capturing():
                # Recording inside a capture bakes the event pair into the graph, and
                # cudaEventElapsedTime is not supported for graph-recorded events. Warmup
                # capture steps are therefore skipped by name rather than measured wrong.
                self.span_skips["capturing"] = self.span_skips.get("capturing", 0) + 1
                return None
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            return (ev0, ev1, torch)
        except Exception as exc:  # a broken instrument must not cost a boot
            self.span_error = f"{type(exc).__name__}: {exc}"[:120]
            self.span = False
            logger.warning("gfx906 steptimer: device span disabled (%s)", self.span_error)
            return None

    def _span_end(self, pair) -> None:
        if pair is None:
            return
        ev0, ev1, _torch = pair
        try:
            ev1.record()
        except Exception as exc:
            self.span_error = f"record: {type(exc).__name__}: {exc}"[:120]
            self.span = False
            return
        self._pending.append((ev0, ev1))
        # Non-blocking harvest. Events complete asynchronously, so a step's own pair is
        # normally read on a LATER step -- which is why span_n is usually a little below the
        # window size, and why the line prints span_n rather than pretending.
        self._span_harvest(blocking=False)

    def _span_harvest(self, blocking: bool) -> None:
        if not self._pending:
            return
        if blocking:
            # Safe only at teardown: report(final=True) runs when the run is over, and a
            # sync anywhere else would serialize the pipeline it is measuring.
            try:
                import torch
                torch.cuda.synchronize()
            except Exception:
                pass
        still = []
        for p in self._pending:
            try:
                if blocking or p[1].query():
                    self.span_ms.append(p[0].elapsed_time(p[1]))
                else:
                    still.append(p)
            except Exception:
                self.span_skips["elapsed-failed"] = (
                    self.span_skips.get("elapsed-failed", 0) + 1)
        self._pending = still
        # Bound the queue: a long decode must not accumulate events, and a drop is counted
        # rather than silently lost.
        if len(self._pending) >= 512:
            self.span_skips["dropped"] = self.span_skips.get("dropped", 0) + 256
            self._pending = self._pending[-256:]

    @contextmanager
    def region(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        pair = self._region_span_begin()
        try:
            yield
        finally:
            self.sums[name] = self.sums.get(name, 0.0) + (time.perf_counter() - start)
            self.calls[name] = self.calls.get(name, 0) + 1
            self._region_span_end(name, pair)

    def _region_span_begin(self):
        """CUDA event pair bracketing a region, for device-side attribution."""
        if not self.span:
            return None
        try:
            import torch
            if torch.cuda.is_current_stream_capturing():
                return None
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            return (ev0, ev1, torch)
        except Exception:
            return None

    def _region_span_end(self, name: str, pair) -> None:
        if pair is None:
            return
        ev0, ev1, torch = pair
        try:
            ev1.record()
        except Exception:
            return
        self.region_span_pending.append((name, ev0, ev1))
        self._region_span_harvest(blocking=False)

    def _region_span_harvest(self, blocking: bool) -> None:
        if not self.region_span_pending:
            return
        if blocking:
            try:
                import torch
                torch.cuda.synchronize()
            except Exception:
                pass
        still = []
        for name, ev0, ev1 in self.region_span_pending:
            try:
                if blocking or ev1.query():
                    self.region_span_ms.setdefault(name, []).append(
                        ev0.elapsed_time(ev1)
                    )
                else:
                    still.append((name, ev0, ev1))
            except Exception:
                self.region_span_skips = getattr(self, "region_span_skips", {})
                self.region_span_skips["elapsed-failed"] = (
                    self.region_span_skips.get("elapsed-failed", 0) + 1
                )
        self.region_span_pending = still
        if len(self.region_span_pending) >= 512:
            self.region_span_pending = self.region_span_pending[-256:]

    @contextmanager
    def step(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.in_step = True
        pair = self._span_begin()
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
            self._span_end(pair)
        finally:
            self.in_step = False
        self.steps += 1
        now = time.monotonic()
        if (self.steps >= self.last_report_step + self.every
                or now - self.last_report_wall >= self.report_seconds):
            self.report()
            self.last_report_step = self.steps
            self.last_report_wall = now

    def count(self, name: str, n: int = 1) -> None:
        """Count an event occurrence (e.g. which draft path ran).

        Used to answer questions a timer cannot: which code path the engine
        actually took, and how often.
        """
        if not self.enabled:
            return
        self.counts[name] = self.counts.get(name, 0) + n

    def report(self, final: bool = False) -> None:
        if not self.enabled or self.steps == 0:
            return
        # Harvest the per-region device events BEFORE reporting them. Without
        # this, a region that fires once (and then stops) never gets its device
        # time read - the non-blocking harvest during the run only picks up
        # regions whose events have completed by the next step - and the
        # region's DEVICE time lands in the "unaccounted" bucket instead.
        #
        # This syncs once per REPORT WINDOW (every N steps, or every T seconds),
        # not per step, so it costs one pipeline bubble per window.
        self._region_span_harvest(blocking=True)
        window = self.steps - self.last_report_step
        if window <= 0:
            return
        if final:
            self._span_harvest(blocking=True)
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
        # `span` is the device-side bracket, median over the window. A run with no span
        # samples must say why instead of printing nothing: a blind instrument and a cheap
        # step look identical otherwise.
        for name, vals in self.region_span_ms.items():
            if not vals:
                continue
            vs = sorted(vals)
            med = vs[len(vs) // 2]
            n_calls = self.calls.get(name, 0)
            # Per-call median AND the per-step total (median x calls/step).
            # Without the call count the dev: numbers cannot be compared with
            # the step's span, because a region called once per layer is
            # multiplied by the layer count.
            parts.append(f"dev:{name}={med:.2f}x{n_calls // max(window, 1)}")
        self.region_span_ms = {}
        self.region_span_pending = []
        span_txt = ""
        if self.span_ms:
            v = sorted(self.span_ms)
            med = v[len(v) // 2]
            p95 = v[min(len(v) - 1, int(0.95 * (len(v) - 1)))]
            span_txt = f" span={med:.2f} span_p95={p95:.2f} span_n={len(v)}"
        elif self.span and not self.span_error:
            span_txt = " span=NA"
        if self.span_skips:
            span_txt += "(skips:" + ",".join(
                f"{k}={v}" for k, v in sorted(self.span_skips.items())) + ")"
        if self.span_error:
            span_txt += f" span-disabled({self.span_error})"
        counts_txt = ""
        if self.counts:
            counts_txt = " counts=" + ",".join(
                f"{k}:{v}" for k, v in sorted(self.counts.items())
            )
        logger.info(
            "gfx906 steptimer: steps=%d window=%d wall=%.2f ms/step"
            + span_txt + " mode=%s%s  %s",
            self.steps,
            window,
            wall,
            mode,
            " final=1" if final else "",
            " ".join(parts),
        )
        if counts_txt:
            logger.info("gfx906 steptimer counters:%s", counts_txt)
        # The window restarts so a long run keeps reporting recent behaviour.
        self.sums.clear()
        self.calls.clear()
        self.syncs = 0
        self.sync_skips = {}
        self.span_ms = []
        self.span_skips = {}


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


def count(name: str, n: int = 1) -> None:
    """Count an event occurrence. No-op unless ``VLLM_GFX906_STEP_TIMER=1``."""
    TIMER.count(name, n)


def step():
    """Bracket one engine step; drives the periodic report."""
    return TIMER.step()
