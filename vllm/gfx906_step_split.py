# SPDX-License-Identifier: Apache-2.0
"""Non-blocking target-sample -> drafter split for a decode step.

Why this exists, and why it is not `vllm.v1.worker.gpu.async_utils.StepTimingCollector`

That collector already models exactly what we want (`forward_ms`, `drafter_ms`,
`full_cudagraph`), and I claimed last round that we only had to read it out. That was wrong in a
way this project has been bitten by repeatedly: **right instrument, path never exercised.** Its
`forward_start`/`record_batch` are marked in `execute_model`, but `forward_end`, `drafter_start`
and `drafter_end` are marked ONLY inside `_dummy_run`, and `collect()` is entered only inside
`capture_model`. So the samples it can produce are capture-time dummy steps -- which is precisely
who consumes them (`adaptive_verification.py` calibrates on `full_cudagraph` samples). A served
decode step can never appear in it.

What this module measures, and the question it answers

At C1 with MTP k=2 the step carries ~8 ms that is not device span, and at k=0 it carries ~0.3-0.7
ms (windows 20261128-1636 and -1834, two instruments agreeing). So the slack is created by
speculation. But "host time" is not yet a diagnosis: the same 8 ms is produced by a host turn with
the device IDLE (a bubble -- fixable by fusing the target/draft hand-off into one graph or by
deepening the queue) and by host work that OVERLAPS device work (pace-keeping -- the
`FINDINGS-host-time-is-graph-launch-blocking.md` regime, where removing host calls is worth
nothing, and where this project already retracted a 4.4x "host win").

So every window here is timed twice: by `time.perf_counter()` on the host, and by a CUDA event pair
on the main stream. Those two numbers answer the question:

    host_ms ~= dev_ms   -> the stream sat empty between the events. The device waited for the host.
                           That is a bubble, and it is worth fixing.
    host_ms >>  dev_ms  -> the host was slow but the device stayed busy. Pace-keeping. Leave it.
    host_ms <   dev_ms  -> impossible for the same window; if it shows up, the marks are wrong.

Non-blocking is a hard requirement, not a nicety

`StepTimingCollector` resolves by `events.drafter_end.synchronize()` on the way out of `collect()`
-- it paces the loop it is measuring, which is fine for a calibration burst and disqualifying for a
served leg. Here, entries are resolved LAG steps later and only when `event.query()` says the events
have completed, so `elapsed_time` is never called on a pending event and nothing ever blocks. If a
sample cannot be resolved before the ring wraps it is counted as `dropped` and reported, because an
instrument that silently loses samples and still prints a median is reporting its own throughput,
not the step's.

Default OFF. With the flag unset, `mark()` returns immediately and no CUDA event is created.
"""
from __future__ import annotations

import atexit
import os
import statistics
import sys
import time

_ENV = "VLLM_GFX906_STEP_SPLIT"
_LAG_ENV = "VLLM_GFX906_STEP_SPLIT_LAG"
_RING_ENV = "VLLM_GFX906_STEP_SPLIT_RING"
_EVERY_ENV = "VLLM_GFX906_STEP_SPLIT_EVERY"
_REPORT_SECS_ENV = "VLLM_GFX906_STEP_SPLIT_SECS"

#: marks, in order, per step. Four windows: target sampling (lm_head + logits all_gather +
#: sampler), what happens after the target's sample and before the drafter starts (bookkeeping +
#: hidden-state prep + the hand-off), drafter pass 0 (prefill), drafter pass 1 (decode), and total drafter.
MARKS = ("sample_start", "sample_done", "draft_start", "draft_prefill_end", "draft_end")
WINDOWS = (
    ("sample_start", "sample_done", "sample"),
    ("sample_done", "draft_start", "verify_turn"),
    ("draft_start", "draft_prefill_end", "draft_p0"),
    ("draft_prefill_end", "draft_end", "draft_p1"),
    ("draft_start", "draft_end", "drafter"),
)

_enabled: bool | None = None
_atexit_registered: bool = False


def enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = os.environ.get(_ENV, "0") == "1"
    return _enabled


class _Slot:
    """One step: three device events and the host stamps taken beside them."""

    __slots__ = ("ev", "host", "step")

    def __init__(self, factory, step: int) -> None:
        self.ev = {m: factory() for m in MARKS}
        self.host: dict[str, float] = {}
        self.step = step


class _Split:
    def __init__(self, event_factory=None) -> None:
        self._factory = event_factory
        self.ring_size = int(os.environ.get(_RING_ENV, "64"))
        self.lag = max(2, int(os.environ.get(_LAG_ENV, "8")))
        self.every = int(os.environ.get(_EVERY_ENV, "200"))
        self.report_secs = float(os.environ.get(_REPORT_SECS_ENV, "30"))
        self._last_report = time.perf_counter()
        self._emit_fn = None
        self.ring: list[_Slot | None] = [None] * max(4, self.ring_size)
        self.n = 0
        self.resolved: list[dict] = []
        self._resolved_steps: set[int] = set()
        self.deferred = 0
        self.dropped = 0
        self.marks_seen = 0
        self.no_device = 0

    # -- recording ---------------------------------------------------------
    def mark(self, name: str) -> None:
        """Record `name` for the current step. Never blocks, never raises."""
        if not enabled():
            return
        try:
            if self._factory is None:
                import torch
                if torch.cuda.is_current_stream_capturing():
                    return
                self._factory = lambda: torch.cuda.Event(enable_timing=True)
            idx = self.n % len(self.ring)
            slot = self.ring[idx]
            if slot is None or name == MARKS[0]:
                if (slot is not None and slot.ev and slot.step not in self._resolved_steps):
                    self.dropped += 1        # ring wrapped over an unresolved step
                    slot.ev = {}
                slot = _Slot(self._factory, self.n)
                self.ring[idx] = slot
            ev = slot.ev.get(name)
            if ev is None:
                self.marks_seen += 1
                return
            ev.record()
            slot.host[name] = time.perf_counter()
            self.marks_seen += 1
            if name == MARKS[-1]:
                self.n += 1
                self._resolve_ready()
                self.maybe_report()
        except Exception:
            # A timing instrument must never be the reason a step fails.
            self.no_device += 1

    # -- resolution, never blocking ---------------------------------------
    def _resolve_ready(self) -> None:
        """Resolve the oldest eligible step. Eligible == at least `lag` steps behind the head.

        Ageing is what makes this non-blocking: by then the stream has almost certainly run past
        the events, so query() returns True and elapsed_time() is legal. If it has not, we count
        one deferral and try again next step -- we never wait for it.
        """
        if self.n <= self.lag:
            return
        cutoff = self.n - self.lag
        order = sorted(
            (s for s in (self.ring[i] for i in range(len(self.ring)))
             if s is not None and s.ev and s.step < cutoff and s.step not in self._resolved_steps),
            key=lambda s: s.step)
        for cand in order:
            if self._resolve(cand):
                return
        if order:
            self.deferred += 1

    def _resolve(self, slot: _Slot) -> bool:
        evs = slot.ev
        try:
            if not all(evs[m].query() for m in MARKS):
                return False
            rec = {"step": slot.step}
            for a, b, label in WINDOWS:
                rec[f"{label}_dev_ms"] = evs[a].elapsed_time(evs[b])
                rec[f"{label}_host_ms"] = (slot.host[b] - slot.host[a]) * 1000.0
            self.resolved.append(rec)
            self._resolved_steps.add(slot.step)
            slot.ev = {}                     # release the events
            return True
        except Exception:
            self.no_device += 1
            return False

    # -- reporting ---------------------------------------------------------
    def report(self) -> list[str]:
        out = [f"step_split: enabled (ring={len(self.ring)}, lag={self.lag}, "
               f"marks={self.marks_seen}, resolved={len(self.resolved)}, "
               f"deferred={self.deferred}, dropped={self.dropped}, errors={self.no_device})"]
        if not self.resolved:
            out.append("  step_split windows: NOT MEASURED -- no sample resolved yet. A zero here "
                       "means the instrument has not seen a completed window, NOT that the step "
                       "has no bubble.")
            return out
        for _, _, label in WINDOWS:
            dev = [r[f"{label}_dev_ms"] for r in self.resolved]
            host = [r[f"{label}_host_ms"] for r in self.resolved]
            dm, hm = statistics.median(dev), statistics.median(host)
            ratio = (hm / dm) if dm > 0 else float("nan")
            if ratio < 0.5:
                read = ("host ran far ahead of the stream: the host is NOT pacing this window. "
                        "Do not spend it on host-side work.")
            elif ratio <= 1.6:
                read = ("host and stream advance together -- AMBIGUOUS, and deliberately reported "
                        "as such: it is equally consistent with the stream idling while the host "
                        "works (a bubble) and with the host blocking inside a launch because the "
                        "queue was full while the device stayed busy (pace-keeping). See the note "
                        "below; the two are told apart by injecting device work, not by this ratio.")
            else:
                read = ("host interval exceeds the stream interval by a wide margin: check the "
                        "marks. A window cannot take longer on the host than the stream spends "
                        "between the same two events unless something outside the window is being "
                        "counted.")
            out.append(f"  {label:11s} dev med {dm:7.2f} ms  host med {hm:7.2f} ms  "
                       f"host/dev {ratio:5.2f}  n={len(dev)}  -> {read}")
        out.append(
            "  why ratio~1 is NOT called a bubble: this project already measured the other regime "
            "that produces it (FINDINGS-host-time-is-graph-launch-blocking.md: 80.1% of traced host "
            "time sits inside hipGraphLaunch, p50 62 us but p90 123 ms, because a launch blocks when "
            "the queue is full). Host-blocked-on-a-full-queue and device-idle-waiting-for-a-launch "
            "give the same ratio, so this instrument locates the slack between the marks and stops "
            "there. Telling them apart needs an experiment that has not been run yet: enqueue a "
            "known quantity of device work inside the window and see whether the step costs that "
            "much (device was the limit) or nothing (there was slack). What is measured is the "
            "mirror image of it: at C1 k=2, 2.28 ms of offline-verified device saving (the "
            "narrow_nosplit arm, window 20261129-0515) moved the device span by 0.90 ms and served "
            "TPOT by ~0.16 ms, so some of the non-span time genuinely absorbs device work. Whether "
            "it is this window that absorbs it is what these two columns are for.")
        return out

    def maybe_report(self, reason: str | None = None) -> bool:
        """Emit periodic or at-exit report from the process that actually calls mark()."""
        if reason is None:
            by_steps = self.every > 0 and self.n > 0 and (self.n % self.every == 0)
            by_time = (
                self.report_secs > 0
                and self.n > 0
                and (time.perf_counter() - self._last_report >= self.report_secs)
            )
            if not (by_steps or by_time):
                return False
            reason = (
                f"every {self.every} steps"
                if by_steps
                else f"every {self.report_secs:.0f}s"
            )
        if self.marks_seen == 0:
            return False
        self._last_report = time.perf_counter()
        lines = [f"[step-split] report={reason} pid={os.getpid()} steps={self.n}"]
        lines.extend(f"[step-split]   {ln}" for ln in self.report())
        if self._emit_fn is not None:
            for line in lines:
                self._emit_fn(line)
        else:
            try:
                from vllm.logger import init_logger
                log = init_logger("vllm.gfx906_step_split")
                for line in lines:
                    log.info(line)
            except Exception:
                for line in lines:
                    print(line, file=sys.stderr)
        return True


_STATE = _Split()


def mark(name: str) -> None:
    """Called from the model runner. No-op unless VLLM_GFX906_STEP_SPLIT=1."""
    global _atexit_registered
    if enabled():
        if not _atexit_registered:
            _atexit_registered = True
            atexit.register(lambda: _STATE.maybe_report("at exit"))
        _STATE.mark(name)


def report_lines() -> list[str]:
    if not enabled():
        return []
    return _STATE.report()
