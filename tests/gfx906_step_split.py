#!/usr/bin/env python3
"""Gate the served step-split instrument: non-blocking, honest about nothing-measured, and
wired to the path that actually runs.

Three things this exists to keep true.

1. NON-BLOCKING. The vLLM collector this replaces resolves with
   `events.drafter_end.synchronize()`, which paces the loop it measures -- acceptable for a
   calibration burst, disqualifying for a served leg. Here a pending event must be *deferred*,
   never waited on, so the gate installs fake events whose `synchronize()` raises.

2. AN ABSENCE IS NOT A RESULT. `report()` must refuse with NOT MEASURED rather than print a
   median of nothing, and it must count samples it lost to ring wrap-around, because an
   instrument that silently drops samples and still prints a number is reporting its own
   throughput.

3. WIRED TO THE REAL PATH. The failure this project keeps repeating is building the right
   instrument and marking the wrong path -- `StepTimingCollector` has `forward_end` /
   `drafter_start` / `drafter_end` only inside `_dummy_run`, so it can never time a decode
   step, and I asserted otherwise last round. So this gate parses the runner and asserts each
   mark sits in `sample_tokens`, the served step, not in a dummy run.

CPU-only: no CUDA, no device, no vllm import. Runs in seconds beside a serving model.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MOD = REPO / "vllm" / "gfx906_step_split.py"
RUNNER = REPO / "vllm" / "v1" / "worker" / "gpu" / "model_runner.py"
SPECULATOR = REPO / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "target_dependent_ar" / "speculator.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def load():
    spec = importlib.util.spec_from_file_location("gfx906_step_split", MOD)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gfx906_step_split"] = m
    spec.loader.exec_module(m)
    return m


# One shared fake clock. The bug this replaced: the stream tick was class state while each
# fixture's events drew ticks from a fresh iterator, so a test that "left every event pending"
# silently inherited a stream clock already advanced by the previous test, and everything
# resolved. A fixture whose clock leaks between cases cannot fail, which makes it worse than no
# fixture.
CLOCK = {"now": 0}
PENDING = {"lag": 0}     # how far behind `record` the fake stream completes


class FakeEvent:
    """A CUDA-event stand-in: completes once the fake stream passes its record point."""

    created = 0

    def __init__(self) -> None:
        self.at: int | None = None
        FakeEvent.created += 1

    def record(self, *_a, **_k) -> None:
        self.at = CLOCK["now"]

    def query(self) -> bool:
        return self.at is not None and CLOCK["now"] >= self.at + PENDING["lag"]

    def elapsed_time(self, other: "FakeEvent") -> float:
        if self.at is None or other.at is None:
            raise RuntimeError("elapsed_time on an unrecorded event")
        if not (self.query() and other.query()):
            raise RuntimeError("elapsed_time on a pending event -- that is a blocking read")
        return float(other.at - self.at)

    def synchronize(self) -> None:
        raise AssertionError("the instrument blocked: synchronize() was called")


def make_state(m, ring: int = 8, lag: int = 2, pending: int = 0):
    CLOCK["now"] = 0
    PENDING["lag"] = pending
    FakeEvent.created = 0
    st = m._Split(event_factory=FakeEvent)
    st.ring = [None] * ring
    st.ring_size = ring
    st.lag = lag
    return st


def advance(steps: int = 50) -> None:
    CLOCK["now"] += steps


def gpu_smoke(m) -> None:
    """Optional (`--gpu`): the same claims against REAL CUDA events on one device.

    The fake proves the logic cannot call synchronize(). It cannot prove that real event `query()`
    behaves as assumed, that three events per step are affordable, or that `elapsed_time` on
    already-complete events gives a sane interval. Run this once before a leg, not in the sweep:
    it opens a device, and on this box a device is never idle for long.
    """
    import torch

    if not torch.cuda.is_available():
        check(False, "--gpu asked for but CUDA is not available")
        return
    os.environ["VLLM_GFX906_STEP_SPLIT"] = "1"
    m._enabled = None
    st = m._Split(event_factory=lambda: torch.cuda.Event(enable_timing=True))
    st.ring = [None] * 32
    st.lag = 4
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    for _ in range(400):            # warm the clocks: DVFS on this box is a ~1.8x cliff
        x @ x
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(120):
        st.mark("sample_start")
        for _ in range(2):
            x @ x
        st.mark("sample_done")
        for _ in range(6):
            x @ x
        st.mark("draft_start")
        for _ in range(2):
            x @ x
        st.mark("draft_prefill_end")
        for _ in range(2):
            x @ x
        st.mark("draft_end")
    wall = (time.perf_counter() - t0) * 1000.0 / 120.0
    # Harness-side drain, and the reason it is needed is worth keeping on the record: the first
    # version of this smoke put 50 matmuls of 2048**3 in each step, so the host enqueued faster
    # than the device could run, the queue grew without bound, and NOTHING resolved -- the
    # instrument printed NOT MEASURED with 156 deferrals and 128 drops, which was the correct
    # answer to that workload and looked exactly like a broken instrument. Two lessons: a stream
    # that is permanently behind makes every age-based scheme useless, and the honest refusal is
    # what you should see when it happens. In serving the queue is bounded at ~1-2 steps by the
    # host waiting on the device, so events 8 steps old are long complete. Draining here proves
    # the resolution path works on a real stream; the instrument itself never syncs.
    torch.cuda.synchronize()
    for _ in range(40):
        st.mark("sample_start"); st.mark("sample_done"); st.mark("draft_start"); st.mark("draft_prefill_end"); st.mark("draft_end")
    rep = "\n".join(st.report())
    check(wall > 0, f"the loop kept running with the instrument on: {wall:.2f} ms/step")
    check(len(st.resolved) > 0, f"real events resolve without blocking (n={len(st.resolved)})")
    check(all(r["sample_dev_ms"] >= 0 and r["draft_p0_dev_ms"] >= 0 and r["draft_p1_dev_ms"] >= 0 and r["drafter_dev_ms"] >= 0 and r["verify_turn_dev_ms"] >= 0 for r in st.resolved),
          "device intervals are non-negative and ordered")
    check(st.no_device == 0, f"no errors on the real device path (errors={st.no_device})")
    check("host/dev" in rep and "n=" in rep,
          "and the real-event report prints the ratio with a sample count")
    print("  " + "\n  ".join(st.report()))


def main() -> int:
    if not MOD.exists():
        print(f"FAIL no instrument at {MOD}")
        return 1
    m = load()

    # --- 1. default off: no events, no work, no report -------------------------------
    os.environ.pop("VLLM_GFX906_STEP_SPLIT", None)
    m._enabled = None
    before = FakeEvent.created
    for _ in range(200):
        m.mark("sample_start"), m.mark("sample_done"), m.mark("draft_start"), m.mark("draft_prefill_end"), m.mark("draft_end")
    check(FakeEvent.created == before, "with the flag unset, mark() creates no CUDA events")
    check(m.report_lines() == [], "with the flag unset, the instrument reports nothing at all")

    os.environ["VLLM_GFX906_STEP_SPLIT"] = "1"
    m._enabled = None
    check(m.enabled() is True, "VLLM_GFX906_STEP_SPLIT=1 enables it")

    # --- 2. nothing resolved must be a refusal, not a zero ---------------------------
    st = make_state(m)
    advance(5)
    check(any("NOT MEASURED" in l for l in st.report()),
          "an instrument that has resolved nothing says NOT MEASURED")
    check(not any("dev med" in l for l in st.report()),
          "and it does not print a median over an empty sample set")

    # --- 3. it runs, resolves, and never blocks --------------------------------------
    for step in range(12):
        advance(1)
        st.mark("sample_start")
        advance(1)
        st.mark("sample_done")
        advance(3)
        st.mark("draft_start")
        advance(1)
        st.mark("draft_prefill_end")
        advance(1)
        st.mark("draft_end")
        time.sleep(0)
    advance(100)
    for _ in range(3):
        st.mark("sample_start"); advance(1); st.mark("sample_done"); advance(3); st.mark("draft_start"); advance(1); st.mark("draft_prefill_end"); advance(1); st.mark("draft_end")
    rep = "\n".join(st.report())
    check("resolved=" in rep and "resolved=0," not in rep,
          f"steps resolve without any synchronize() being called: {[l for l in st.report() if 'step_split:' in l][:1]}")
    check("sample" in rep and "verify_turn" in rep and "draft_p0" in rep and "draft_p1" in rep and "drafter" in rep, "all windows are reported")
    check("host/dev" in rep, "the ratio between host time and stream time is printed")
    check("NOT pacing" in rep,
          "a host-dominated window is read as host-not-pacing, which is what this fixture is")
    # The report must NOT sell ratio~1 as a bubble. Both regimes produce it: an idle stream waiting
    # for the next launch, and a host blocked inside hipGraphLaunch with a full queue while the
    # device stayed busy. Asserting that the caveat is present is cheap; asserting a bubble from a
    # ratio is how the 4.4x retraction happened.
    check("AMBIGUOUS" in rep or "NOT pacing" in rep,
          "the reading is either explicitly host-not-pacing or explicitly ambiguous")
    check("enqueue a known" in rep and "narrow_nosplit" in rep,
          "and the tie-breaker is named (enqueue known device work) rather than guessed from timing")

    # --- 4. a pending sample is deferred, never waited for --------------------------
    # pending=10**9: the fake stream never catches up, so query() is False forever. If the
    # instrument ever wants a number badly enough to call synchronize(), FakeEvent raises and this
    # case dies loudly rather than quietly passing.
    st2 = make_state(m, ring=8, lag=2, pending=10 ** 9)
    for _ in range(6):
        advance(3)
        st2.mark("sample_start"); st2.mark("sample_done"); st2.mark("draft_start"); st2.mark("draft_prefill_end"); st2.mark("draft_end")
    txt = "\n".join(st2.report())
    check(st2.deferred > 0, f"pending samples are counted as deferred (n={st2.deferred})")
    check(st2.resolved == [], f"and are not resolved by force (n={len(st2.resolved)})")
    check("NOT MEASURED" in txt, "so the report still refuses instead of inventing a number")

    # --- 5. ring wrap loses samples, and says so -------------------------------------
    # Small ring, nothing completable, more steps than slots: slots get overwritten while their
    # events are still pending, and that loss must be a printed number, not a silent overwrite.
    st3 = make_state(m, ring=4, lag=2, pending=10 ** 9)
    for _ in range(40):
        advance(1)
        st3.mark("sample_start"); st3.mark("sample_done"); st3.mark("draft_start"); st3.mark("draft_prefill_end"); st3.mark("draft_end")
    rep3 = "\n".join(st3.report())
    check(st3.dropped > 0,
          f"wrap-around losses are counted, not silently overwritten (dropped={st3.dropped})")
    check("dropped=" in rep3, "the drop counter is printed in the report header")

    # --- 6b. drive the ratio into each branch with a fake host clock -----------------
    # The host stamps come from perf_counter inside mark(), so the only way to test the readings is
    # to supply the clock. time.perf_counter is patched on the shared module and restored in the
    # same breath; the gate process is single-threaded and does nothing else with the clock.
    real_pc = time.perf_counter
    try:
        for per_mark_ms, want, why in ((0.001, "NOT pacing", "host far ahead of the stream"),
                                       (3.0, "AMBIGUOUS", "host and stream co-moving"),
                                       (50.0, "check the marks", "host longer than the stream")):
            st4 = make_state(m, ring=8, lag=2)
            clock = {"t": 0.0}
            time.perf_counter = lambda: clock["t"]
            try:
                for _ in range(8):
                    st4.mark("sample_start")
                    clock["t"] += per_mark_ms / 1000.0
                    advance(2)
                    st4.mark("sample_done")
                    clock["t"] += per_mark_ms / 1000.0
                    advance(3)
                    st4.mark("draft_start")
                    clock["t"] += per_mark_ms / 1000.0
                    advance(1)
                    st4.mark("draft_prefill_end")
                    clock["t"] += per_mark_ms / 1000.0
                    advance(1)
                    st4.mark("draft_end")
                    clock["t"] += per_mark_ms / 1000.0
            finally:
                time.perf_counter = real_pc
            r4 = "\n".join(st4.report())
            check(want in r4, f"ratio reading for {why}: expected {want!r}")
        check("hipGraphLaunch" in r4 and "enqueue a known" in r4,
              "the ambiguity note names the busy-device regime that also gives ratio~1, and the "
              "experiment that tells the two apart")
    finally:
        time.perf_counter = real_pc

    # --- 7. the marks are on the SERVED path ----------------------------------------
    if RUNNER.exists():
        src = RUNNER.read_text()
        tree = ast.parse(src)
        spans = [(n.lineno, n.end_lineno, n.name)
                 for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        holders = {}
        for i, line in enumerate(src.split("\n"), 1):
            if "gfx906_step_split.mark(" in line:
                holders[i] = next((f for s, e, f in spans if s <= i <= e), "<module>")
        check(len(holders) == 4,
              f"the runner carries all four marks (found {len(holders)}: {sorted(holders)})")
        wrong = {i: f for i, f in holders.items() if f != "sample_tokens"}
        check(not wrong,
              f"every mark sits in sample_tokens, the served step -- not a dummy run ({wrong})")
        check("_dummy_run" not in set(holders.values()),
              "no mark is wired to _dummy_run, which is the trap the upstream collector fell into")
    else:
        check(False, f"runner missing at {RUNNER}")

    if SPECULATOR.exists():
        spec_src = SPECULATOR.read_text()
        check('gfx906_step_split.mark("draft_prefill_end")' in spec_src,
              "speculator.py carries draft_prefill_end mark")
    else:
        check(False, f"speculator missing at {SPECULATOR}")

    # --- 8. worker-side periodic & at-exit reporting --------------------------------
    st5 = make_state(m, ring=8, lag=2)
    st5.every = 5
    st5.report_secs = 0
    emitted: list[str] = []
    st5._emit_fn = emitted.append
    for _ in range(10):
        st5.mark("sample_start"); advance(2)
        st5.mark("sample_done"); advance(3)
        st5.mark("draft_start"); advance(1)
        st5.mark("draft_prefill_end"); advance(1)
        st5.mark("draft_end")
    rep5 = "\n".join(emitted)
    check("[step-split] report=every 5 steps" in rep5,
          "worker-side periodic report emits every N steps")
    check("pid=" in rep5, "worker-side report includes pid=")
    check("sample" in rep5 and "verify_turn" in rep5 and "draft_p0" in rep5 and "draft_p1" in rep5 and "drafter" in rep5,
          "worker-side report includes sample, verify_turn, draft_p0, draft_p1, and drafter")

    emitted_exit: list[str] = []
    st5._emit_fn = emitted_exit.append
    check(st5.maybe_report("at exit") is True, "maybe_report('at exit') emits when marks were seen")
    check("[step-split] report=at exit" in "\n".join(emitted_exit),
          "at-exit report includes report=at exit")

    st_empty = make_state(m)
    check(st_empty.maybe_report("at exit") is False,
          "process with 0 marks (e.g. EngineCore) does not emit an empty report")

    if "--gpu" in sys.argv:
        gpu_smoke(m)
    else:
        print("  note: real-CUDA smoke not run (pass --gpu; it opens one device, so only run that"
              " on a quiet box). The CPU checks above do not need a device and are what the sweep"
              " relies on.")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\nGATE: PASS - instrument is off by default, cannot block, refuses to guess, "
          "counts what it loses, and is marked on the step that actually runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
