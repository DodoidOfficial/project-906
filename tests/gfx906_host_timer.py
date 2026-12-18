#!/usr/bin/env python3
"""Gate the host-side engine-loop timer.

The instrument exists because window `20261128-1636` found ~7 ms/step of host work that no
device instrument could see (wall 47.97 vs span 40.99 at k=2; 33.95 vs 33.66 at k=0). Its
whole claim to be believed is that it **cannot report more time than passed**, which is
exactly the property the retired device-stamp gap instrument lacked (its gaps summed to
0.075 s inside 0.058 s of wall and it stayed believed for a window).

So the gates are mostly about lies it could tell:
  * over-reporting (nesting, double-opened steps, regions outside a step),
  * reporting a confident aggregate on four samples,
  * recording timings captured inside a CUDA graph,
  * and costing enough to change what it measures without saying so.

Plus one content gate on the wiring, because a timer nothing calls measures nothing.
"""

from __future__ import annotations

import importlib.util
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MOD = REPO / "vllm" / "gfx906_host_timer.py"
CORE = REPO / "vllm" / "v1" / "engine" / "core.py"
assert MOD.exists() and CORE.exists()


def load():
    spec = importlib.util.spec_from_file_location("gfx906_host_timer_test", MOD)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gfx906_host_timer_test"] = m
    spec.loader.exec_module(m)
    return m


m = load()


class FakeLog:
    def __init__(self):
        self.lines = []

    def info(self, s, *a):
        self.lines.append(str(s))

    def warning(self, s, *a):
        self.lines.append("WARN " + str(s))

    def text(self):
        return "\n".join(self.lines)


def on():
    m._ENABLED = True
    m.reset()


def off():
    m._ENABLED = False
    m.reset()


def _spin(ms: float) -> None:
    """Busy-wait N milliseconds. time.sleep() is too coarse to separate a 0.2 ms region
    from a 0.6 ms one on this box, and a test that cannot tell those apart cannot tell a
    real 7 ms host cost from a 2 ms one either."""
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        pass


# ------------------------------------------------------------------- disabled path
def test_disabled_returns_a_shared_noop_and_never_reads_the_clock():
    off()
    calls = {"n": 0}

    def spy():
        calls["n"] += 1
        return 0.0

    orig = m._pc
    m._pc = spy
    try:
        m.step_begin()
        for _ in range(50):
            with m.region("anything"):
                pass
            assert m.region("x") is m._NULL, "disabled region must allocate nothing"
        m.step_end()
        m.report(logger=FakeLog())
    finally:
        m._pc = orig
    assert calls["n"] == 0, f"disabled path read the clock {calls['n']} times"
    st = m.stats()
    assert st["enabled"] is False and st["steps"] == 0, st


# ------------------------------------------------------------------- the core bound
def test_attributed_never_exceeds_the_step_total():
    """The property the retired instrument failed. Random region patterns, always <= 1."""
    on()
    try:
        rnd = random.Random(7)
        for _ in range(120):
            m.step_begin()
            for name in rnd.sample(["schedule", "exec_submit", "wait_model",
                                    "update_from_output", "draft_take_rpc"], k=4):
                with m.region(name):
                    time.sleep(rnd.random() * 0.0004)
            m.step_end()
        st = m.stats()
        assert st["steps"] == 120, st["steps"]
        assert st["coverage"] is not None and st["coverage"] <= 1.0, st["coverage"]
        assert st["counters"].get("over_attribution", 0) == 0, st["counters"]
    finally:
        off()


def test_injected_over_attribution_is_counted_and_clipped_not_absorbed():
    """If attributed > wall (a wiring bug), it must be named AND kept out of the numbers."""
    on()
    try:
        m.step_begin()
        m._step["attrib"] = 1e6            # simulate a nested/overlapping region
        m.step_end()
        st = m.stats()
        assert st["counters"].get("over_attribution") == 1, st["counters"]
        assert st["attrib_med_ms"] <= st["total_med_ms"], st
    finally:
        off()


def test_nesting_stray_and_unclosed_are_counted_separately():
    on()
    try:
        # stray: region with no step open
        with m.region("stray"):
            pass
        assert m.stats()["counters"].get("outside_step") == 1, m.stats()["counters"]
        m.reset()
        # deep nesting: step_fn(0) -> wait_model(1) is the intended shape, so only runaway
        # recursion is an anomaly. Counting ordinary children as anomalies made the first
        # version of this instrument describe its own useful case as a bug.
        m.step_begin()
        with m.region("l0"):
            with m.region("l1"):
                with m.region("l2"):
                    pass
        m.step_end()
        assert not m.stats()["counters"].get("deep_nesting"), m.stats()["counters"]
        m.reset()
        m.step_begin()
        nest = m.region("l0")
        nest.__enter__()
        deep = [m.region(f"l{i}") for i in range(1, m._NEST_MAX + 1)]
        for r in deep:
            r.__enter__()
        for r in reversed(deep):
            r.__exit__()
        nest.__exit__()
        m.step_end()
        assert m.stats()["counters"].get("deep_nesting", 0) >= 1, m.stats()["counters"]
        m.reset()
        # unclosed: a step opened twice
        m.step_begin()
        m.step_begin()
        m.step_end()
        assert m.stats()["counters"].get("unclosed_step") == 1, m.stats()["counters"]
        m.reset()
        # open at close: region still open when the step closes
        m.step_begin()
        r = m.region("hangs")
        r.__enter__()
        m.step_end()
        assert m.stats()["counters"].get("open_at_close") == 1, m.stats()["counters"]
        m.reset()
        # close with no open step
        m.step_end()
        assert m.stats()["counters"].get("close_without_open") == 1, m.stats()["counters"]
    finally:
        off()


def test_capture_pass_records_nothing():
    """A timing taken inside a graph capture would be baked into the graph forever."""
    on()
    orig = m.capturing
    m.capturing = lambda: True
    try:
        for _ in range(5):
            m.step_begin()
            with m.region("schedule"):
                pass
            m.step_end()
        st = m.stats()
        assert st["steps"] == 0, st
        assert st["counters"].get("capture_skips") == 5, st["counters"]
    finally:
        m.capturing = orig
        off()


def test_children_are_measured_but_never_summed_with_their_parent():
    """The bound that killed the retired gap estimator, enforced structurally.

    `step_fn` is an envelope: `wait_model` and `schedule` are inside it and their
    milliseconds are the same milliseconds. Summing parent and children is how an
    instrument reports more work than the wall contained, so `attributed` takes depth-0
    regions only and children are reported separately as `nested (child) ms`.
    """
    on()
    try:
        for _ in range(3):
            m.step_begin()
            with m.region("step_fn"):
                with m.region("wait_model"):
                    _spin(0.6)
                with m.region("schedule"):
                    _spin(0.2)
            m.step_end()
        st = m.stats()
        parent = st["regions"]["step_fn"]["med_ms"]
        kids = st["regions"]["wait_model"]["med_ms"] + st["regions"]["schedule"]["med_ms"]
        assert kids > 0.3, f"children were not recorded: {st['regions']}"
        assert kids > parent * 0.5, "children should be most of an envelope that only waits"
        # attributed = parent (+ any sibling), never parent + children.
        assert st["attrib_med_ms"] <= parent * 1.35, (
            f"attributed {st['attrib_med_ms']:.3f} exceeded the envelope {parent:.3f}: "
            "children are being summed with their parent")
        assert st["children_med_ms"] >= kids * 0.5, st["children_med_ms"]
        assert not st["counters"].get("over_attribution"), st["counters"]
        assert st["region_depths"]["step_fn"] == 0
        assert st["region_depths"]["wait_model"] == 1, st["region_depths"]
    finally:
        off()


def test_self_cost_is_measured_not_claimed():
    """The first window printed 'instrument cost: med nan us (n=0)': the probe existed and
    nothing called it, so the report stated an overhead it had never observed."""
    on()
    orig_every = m._EVERY
    m._EVERY = 5
    try:
        assert len(m._costs) == 0
        for _ in range(6):
            m.step_begin()
            with m.region("step_fn"):
                pass
            m.step_end()
        assert len(m._costs) >= 1, "the self-cost probe never ran"
        assert m.stats()["self_cost_med_us"] > 0, m.stats()
    finally:
        m._EVERY = orig_every
        off()


def test_wall_clock_cadence_reports_even_when_the_step_cadence_does_not():
    """The k=0 leg of 20261128-1834 lost its at-exit report entirely (the engine died
    without atexit). A wall-clock cadence caps how stale the last surviving block can be."""
    on()
    orig_every, orig_secs = m._EVERY, m._REPORT_SECS
    m._EVERY, m._REPORT_SECS = 10 ** 9, 0.0
    try:
        for _ in range(3):
            m.step_begin()
            with m.region("step_fn"):
                pass
            m.step_end()
        assert m._reported >= 3, f"wall-clock cadence never fired: {m._reported}"
    finally:
        m._EVERY, m._REPORT_SECS = orig_every, orig_secs
        off()


def test_report_marks_children_so_two_columns_cannot_be_added():
    orig_min = m._MIN
    on()
    try:
        for _ in range(3):
            m.step_begin()
            with m.region("step_fn"):
                with m.region("wait_model"):
                    pass
            m.step_end()
        m._MIN = 1                       # three samples, so the report will print at all
        log = FakeLog()
        m.report("test", logger=log)
        txt = log.text()
        assert "child region wait_model" in txt, txt
        assert "      region step_fn" in txt, txt
        assert "nested (child) ms" in txt, txt
        assert "already inside the top-level regions" in txt, txt
    finally:
        # Restore the sample floor. Leaving _MIN=1 behind made the NEXT test in the file --
        # the one that asserts the instrument REFUSES to print an aggregate on four samples
        # -- satisfy its own precondition and fail its assertion. A test that mutates module
        # config without restoring it does not just test itself: it rewrites the world for
        # everybody downstream, and the failure lands on an innocent neighbour.
        m._MIN = orig_min
        off()


# ------------------------------------------------------------------------ reporting
def test_refuses_an_aggregate_on_four_samples():
    on()
    try:
        for _ in range(4):
            m.step_begin()
            with m.region("schedule"):
                time.sleep(0.0002)
            m.step_end()
        log = FakeLog()
        m.report("test", logger=log)
        t = log.text()
        assert "INSUFFICIENT SAMPLES" in t, t
        assert "region " not in t, t          # no per-region medians off four samples
        assert "attributed med" not in t, t
    finally:
        off()


def test_full_report_carries_coverage_selfcost_counters_and_the_nonwait_derived():
    on()
    try:
        for _ in range(m._MIN + 4):
            m.step_begin()
            with m.region("wait_model"):
                time.sleep(0.0002)
            with m.region("update_from_output"):
                time.sleep(0.0001)
            with m.self_cost_probe():
                pass
            m.step_end()
        m.note("spec", True)
        m.note("spec_k", 2)
        log = FakeLog()
        st = m.report("test", logger=log)
        t = log.text()
        assert "steps=" in t and "pid=" in t, t
        assert "spec_k=2" in t, t                     # provenance in the header
        assert "region update_from_output" in t, t
        assert "attributed med" in t and "%" in t, t   # coverage, always
        assert "EXCLUDING wait_model" in t, t          # the figure to compare to the gap
        assert "instrument cost" in t, t               # prices itself
        assert "counters:" in t, t
        assert "clean" in t, t                         # good news printed too
        assert st["coverage"] <= 1.0, st["coverage"]
        assert 0.0 < st["regions"]["wait_model"]["med_ms"], st["regions"]["wait_model"]
    finally:
        off()


def test_reset_clears_counters_labels_and_samples():
    on()
    try:
        m.step_begin()
        with m.region("stray"):
            pass
        m.note("spec", True)
        m.step_end()
        m.reset()
        st = m.stats()
        assert st["steps"] == 0 and not st["regions"] and not st["counters"], st
        assert not st["labels"], st
    finally:
        off()


# --------------------------------------------------------------------------- wiring
def test_the_batch_queue_path_is_instrumented_because_that_is_the_path_that_runs():
    """Window 20261128-1834 reported `step_fn=step_with_batch_queue async_sched=True`:
    async scheduling is ON by default here, so the regions I first wrote inside `step()`
    never executed and the report said 99.9% step_fn with no children. The instrument's
    coverage line caught it; this gate stops it silently coming back."""
    src = CORE.read_text()
    body = src.split("def step_with_batch_queue", 1)
    assert len(body) == 2, "step_with_batch_queue not found in the engine core"
    seg = body[1].split("def _process_aborts_queue", 1)[0]
    for name in ("schedule", "exec_submit", "sample_submit", "wait_model",
                 "aborts", "update_from_output", "attach_details"):
        assert f'gfx906_host_timer.region("{name}")' in seg, (
            f"batch-queue step path is missing region {name!r}")
    # wait_model must be the envelope around the blocking wait, or the EXCLUDING figure
    # subtracts something that is not the wait.
    blk = seg.split('region("wait_model")', 1)[1][:400]
    assert "future.result()" in blk, blk


def test_engine_loop_actually_calls_the_timer():
    """A timer nothing calls measures nothing. Asserted on code, not on prose."""
    src = CORE.read_text()
    assert "from vllm import gfx906_host_timer" in src
    for needle in ('region("schedule")', 'region("exec_submit")',
                   'region("wait_model")', 'region("update_from_output")',
                   'region("draft_take_rpc")', 'region("draft_update")',
                   'region("step_fn")', 'region("post_step")'):
        assert needle in src, f"engine loop no longer brackets {needle}"
    # The step boundary must survive an exception, or a single failed step leaves the
    # timer believing a step is open forever and every later region is misattributed.
    i = src.index("def _process_engine_step")
    body = src[i:i + 1400]
    assert "gfx906_host_timer.step_begin()" in body, body[:400]
    assert "try:" in body and "finally:" in body, "step_end must be in a finally"
    assert body.index("try:") < body.index("finally:")
    assert "gfx906_host_timer.step_end()" in body[body.index("finally:"):]


def test_install_is_wired_so_the_final_report_happens():
    src = CORE.read_text()
    assert "gfx906_host_timer.install()" in src
    assert 'gfx906_host_timer.note(\n            "step_fn"' in src or \
        'note("step_fn"' in src.replace("\n", " ").replace("  ", " "), src[:200]


if __name__ == "__main__":
    fails = ran = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            ran += 1
            try:
                fn()
                print(f"  PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    m._ENABLED = False
    print(f"{ran} host-timer checks: {fails} fail "
          f"{'-> ALL PASS' if not fails else '-> see above'}")
    raise SystemExit(1 if fails else 0)
