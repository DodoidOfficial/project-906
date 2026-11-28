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
        # nested: two regions open at once -> attributed would double count
        m.step_begin()
        with m.region("outer"):
            with m.region("inner"):
                pass
        m.step_end()
        assert m.stats()["counters"].get("nested") == 1, m.stats()["counters"]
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
