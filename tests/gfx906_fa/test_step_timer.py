# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Behaviour of the per-region step timer (LAB-6 / #50).

The timer's contract is narrow but load-bearing for the fork's measurement
discipline, so each property that an A/B depends on is asserted here: it is inert
when disabled, it attributes time to the right region when enabled, it survives an
exception inside a region, and it reports the unattributed remainder rather than
presenting a partial budget as complete.
"""

import time

import pytest

from vllm import gfx906_step_timer as st


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("VLLM_GFX906_STEP_TIMER", raising=False)
    monkeypatch.delenv("VLLM_GFX906_STEP_TIMER_EVERY", raising=False)
    monkeypatch.delenv("VLLM_GFX906_STEP_TIMER_SYNC", raising=False)
    st.TIMER.reset()
    yield
    monkeypatch.undo()
    st.TIMER.reset()


def test_disabled_is_inert():
    assert not st.enabled()
    with st.region("prep_inputs"):
        pass
    with st.step():
        pass
    assert st.TIMER.sums == {}
    assert st.TIMER.steps == 0


def test_enabled_attributes_time(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    st.TIMER.reset()
    assert st.enabled()

    with st.region("prep_inputs"):
        time.sleep(0.01)
    with st.region("gen_draft"):
        pass

    assert st.TIMER.calls["prep_inputs"] == 1
    assert st.TIMER.sums["prep_inputs"] >= 0.01
    assert st.TIMER.calls["gen_draft"] == 1


def test_region_records_on_exception(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    st.TIMER.reset()

    with pytest.raises(RuntimeError):
        with st.region("attn_metadata"):
            raise RuntimeError("boom")

    assert st.TIMER.calls["attn_metadata"] == 1


def test_step_counts_and_reports_unaccounted(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_EVERY", "2")
    st.TIMER.reset()

    with caplog.at_level("INFO"):
        for _ in range(2):
            with st.step():
                with st.region("prep_inputs"):
                    time.sleep(0.002)

    assert st.TIMER.steps == 2
    reports = [r for r in caplog.records if "gfx906 steptimer" in r.getMessage()]
    assert reports, "expected a steptimer report line"
    message = reports[-1].getMessage()
    assert "prep_inputs=" in message
    # The remainder must be reported, not silently dropped: a budget that does
    # not add up has to say so, otherwise a missing hook looks like idle time.
    assert "unaccounted=" in message


def test_report_restarts_the_window(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    st.TIMER.reset()
    with st.step():
        with st.region("prep_inputs"):
            pass
    st.TIMER.report()
    assert st.TIMER.sums == {}
    assert st.TIMER.calls == {}
    assert st.TIMER.steps == 1


def test_wall_is_host_only_unless_told_otherwise(monkeypatch, caplog):
    """The default must be named in the log line, because every historical A/B quotes
    `wall=` and a cheap submission is indistinguishable from a cheap step otherwise."""
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_EVERY", "1")
    st.TIMER.reset()
    assert st.TIMER.sync is False

    with caplog.at_level("INFO"):
        with st.step():
            pass

    message = [r for r in caplog.records
               if "gfx906 steptimer" in r.getMessage()][-1].getMessage()
    assert "mode=host-only" in message
    assert "mode=synced" not in message


def test_sync_mode_blocks_inside_the_timed_region(monkeypatch):
    """A sync placed after the clock stops would measure the thing it exists to fix."""
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_SYNC", "1")
    st.TIMER.reset()
    assert st.TIMER.sync is True

    seen = {}

    def fake_sync():
        # in_step is only True while step_wall is still open.
        seen["inside"] = st.TIMER.in_step
        seen["sums_open"] = "step_wall" not in st.TIMER.sums
        return "synced"

    monkeypatch.setattr(st, "_device_sync", fake_sync)

    with st.step():
        time.sleep(0.005)

    assert seen["inside"] is True, "device sync ran outside the step region"
    assert seen["sums_open"] is True, "step_wall was already closed when syncing"
    assert st.TIMER.syncs == 1
    assert st.TIMER.sync_skips == {}


def test_synced_mode_is_declared_in_the_report(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_EVERY", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_SYNC", "1")
    st.TIMER.reset()
    monkeypatch.setattr(st, "_device_sync", lambda: "synced")

    with caplog.at_level("INFO"):
        with st.step():
            pass

    message = [r for r in caplog.records
               if "gfx906 steptimer" in r.getMessage()][-1].getMessage()
    assert "mode=synced" in message


def test_a_requested_sync_that_never_ran_is_not_reported_as_synced(monkeypatch, caplog):
    """Warmup steps capture graphs and CPU-only steps have no device. If every sync in
    a window was skipped, the line must not claim to have measured GPU completion."""
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_EVERY", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_SYNC", "1")
    st.TIMER.reset()
    monkeypatch.setattr(st, "_device_sync", lambda: "capturing")

    with caplog.at_level("INFO"):
        with st.step():
            pass

    message = [r for r in caplog.records
               if "gfx906 steptimer" in r.getMessage()][-1].getMessage()
    assert "mode=synced" not in message
    assert "sync-requested-but-never-ran" in message
    assert "capturing=1" in message


def test_sync_state_is_reset_with_the_window(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_SYNC", "1")
    st.TIMER.reset()
    monkeypatch.setattr(st, "_device_sync", lambda: "synced")
    with st.step():
        pass
    assert st.TIMER.syncs == 1
    st.TIMER.report()
    assert st.TIMER.syncs == 0 and st.TIMER.sync_skips == {}


def test_exception_inside_a_step_clears_in_step_and_skips_the_sync(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER", "1")
    monkeypatch.setenv("VLLM_GFX906_STEP_TIMER_SYNC", "1")
    st.TIMER.reset()
    calls = []
    monkeypatch.setattr(st, "_device_sync", lambda: calls.append(1) or "synced")

    with pytest.raises(RuntimeError):
        with st.step():
            raise RuntimeError("boom")

    assert st.TIMER.in_step is False
    assert calls == [], "must not sync on the exception path"


def test_device_sync_never_raises_without_a_device():
    """Unit tests and CPU-only imports go through this path. It must return a tag,
    not throw, and must not be reported as a successful sync."""
    outcome = st._device_sync()
    assert isinstance(outcome, str)
    assert outcome in ("synced", "no-device", "no-torch", "capturing", "error")


def test_disabled_overhead_is_a_branch():
    """Ten thousand disabled regions must cost microseconds, not milliseconds."""
    start = time.perf_counter()
    for _ in range(10_000):
        with st.region("prep_inputs"):
            pass
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"disabled region cost {elapsed / 10_000 * 1e6:.2f} us each"
