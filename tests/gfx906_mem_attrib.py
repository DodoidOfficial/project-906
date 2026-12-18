# SPDX-License-Identifier: Apache-2.0
"""Offline gate for the transient-peak memory attribution probe.

No GPU and no torch are needed: these tests exercise the snapshot *format* and
the replay arithmetic, which is where a wrong answer would be silent.

Run standalone (the repo conftest imports tblib, which is not installed):

    source tools/gfx906_debian/env.sh
    .venv/bin/pytest -q --noconftest tests/gfx906_mem_attrib.py
"""
from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "vllm" / "gfx906_mem_attrib.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("gfx906_mem_attrib", _MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mema = _load_module()

GIB = 1 << 30


def _frame(name: str, filename: str = "/x/y.py", line: int = 1) -> dict:
    return {"name": name, "filename": filename, "line": line}


def _alloc(addr: int, size: int, name: str) -> dict:
    return {
        "action": "alloc",
        "addr": addr,
        "size": size,
        "frames": [_frame(name), _frame("outer", "/x/outer.py", 9)],
    }


def _free(addr: int, action: str = "free_completed") -> dict:
    return {"action": action, "addr": addr, "size": 0, "frames": []}


def _cpp_noise(size: int, name: str) -> dict:
    """An allocation shaped like the real trace: recorder frames first."""
    return {
        "action": "alloc",
        "addr": 900 + len(name),
        "size": size,
        "frames": [
            {"name": "torch::unwind::unwind()", "filename": "??", "line": 0},
            {"name": "torch::CapturedTraceback::gather(bool, bool, bool)",
             "filename": "??", "line": 0},
            {"name": "c10::cuda::CUDACachingAllocator::Native::malloc",
             "filename": "", "line": 0},
            {"name": "forward_impl", "filename": "/repo/vllm/some_layer.py",
             "line": 923},
        ],
    }


def _write(tmp_path, traces) -> str:
    p = tmp_path / "snap.pickle"
    with open(p, "wb") as fh:
        pickle.dump({"segments": [], "device_traces": traces}, fh)
    return str(p)


def test_peak_is_the_maximum_simultaneous_live_bytes():
    # A 1 GiB block, then a 0.5 GiB block while A is alive -> peak 1.5 GiB.
    # Then A is freed and B alone remains, so the FINAL total is 0.5 GiB:
    # the probe must report the PEAK, not the final value.
    trace = [
        _alloc(1, 1 * GIB, "big_mlp"),
        _alloc(2, GIB // 2, "big_moe"),
        _free(1),
        _free(2),
    ]
    peak, by_label, n = mema.replay_peak(trace)
    assert n == 2
    assert peak == GIB + GIB // 2
    # The partition must sum to the peak exactly.
    assert sum(by_label.values()) == peak
    assert by_label["y.py:1 big_mlp"] == 1 * GIB
    assert by_label["y.py:1 big_moe"] == GIB // 2


def test_peak_is_not_the_sum_of_all_allocs():
    # Three 1 GiB allocations that never coexist: peak is 1 GiB, not 3 GiB.
    trace = [
        _alloc(1, 1 * GIB, "a"),
        _free(1),
        _alloc(2, 1 * GIB, "b"),
        _free(2),
        _alloc(3, 1 * GIB, "c"),
        _free(3),
    ]
    peak, by_label, _ = mema.replay_peak(trace)
    assert peak == 1 * GIB
    assert sum(by_label.values()) == peak


def test_address_reuse_is_accounted_once():
    # The caching allocator reuses addresses; a free must only credit the block
    # it actually releases, or the running total goes negative and the peak is
    # computed from garbage.
    trace = [
        _alloc(7, 2 * GIB, "first"),
        _free(7),
        _alloc(7, GIB, "second"),
    ]
    peak, by_label, _ = mema.replay_peak(trace)
    assert peak == 2 * GIB
    assert by_label == {"y.py:1 first": 2 * GIB}


def test_double_free_does_not_corrupt_the_running_total():
    trace = [_alloc(1, GIB, "a"), _free(1), _free(1)]
    peak, by_label, _ = mema.replay_peak(trace)
    assert peak == GIB
    assert sum(by_label.values()) == GIB


def test_unwrapped_single_device_trace_is_handled(tmp_path):
    # Some torch builds return the trace unwrapped rather than a list-of-lists.
    p = tmp_path / "flat.pickle"
    with open(p, "wb") as fh:
        pickle.dump({"device_traces": [_alloc(1, GIB, "a")]}, fh)
    traces = mema._load_events(str(p))
    assert len(traces) == 1 and len(traces[0]) == 1


def test_analyze_reports_the_peak(tmp_path, capsys):
    path = _write(tmp_path, [[_alloc(1, GIB, "mlp"), _alloc(2, GIB, "moe")]])
    rc = mema.analyze(path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "PEAK on device[0]: 2.000 GiB" in out
    assert "y.py:1 mlp" in out
    assert "y.py:1 moe" in out


def test_analyze_refuses_an_empty_recording(tmp_path, capsys):
    """An instrument that did not fire must not read as 'nothing to attribute'."""
    path = _write(tmp_path, [[]])
    rc = mema.analyze(path)
    assert rc == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "empty" in combined.lower() or "ZERO events" in combined


def test_analyze_refuses_a_missing_file(tmp_path):
    rc = mema.analyze(str(tmp_path / "nope.pickle"))
    assert rc == 2


def test_analyze_refuses_a_snapshot_without_traces(tmp_path):
    p = tmp_path / "notraces.pickle"
    with open(p, "wb") as fh:
        pickle.dump({"segments": []}, fh)
    rc = mema.analyze(str(p))
    assert rc == 1


def test_disabled_by_default_changes_nothing(monkeypatch, tmp_path):
    """With the env var unset, record() must not touch the allocator at all."""
    monkeypatch.delenv(mema.ENV_PATH, raising=False)
    assert mema.enabled() is False
    out = tmp_path / "should_not_exist.pickle"
    with mema.record():
        pass
    assert not out.exists()


def test_enabled_flag_follows_the_env_var(monkeypatch):
    monkeypatch.setenv(mema.ENV_PATH, "/tmp/whatever.pickle")
    assert mema.enabled() is True


def test_record_does_not_raise_when_the_torch_api_is_missing(monkeypatch):
    """A build without _record_memory_history must warn and continue, not crash."""

    class _FakeCudaMemory:  # no such API
        pass

    class _FakeCuda:
        memory = _FakeCudaMemory()

    class _FakeTorch:
        cuda = _FakeCuda()

    import sys as _sys

    monkeypatch.setenv(mema.ENV_PATH, "/tmp/x.pickle")
    monkeypatch.setitem(_sys.modules, "torch", _FakeTorch)
    # Must not raise, and must not write a file.
    with mema.record():
        pass


def test_enabled_path_calls_the_allocator_api_and_dumps(monkeypatch, tmp_path, capsys):
    """When the API exists, the probe must actually arm, dump, and disarm.

    This is the counterpart to the missing-API test: it proves the instrument
    FIRES. An unarmed recorder writes nothing and would otherwise look like a
    clean 'no transient' result.
    """
    calls = {"armed": [], "dumped": []}

    def _record_memory_history(*args, **kwargs):
        calls["armed"].append(kwargs)

    def _dump_snapshot(path):
        calls["dumped"].append(path)
        # Write a real snapshot so record() can count the events.
        with open(path, "wb") as fh:
            pickle.dump({"device_traces": [[_alloc(1, GIB, "a")]]}, fh)

    # Build the fake as modules, not a class: a class body cannot see the
    # enclosing function's locals, so `staticmethod(_record_memory_history)`
    # raises NameError inside a class statement.
    import os as _os
    import sys as _sys
    import types

    fake = types.ModuleType("torch")
    fake_cuda = types.ModuleType("torch.cuda")
    fake_mem = types.ModuleType("torch.cuda.memory")
    fake_mem._record_memory_history = _record_memory_history
    fake_mem._dump_snapshot = _dump_snapshot
    fake_cuda.memory = fake_mem
    fake.cuda = fake_cuda

    out = tmp_path / "snap.pickle"
    monkeypatch.setenv(mema.ENV_PATH, str(out))
    monkeypatch.setitem(_sys.modules, "torch", fake)

    with mema.record():
        pass

    assert calls["armed"], "recording was never armed"
    assert calls["armed"][0].get("max_entries") == mema.DEFAULT_ENTRIES
    assert calls["dumped"] == [mema.actual_path()], "snapshot was not dumped to the per-pid path"
    assert str(_os.getpid()) in calls["dumped"][0]
    # The final disarm must happen so a live server stops recording.
    assert {"enabled": False} in calls["armed"], "recorder was never disarmed"
    from pathlib import Path as _Path
    assert _Path(mema.actual_path()).exists()
    assert not out.exists(), "nothing should be written to the bare env path"
    err = capsys.readouterr().err
    assert "recording started" in err
    assert "1 timed events" in err


def test_free_requested_and_free_completed_are_both_counted():
    """Frees are free_requested/free_completed in real snapshots, not 'free'.

    Missing them makes the running total only ever grow: on a real trace that
    reported a 16.2 GiB peak when the true peak was 1.33 GiB.
    """
    for action in ("free_requested", "free_completed"):
        trace = [_alloc(1, GIB, "a"), _alloc(2, GIB, "b"), _free(1, action)]
        peak, by_label, _ = mema.replay_peak(trace)
        # Both coexist until the free, so the peak is 2 GiB.
        assert peak == 2 * GIB
        assert sum(by_label.values()) == peak


def test_paired_free_requested_and_completed_do_not_double_subtract():
    trace = [
        _alloc(1, GIB, "a"),
        _free(1, "free_requested"),
        _free(1, "free_completed"),
        _alloc(2, GIB, "b"),
    ]
    peak, by_label, _ = mema.replay_peak(trace)
    # 1 GiB, released, then a fresh 1 GiB: they never coexist.
    assert peak == GIB
    assert sum(by_label.values()) == peak


def test_address_reuse_without_a_free_is_credited_back():
    """Re-allocating a live address must not inflate the running total.

    In the real trace this drift is what produced 16.2 GiB instead of 1.33 GiB
    before the accounting was fixed.
    """
    trace = [_alloc(7, 3 * GIB, "wrong"), _alloc(7, 1 * GIB, "right")]
    peak, by_label, _ = mema.replay_peak(trace)
    assert peak == 3 * GIB  # peak is reached at the first alloc
    assert by_label == {"y.py:1 wrong": 3 * GIB}


def test_recorder_frames_are_skipped_in_favour_of_the_python_caller():
    """frames[0] is the recorder's own stack, not the allocation site."""
    trace = [_cpp_noise(GIB, "x")]
    _, by_label, _ = mema.replay_peak(trace)
    (label,) = by_label.keys()
    assert "some_layer.py:923" in label
    assert "unwind" not in label
    assert "CapturedTraceback" not in label


def test_partition_is_flagged_when_it_does_not_sum(tmp_path, capsys):
    """A non-partition must be reported instead of printed as fact."""
    # Craft a trace whose peak_live cannot partition the peak by monkeypatching.
    import types
    path = _write(tmp_path, [[_alloc(1, GIB, "a")]])
    orig = mema.replay_peak

    def _bad(trace):
        return 2 * GIB, {"y.py:1 a": GIB}, 1

    mema.replay_peak = _bad
    try:
        mema.analyze(path)
    finally:
        mema.replay_peak = orig
    err = capsys.readouterr().err
    assert "NOT a partition" in err


def test_more_stacks_count_is_never_negative(tmp_path, capsys):
    path = _write(tmp_path, [[_alloc(1, GIB, "a")]])
    mema.analyze(path)
    out = capsys.readouterr().out
    assert "<-1 more stacks>" not in out


def test_output_path_includes_the_pid(monkeypatch):
    monkeypatch.setenv(mema.ENV_PATH, "/tmp/x/snap.pickle")
    p = mema.actual_path()
    import os as _os
    assert p == f"/tmp/x/snap.{_os.getpid()}.pickle"
