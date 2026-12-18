#!/usr/bin/env python3
"""Gate the live `mhc_pre` op-mode seam (CPU only, no engine, no GPU).

What this must prove, in order of how much it would cost to learn the hard way:

1. With no control file configured, `pre_op_mode()` behaves exactly as it always
   did -- the seam is inert, and a production boot cannot be affected by it.
2. A control file OVERRIDES the static env var, including overriding it back to the
   default "" (an empty file is a real request for the reference path, not "no
   opinion" -- otherwise a sweep could not measure the default at all).
3. A missing, half-written or unrecognised control file changes NOTHING. A torn
   write in the middle of a scoring pass must not silently move numerics.
4. Switching modes mid-run reproduces the same numbers as a fresh process in each
   mode. This is the test that matters: the seam exists to A/B layouts inside one
   boot, and the (K,M)-contiguous weight is cached per source tensor. If a stale
   cache entry survived a switch, a sweep would report one variant and measure
   another -- the exact failure shape this project keeps hitting.
5. `describe()` reports the live mode, because describe() is what a served run
   prints as evidence of which path ran.

Run:  .venv/bin/python -m pytest tests/gfx906_mhc_preop_live.py --noconftest -q
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402


def load():
    """(gfx906_mhc, gfx906_ablate) as fresh module objects with cleared caches."""
    import vllm.gfx906_ablate as ab
    ab._MHC_PRE_LIVE.update({"path": None, "checked": 0.0, "value": None})
    ab._MHC_PRE_LIVE["seen"] = set()
    fp = REPO / "vllm" / "gfx906_mhc.py"
    spec = importlib.util.spec_from_file_location("gfx906_mhc_live_gate", fp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._LIVE_SEAM = None
    m.reset_cache()
    return m, ab


def write_ctrl(path: Path, value: str) -> None:
    path.write_text(value + "\n")


def test_no_control_file_is_inert(monkeypatch, tmp_path):
    m, _ab = load()
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP", raising=False)
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP_FILE", raising=False)
    # No file => the seam has no opinion, so the static config governs. With nothing
    # set at all that is the PROMOTED mode, not the reference path (see the promotion
    # record in gfx906_mhc._PROMOTED_MODE); an explicit empty value is what selects
    # the reference GEMM.
    assert m.pre_op_mode() == m._PROMOTED_MODE, "unset must follow the promotion"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    assert m.pre_op_mode() == "", "an explicit empty value opts out"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "reduce")
    assert m.pre_op_mode() == "reduce", "static env still works with no file"


def test_control_file_overrides_the_env(monkeypatch, tmp_path):
    m, _ab = load()
    ctrl = tmp_path / "preop"
    write_ctrl(ctrl, "reduce")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "tcontig")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP_FILE", str(ctrl))
    assert m.pre_op_mode() == "reduce", "the control file must beat the env var"
    # An empty file is an explicit request for the reference path, not "no opinion".
    write_ctrl(ctrl, "")
    _ab._MHC_PRE_LIVE["checked"] = 0.0
    assert m.pre_op_mode() == "", "an empty control file must force the default"


def test_bad_control_file_changes_nothing(monkeypatch, tmp_path):
    m, ab = load()
    ctrl = tmp_path / "preop"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "tcontig")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP_FILE", str(ctrl))
    # First read: no such file yet -> falls back to the static env.
    assert m.pre_op_mode() == "tcontig"
    # A garbage value is not a mode: keep the previous value, do not raise, do not
    # silently fall through to the default path.
    write_ctrl(ctrl, "tcontigx")
    ab._MHC_PRE_LIVE["checked"] = 0.0
    assert m.pre_op_mode() == "tcontig", "a bad value must not change the mode"
    ctrl.unlink()
    ab._MHC_PRE_LIVE["checked"] = 0.0
    assert m.pre_op_mode() == "tcontig", "a vanished file must not change the mode"
    # A valid value still applies afterwards -- the guard must not latch.
    write_ctrl(ctrl, "reduce")
    ab._MHC_PRE_LIVE["checked"] = 0.0
    assert m.pre_op_mode() == "reduce"


def test_static_env_rejects_an_unknown_mode(monkeypatch, tmp_path):
    m, _ab = load()
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP_FILE", raising=False)
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "banana")
    try:
        m.pre_op_mode()
    except ValueError as e:
        assert "banana" in str(e)
    else:
        raise AssertionError("an unknown static mode must raise, not be ignored")


def test_ttl_suppresses_repeated_reads(monkeypatch, tmp_path):
    m, _ab = load()
    ctrl = tmp_path / "preop"
    write_ctrl(ctrl, "reduce")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP_FILE", str(ctrl))
    assert m.pre_op_mode() == "reduce"
    write_ctrl(ctrl, "")
    # Inside the ttl the file is not re-read: this is what keeps a per-call hook
    # off the hot path. The driver sleeps between configs, so this is a feature.
    assert m.pre_op_mode() == "reduce", "ttl must be honoured"


def test_describe_follows_the_live_mode(monkeypatch, tmp_path):
    m, _ab = load()
    ctrl = tmp_path / "preop"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP_FILE", str(ctrl))
    write_ctrl(ctrl, "tcontig")
    d = m.describe()
    assert "tcontig" in d, f"describe() must report the live mode, got: {d!r}"


# --------------------------------------------------------------------------- #
# 4. the numerics of switching mid-run
# --------------------------------------------------------------------------- #


def test_switching_modes_mid_run_matches_fresh_processes(monkeypatch, tmp_path):
    """A/B inside one boot must equal two separate processes, one per mode."""
    m, _ab = load()
    ctrl = tmp_path / "preop"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP_FILE", str(ctrl))
    ROWS, K, M = 3, 4096 * 4, 24        # x: (ROWS, K), fn: (M, K) -> (ROWS, M)
    x = torch.randn(ROWS, K, dtype=torch.float32)
    fn = torch.randn(M, K, dtype=torch.float32)

    # Fresh-process reference for each mode: clear the seam state and the weight
    # cache, then run that mode once, exactly as a boot that only ever saw it would.
    ref = {}
    for mode in ("", "tcontig", "reduce"):
        m.reset_cache()
        _ab._MHC_PRE_LIVE.update({"path": None, "checked": 0.0, "value": None})
        write_ctrl(ctrl, mode)
        ref[mode] = m.pre_mixes(x, fn)

    # Now walk the modes in ONE session without clearing the cache between them --
    # what the sweep driver does.
    _ab._MHC_PRE_LIVE.update({"path": None, "checked": 0.0, "value": None})
    m.reset_cache()
    for mode in ("", "tcontig", "reduce", "tcontig", "", "reduce"):
        write_ctrl(ctrl, mode)
        _ab._MHC_PRE_LIVE["checked"] = 0.0
        got = m.pre_mixes(x, fn)
        want = ref[mode]
        d = (got - want).abs().max().item()
        assert d < 1e-4, (f"mode {mode!r} after switching differs by {d:.3g} from "
                          f"its fresh-run value -- a stale cache entry is being "
                          f"served across the switch")
        assert torch.isfinite(got).all(), f"mode {mode!r} produced non-finite mixes"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
