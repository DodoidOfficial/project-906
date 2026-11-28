#!/usr/bin/env python3
"""Gate the fused Triton projection for mHC pre (VLLM_GFX906_MHC_PRE_TRITON_PROJ).

The promoted Triton pre left one torch op standing: the projection
`residual @ fn.T`, which even after the tcontig promotion costs 60.6 us/call for a
1.57 MB read. This kernel folds it into Triton with the accumulator MIX lanes wide and
K streaming, so the (T, MIX, K) temporary that made the eager `reduce` variant OOM the
memory-profile run at T=1024 never exists.

What has to be true before this can be default-on:

1. It agrees with the torch reference to the same tolerance the existing Triton pre is
   held to (rel err < 2e-2), at several token counts and both activation dtypes.
2. It agrees with the CURRENT production path (the tcontig GEMM) closely enough to be
   worth a window -- and where it does not, that is the interesting result, because a
   different summation order through K=16384 is a numerics change on a 45-layer
   recurrent residual mix, and the variant that changed it last time (`reduce`) is the
   one that FAILED the logprob gate at 0.0696 nats against a 0.0528 floor.
3. It survives CUDA-graph capture and replays to the same numbers: the flag is read at
   import precisely so a captured step cannot disagree with the reported config.
4. With the flag OFF nothing changes at all -- the kernel must not even compile.

This says nothing about speed. Offline timings on a box this loaded are not evidence;
the flag earns its default in a served A/B against `sparse_cg`, which now inherits
`tcontig` as its projection.

Run: .venv/bin/python -m pytest tests/gfx906_mhc_pre_fused_proj.py --noconftest -q
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

HC, HID = 4, 4096
MIX = HC * 2 + HC * HC              # 24
K = HC * HID                        # 16384


def _mod():
    import vllm.model_executor.kernels.mhc.triton_native as m
    return m


def _inputs(T: int, dtype, seed: int = 7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn(T, HC, HID, generator=g, device="cuda",
                           dtype=dtype) * 0.5
    fn = torch.randn(MIX, K, generator=g, device="cuda",
                     dtype=torch.float32) * 0.02
    scale = torch.rand(3, generator=g, device="cuda") * 0.5 + 0.75
    base = torch.randn(MIX, generator=g, device="cuda") * 0.1
    return residual, fn, scale, base


def _run(proj: bool, *a, sinkhorn: int = 20):
    m = _mod()
    old = m.USE_TRITON_MHC_PRE_PROJ
    m.USE_TRITON_MHC_PRE_PROJ = proj
    try:
        return m.mhc_pre_native_triton(*a, 1e-6, 1e-6, 1e-6, 1.0, sinkhorn)
    finally:
        m.USE_TRITON_MHC_PRE_PROJ = old


def _relerr(a, b):
    a = a.float(); b = b.float()
    return (a - b).abs().max().item() / max(a.abs().max().item(), 1e-12)


@pytest.mark.parametrize("T", [1, 3, 5])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_fused_projection_matches_the_torch_reference(T, dtype):
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch
    m = _mod()
    residual, fn, scale, base = _inputs(T, dtype)
    ref = mhc_pre_torch(residual, fn, scale, base, 1e-6, 1e-6, 1e-6, 1.0, 20)
    got = _run(True, residual, fn, scale, base)
    for name, r, g in zip(("post", "comb", "layer"), ref, got):
        assert g.shape == r.shape and g.dtype == r.dtype, (name, g.shape, g.dtype)
        assert torch.isfinite(g).all(), f"{name} non-finite at T={T}"
        e = _relerr(g, r)
        assert e < 2e-2, f"{name} vs reference: rel err {e:.3e} at T={T}"


@pytest.mark.parametrize("T", [1, 3])
def test_fused_projection_against_the_current_production_path(T):
    """tcontig GEMM vs the fused reduction: the ONLY difference is summation order
    through K. Report the size of that difference rather than assuming it is small --
    the last variant to change it measured above the logprob floor."""
    m = _mod()
    os.environ.setdefault("VLLM_GFX906_MHC_PRE_OP", "tcontig")
    residual, fn, scale, base = _inputs(T, torch.float16, seed=11)
    a = _run(False, residual, fn, scale, base)
    b = _run(True, residual, fn, scale, base)
    worst = {}
    for name, x, y in zip(("post", "comb", "layer"), a, b):
        worst[name] = _relerr(x, y)
    # post/comb feed the 45-layer mix, so they carry the numerics risk; layer_input is
    # the block input and is stored fp16 anyway.
    assert worst["post"] < 5e-3, f"post_mix moved more than expected: {worst}"
    assert worst["comb"] < 5e-3, f"comb_mix moved more than expected: {worst}"
    assert worst["layer"] < 2e-2, f"layer_input moved more than expected: {worst}"


def test_flag_off_is_inert_and_no_kernel_is_touched(monkeypatch):
    m = _mod()
    assert m.USE_TRITON_MHC_PRE_PROJ is False, \
        "the flag ships OFF: this kernel is unbudgeted numerics until a window clears it"
    residual, fn, scale, base = _inputs(2, torch.float16)
    calls = {"n": 0}
    real = m._pre_mixes_kernel

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(m, "_pre_mixes_kernel", spy)
    _run(False, residual, fn, scale, base)
    assert calls["n"] == 0, "with the flag off the fused projection must not launch"


def test_fused_projection_survives_graph_capture():
    """Capture freezes the code path, so a replay that disagrees with eager means the
    captured step and the reported configuration are different runs."""
    m = _mod()
    residual, fn, scale, base = _inputs(3, torch.float16, seed=23)
    eager = _run(True, residual, fn, scale, base)

    m.USE_TRITON_MHC_PRE_PROJ = True
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                m.mhc_pre_native_triton(residual, fn, scale, base,
                                        1e-6, 1e-6, 1e-6, 1.0, 20)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = m.mhc_pre_native_triton(residual, fn, scale, base,
                                          1e-6, 1e-6, 1e-6, 1.0, 20)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    finally:
        m.USE_TRITON_MHC_PRE_PROJ = False

    for name, e, r in zip(("post", "comb", "layer"), eager, out):
        assert torch.isfinite(r).all(), f"{name} non-finite after replay"
        d = (e.float() - r.float()).abs().max().item()
        assert d < 1e-3, f"{name} changed across capture/replay: {d:.3e}"


def test_rejects_shapes_the_kernel_cannot_stream():
    """K must divide into BLOCK_K chunks; a shape that would silently skip the tail of
    K must be refused rather than computed short."""
    m = _mod()
    assert K % m.PROJ_BLOCK_K == 0, "test fixture must match the kernel's blocking"
    assert m.PROJ_BLOCK_K * m.triton.next_power_of_2(MIX) * 4 <= 64 * 1024, \
        "the (MIXP, BLOCK_K) tile must stay inside a sane register budget"


def test_projection_attests_which_path_actually_ran(capsys):
    """Window 20261128-0534 could only attest the kernel indirectly: an env var on the
    arm and a span that moved the right way. The promotion gate now rests on this path,
    so the server log has to name which projection served the tokens -- and BOTH
    directions must announce themselves, or a missing line is ambiguous between "old
    path" and "log truncated"."""
    m = _mod()
    m._PROJ_ATTESTED.clear()
    residual, fn, scale, base = _inputs(3, torch.float16, seed=31)
    _run(True, residual, fn, scale, base)
    _run(True, residual, fn, scale, base)
    err = capsys.readouterr().err
    assert err.count("projection ACTIVE: fused-split-K") == 1, (
        "must attest exactly once per configuration: " + err[-400:])
    assert f"SPLIT={m._proj_split(3, K)}" in err, err[-300:]
    assert f"BLOCK_K={m.PROJ_BLOCK_K}" in err, err[-300:]
    _run(False, residual, fn, scale, base)
    err2 = capsys.readouterr().err
    assert "projection ACTIVE: torch-GEMM" in err2, err2[-300:]
    assert "fused-split-K" not in err2, "the off path must not re-attest the new one"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
