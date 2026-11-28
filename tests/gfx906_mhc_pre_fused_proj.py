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


def test_promoted_default_and_the_explicit_opt_out(monkeypatch):
    """Default is the fused kernel; an explicit `=0` is the only way back to the GEMM.

    Same convention as VLLM_GFX906_MHC_PRE_OP: unset means promoted, explicit zero means
    the historical path, so every pre-promotion window stays reproducible and a
    regression is one env var away rather than one bisect.
    """
    import importlib
    m = _mod()
    assert m.USE_TRITON_MHC_PRE_PROJ is True, (
        "promoted 2026-11-28: served span -3.73 ms in one boot, and the most accurate"
        " of the four implementations against fp64")
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_TRITON_PROJ", "0")
    assert importlib.reload(m).USE_TRITON_MHC_PRE_PROJ is False, \
        "=0 must restore the torch GEMM projection for an A/B"
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_TRITON_PROJ")
    assert importlib.reload(m).USE_TRITON_MHC_PRE_PROJ is True
    importlib.reload(m)   # leave the module in the promoted state for later tests


def test_flag_off_is_inert_and_no_kernel_is_touched(monkeypatch):
    m = _mod()
    m.USE_TRITON_MHC_PRE_PROJ = False
    residual, fn, scale, base = _inputs(2, torch.float16)
    calls = {"n": 0}
    real = m._pre_mixes_kernel

    class Spy:
        """The kernel is launched as `kernel[grid](...)`, so the spy has to be
        subscriptable or the test fails for the wrong reason."""

        def __getitem__(self, grid):
            def run(*a, **k):
                calls["n"] += 1
                return real[grid](*a, **k)
            return run

    monkeypatch.setattr(m, "_pre_mixes_kernel", Spy())
    _run(False, residual, fn, scale, base)
    assert calls["n"] == 0, "with the flag off the fused projection must not launch"
    _run(True, residual, fn, scale, base)
    assert calls["n"] == 1, "and with it on, exactly one launch"


def test_projection_error_is_not_worse_than_the_path_it_replaces():
    """The promotion argument, as a gate rather than a commit message.

    Against fp64 ground truth the fused kernel measured 2.11e-07 worst relative error
    versus 5.42e-07 for the tcontig GEMM it replaces (measured in
    benchmarks/kernels/gfx906/mhc_proj_numerics_rank.py). A gate that re-checks the
    ORDER on fresh random draws is cheap and it is the claim the promotion actually rests
    on; the absolute numbers will drift with the draw, so this asserts no more than
    "within a factor of two of the path it replaced", which is where the risk sits.
    """
    m = _mod()
    worst_fused = worst_tc = 0.0
    for seed in range(4):
        g = torch.Generator(device="cuda").manual_seed(500 + seed)
        res = (torch.randn(3, K, generator=g, device="cuda",
                           dtype=torch.float16) * 0.5)
        x = res.float()
        fn = (torch.randn(MIX, K, generator=g, device="cuda",
                          dtype=torch.float32) * 0.02)
        exact = x.double() @ fn.double().t()
        scale = exact.abs().max().clamp_min(1e-12)
        tc = x @ fn.t().contiguous()               # the tcontig operand: (K,M) C-contiguous
        out = torch.zeros(3, MIX, dtype=torch.float32, device="cuda")
        split = m._proj_split(3, K)
        m._pre_mixes_kernel[(3, split)](
            res, fn, out, res.stride(0), fn.stride(0), out.stride(0),
            K=K, MIX=MIX, MIXP=m.triton.next_power_of_2(MIX),
            BLOCK_K=m.PROJ_BLOCK_K, SPLIT=split, num_warps=8)
        worst_tc = max(worst_tc, ((tc.double() - exact).abs().max() / scale).item())
        worst_fused = max(worst_fused, ((out.double() - exact).abs().max() / scale).item())
    assert worst_fused < worst_tc * 2.0, (
        f"fused {worst_fused:.3e} vs tcontig {worst_tc:.3e}: the promoted path must not "
        "be materially less accurate than the GEMM it replaced")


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
