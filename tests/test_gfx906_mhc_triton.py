# SPDX-License-Identifier: Apache-2.0
"""Agreement tests for the fused Triton mHC pre (VLLM_GFX906_MHC_TRITON).

Correctness only. Timing from a standalone probe is a FLOOR -- overlapping
launches understate the graphed step by ~1.6x on this box -- so nothing here
asserts on ms. Step-time claims come from in-situ ablation windows.

These tests exist because the first version of the kernel had a stride bug that
was invisible at T=1 and corrupted every neighbouring token row for T>1. A test
that only checks one token would have passed it, so the sweep over token counts
is the point of the file, not decoration.

Run: .venv/bin/python -m pytest -q --noconftest tests/test_gfx906_mhc_triton.py
"""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("fused mHC path is CUDA/HIP-only", allow_module_level=True)

# The package re-exports names from a submodule literally named `torch`, so the
# attribute path yields the real torch. Bind through importlib/sys.modules.
mhc_torch = importlib.import_module("vllm.model_executor.kernels.mhc.torch")

HC, HID = 4, 4096
KW = dict(rms_eps=1e-5, hc_pre_eps=1e-3, hc_sinkhorn_eps=1e-3,
          hc_post_mult_value=2.0, sinkhorn_repeat=20)


def make(T: int, dtype, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn(T, HC, HID, generator=g, device="cuda",
                           dtype=torch.float32).to(dtype)
    fn = torch.randn(HC * 2 + HC * HC, HC * HID, generator=g, device="cuda",
                     dtype=torch.float32)
    scale = torch.rand(3, generator=g, device="cuda") * 0.5 + 0.75
    base = torch.randn(HC * 2 + HC * HC, generator=g, device="cuda") * 0.1
    return residual, fn, scale, base


def run(args, triton_on: bool, **over):
    kw = dict(KW, **over)
    saved = mhc_torch._tri.USE_TRITON_MHC_PRE
    mhc_torch._tri.USE_TRITON_MHC_PRE = triton_on
    try:
        return mhc_torch.mhc_pre_torch(*args, **kw)
    finally:
        mhc_torch._tri.USE_TRITON_MHC_PRE = saved


def _relerr(a, b):
    a, b = a.float(), b.float()
    return (a - b).abs().max().item() / max(a.abs().max().item(), 1e-12)


ok, why = mhc_torch._tri.triton_pre_available(*make(2, torch.float16)[:2],
                                              sinkhorn_repeat=20, n_splits=1)
if not ok:
    pytest.skip(f"fused mHC pre not applicable on this device: {why}",
                allow_module_level=True)


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matches_reference_across_token_counts(T, dtype):
    """T>1 is the regression guard: a per-token row-stride bug is invisible at T=1."""
    args = make(T, dtype)
    ref = run(args, False)
    got = run(args, True)
    for name, r, g in zip(("post", "comb", "layer"), ref, got):
        assert torch.isfinite(g).all(), f"{name} non-finite at T={T}"
        assert g.shape == r.shape, f"{name} shape {tuple(g.shape)} != {tuple(r.shape)}"
        assert g.dtype == r.dtype, f"{name} dtype {g.dtype} != {r.dtype}"
        e = _relerr(g, r)
        assert e < 2e-2, f"{name} disagrees at T={T}, {dtype}: rel err {e:.3e}"


@pytest.mark.parametrize("iters", [1, 2, 3, 8, 19, 20])
def test_sinkhorn_iteration_count_is_honored(iters):
    """The iteration count is a numerics knob, not a constant: a hardcoded 20
    would agree at iters=20 and be wrong everywhere else."""
    args = make(3, torch.float16)
    r = run(args, False, sinkhorn_repeat=iters)
    g = run(args, True, sinkhorn_repeat=iters)
    assert _relerr(g[1], r[1]) < 2e-2, f"comb disagrees at sinkhorn_repeat={iters}"


def test_tokens_do_not_share_rows():
    """Zeroing token 2 must leave tokens 0 and 1 bit-identical.

    This is the direct expression of the bug the first version had: `comb` was
    stored with a row stride of hc_mult instead of hc_mult**2, so writes for
    token N landed on token N-1's tail. At T=1 that is invisible.
    """
    res, fn, scale, base = make(3, torch.float16)
    kw = (KW["rms_eps"], KW["hc_pre_eps"], KW["hc_sinkhorn_eps"],
          KW["hc_post_mult_value"])
    comb_before = mhc_torch._tri.mhc_pre_native_triton(res, fn, scale, base,
                                                       *kw, 20)[1].clone()
    res2 = res.clone()
    res2[2] = 0.0
    comb_after = mhc_torch._tri.mhc_pre_native_triton(res2, fn, scale, base,
                                                      *kw, 20)[1]
    # NOT torch.equal: the pre GEMM (x @ fn.T) is bitwise NONDETERMINISTIC on this
    # stack -- the same input twice differs by ~1.5e-5 raw (~1e-9 after Sinkhorn),
    # which is a property of the skinny fp32 GEMM, not of this kernel. Measured,
    # not assumed. So the isolation check is a tolerance check, and the tolerance
    # is far tighter than any real row overlap (which would be O(1)).
    tol = dict(rtol=1e-5, atol=1e-6)
    assert torch.allclose(comb_after[0], comb_before[0], **tol), (
        "token 0's comb moved when only token 2 changed -> rows overlap")
    assert torch.allclose(comb_after[1], comb_before[1], **tol), (
        "token 1's comb moved when only token 2 changed -> rows overlap")
    delta = (comb_after[2] - comb_before[2]).abs().max().item()
    assert delta > 1e-3, (
        f"token 2 was zeroed and its comb barely moved ({delta:.2e}) -> the "
        "kernel ignored its input")


def test_inert_when_flag_off():
    args = make(2, torch.float16)
    out = run(args, False)
    assert isinstance(out, tuple) and len(out) == 3


def test_refuses_unsupported_shapes_rather_than_guessing():
    res, fn, scale, base = make(2, torch.float32)          # wrong activation dtype
    ok, why = mhc_torch._tri.triton_pre_available(res, fn, sinkhorn_repeat=20)
    assert not ok and why, "fp32 activations must not take the fused path silently"

    res, fn, scale, base = make(2, torch.float16)
    ok, why = mhc_torch._tri.triton_pre_available(res, fn, sinkhorn_repeat=20,
                                                  n_splits=2)
    assert not ok and why, "n_splits>1 must fall back to the reference"
