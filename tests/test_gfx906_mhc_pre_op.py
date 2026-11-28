# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the gfx906 mHC pre-op variants (VLLM_GFX906_MHC_PRE_OP).

Run with the repo env sourced. ``--noconftest`` is needed on this host because
tests/conftest.py imports tblib, which is not installed here:

    source ~/vllm-native-env.sh
    .venv/bin/python -m pytest tests/test_gfx906_mhc_pre_op.py -q --noconftest
"""

from __future__ import annotations

import pytest
import torch

from vllm import gfx906_mhc
from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch

HC_MULT = 4
HIDDEN = 64            # small: these tests check math, not performance
MIX_HC = (2 + HC_MULT) * HC_MULT     # 24
D_MODEL = HC_MULT * HIDDEN           # 256
RMS_EPS = 1e-6
HC_PRE_EPS = 1e-6
SINKHORN_EPS = 1e-6
POST_MULT = 2.0
ITERS = 20


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    gfx906_mhc.reset_cache()
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP", raising=False)
    yield
    gfx906_mhc.reset_cache()


def _inputs(tokens: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    residual = torch.randn(tokens, HC_MULT, HIDDEN, generator=g,
                           dtype=torch.float32).half()
    fn = torch.randn(MIX_HC, D_MODEL, generator=g, dtype=torch.float32)
    hc_scale = torch.rand(3, generator=g, dtype=torch.float32)
    hc_base = torch.randn(MIX_HC, generator=g, dtype=torch.float32)
    return residual, fn, hc_scale, hc_base


def _run(tokens: int, seed: int = 0):
    residual, fn, hc_scale, hc_base = _inputs(tokens, seed)
    return mhc_pre_torch(residual, fn, hc_scale, hc_base, RMS_EPS, HC_PRE_EPS,
                         SINKHORN_EPS, POST_MULT, ITERS)


# ---------------------------------------------------------------- flag hygiene

def test_mode_defaults_to_off():
    assert gfx906_mhc.pre_op_mode() == ""


def test_mode_rejects_garbage(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "fastplease")
    with pytest.raises(ValueError, match="VLLM_GFX906_MHC_PRE_OP"):
        gfx906_mhc.pre_op_mode()


def test_off_path_builds_no_cache(monkeypatch):
    """Inert means inert: no transpose, no copy, no extra allocation."""
    _, fn, _, _ = _inputs(1)
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP", raising=False)
    gfx906_mhc.pre_mixes(torch.randn(1, D_MODEL), fn)
    assert gfx906_mhc.cache_info() == 0


def test_describe_names_the_active_variant(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "tcontig")
    assert "contiguous" in gfx906_mhc.describe()


# ------------------------------------------------------------------- numerics

@pytest.mark.parametrize("mode", ["tcontig", "reduce"])
@pytest.mark.parametrize("tokens", [1, 3])
def test_variants_match_reference(monkeypatch, mode, tokens):
    """Same math, different summation order: close, and check WHICH outputs move.

    comb_mix is the Sinkhorn-normalised residual mixing matrix -- the thing that
    actually steers the residual stream -- so it is the output that matters, and
    the tolerance on it is deliberately tighter than on layer_input.
    """
    base_post, base_comb, base_in = _run(tokens)
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", mode)
    post, comb, layer_in = _run(tokens)

    assert post.shape == base_post.shape
    assert comb.shape == base_comb.shape
    assert layer_in.shape == base_in.shape
    assert torch.isfinite(post).all() and torch.isfinite(comb).all()
    assert torch.isfinite(layer_in).all()

    d_post = (post - base_post).abs().max().item()
    d_comb = (comb - base_comb).abs().max().item()
    # fp16 residual, fp32 accumulate: 1e-2 covers fp16 rounding of layer_input
    # itself (~5e-4 at unit scale) plus the summation-order shift.
    d_in = (layer_in.float() - base_in.float()).abs().max().item()
    assert d_comb < 1e-3, f"{mode}: comb moved {d_comb:.2e} -- that steers output"
    assert d_post < 1e-3, f"{mode}: post_mix moved {d_post:.2e}"
    assert d_in < 1e-2, f"{mode}: layer_input moved {d_in:.2e}"


@pytest.mark.parametrize("mode", ["tcontig", "reduce"])
def test_sinkhorn_still_doubly_stochastic(monkeypatch, mode):
    """The variants must not break the normalisation the loop is there to enforce."""
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", mode)
    _, comb, _ = _run(3)
    # rows sum to ~1 after Sinkhorn (within eps slack on both axes)
    row_sums = comb.sum(-1)
    assert (row_sums - 1.0).abs().max().item() < 5e-2, row_sums


# ----------------------------------------------------------------- the cache

def test_kmajor_is_transposed_and_contiguous():
    _, fn, _, _ = _inputs(1)
    t = gfx906_mhc.fn_kmajor(fn)
    assert t.shape == (D_MODEL, MIX_HC)
    assert t.is_contiguous()
    assert torch.equal(t, fn.t().contiguous())


def test_cache_rebuilds_when_storage_is_swapped():
    """A loader that assigns .data keeps the tensor object but changes storage."""
    _, fn, _, _ = _inputs(1)
    first = gfx906_mhc.fn_kmajor(fn).clone()
    assert torch.equal(gfx906_mhc.fn_kmajor(fn), first)      # cached hit

    fn.data = torch.randn(MIX_HC, D_MODEL)
    again = gfx906_mhc.fn_kmajor(fn)
    assert not torch.equal(again, first), "served a stale transpose after .data swap"
    assert torch.equal(again, fn.t().contiguous())


def test_cache_rebuilds_on_inplace_update():
    _, fn, _, _ = _inputs(1)
    first = gfx906_mhc.fn_kmajor(fn).clone()
    fn.add_(1.0)                       # bumps _version, storage unchanged
    again = gfx906_mhc.fn_kmajor(fn)
    assert not torch.equal(again, first), "served a stale transpose after add_"
    assert torch.equal(again, fn.t().contiguous())


def test_cache_holds_two_independent_weights():
    _, fn_a, _, _ = _inputs(1, seed=1)
    _, fn_b, _, _ = _inputs(1, seed=2)
    ta, tb = gfx906_mhc.fn_kmajor(fn_a), gfx906_mhc.fn_kmajor(fn_b)
    assert gfx906_mhc.cache_info() == 2
    assert not torch.equal(ta, tb)
    assert torch.equal(gfx906_mhc.fn_kmajor(fn_a), ta)


# --------------------------------------------------------- the documented traps

def test_operand_swap_is_still_wrong_on_cpu_too():
    """Recorded so nobody re-derives it: swapping operands does not help.

    The microbench measured 3430 us for matmul(fn, x.t()) at T=1 against 240 us
    for the reference -- the transpose is not the only problem, the shape is.
    Asserted here only as a correctness equivalence, since speed is a GPU claim.
    """
    residual, fn, _, _ = _inputs(1)
    x = residual.flatten(1).float()
    ref = x @ fn.t()
    swapped = torch.matmul(fn, x.t()).t()
    assert (swapped - ref).abs().max().item() < 1e-2


def test_fallback_warning_survives_a_plain_logger(monkeypatch, caplog):
    """The line that says "you are NOT on the fused path" must be able to say it.

    ``_logger`` in kernels/mhc/torch.py is a stdlib ``logging.Logger``, which has no ``warning_once``
    (that is vLLM's logger wrapper). So the fall-back branch -- taken whenever the fused kernel is
    enabled but not applicable to the tensors -- raised AttributeError on its way to warning, and the
    documented graceful degradation was in fact a crash. Two things depended on that line being
    reachable: anyone reading a benchmark to learn which path ran, and any shape the fused kernel
    declines (hc_mult != 4, n_splits != 1, hidden not a multiple of the tile).

    This test is deliberately run with a plain logger and a CPU tensor: it is asserting on the
    messenger, not the math.
    """
    import logging

    import importlib
    # importlib, not `from ...mhc import torch`: that package's __init__ does `import torch`, so the
    # attribute name on the package is third-party torch and the submodule is shadowed.
    mhc_torch = importlib.import_module("vllm.model_executor.kernels.mhc.torch")
    mhc_tri = importlib.import_module("vllm.model_executor.kernels.mhc.triton_native")

    plain = logging.getLogger("gfx906_test_plain_logger")
    assert not hasattr(plain, "warning_once"), "fixture assumes a stdlib logger"
    monkeypatch.setattr(mhc_torch, "_logger", plain)
    monkeypatch.setattr(mhc_tri, "USE_TRITON_MHC_PRE", True)

    residual, fn, hc_scale, hc_base = _inputs(1)      # CPU tensors: the fused kernel declines these
    with caplog.at_level(logging.WARNING):
        out = mhc_torch.mhc_pre_torch(
            residual=residual, fn=fn, hc_scale=hc_scale, hc_base=hc_base,
            rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0, sinkhorn_repeat=20)
    # (post_mix, comb_mix, layer_input). layer_input is the one output whose width is unambiguous:
    # it is the collapsed hidden size, so a wrong tensor here means the reference path did not run.
    assert len(out) == 3, f"expected the 3-tuple contract, got {len(out)} outputs"
    assert out[-1].shape[-1] == residual.shape[-1], (
        f"layer_input should be hidden-width ({residual.shape[-1]}); "
        f"got shape {tuple(out[-1].shape)}")
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "NOT the fused path" in text, (
        "the fall-back ran but never announced which path it took; a reader cannot tell a fused "
        f"measurement from a reference one. Captured: {text[:200]!r}")
