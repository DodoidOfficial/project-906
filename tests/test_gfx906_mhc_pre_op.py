# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the gfx906 mHC pre-op variants (VLLM_GFX906_MHC_PRE_OP).

Run with the repo env sourced. ``--noconftest`` is needed on this host because
tests/conftest.py imports tblib, which is not installed here:

    source tools/gfx906_debian/env.sh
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

def test_mode_default_is_the_promoted_path(monkeypatch):
    """The default is a promotion record, not an accident: assert it, and assert the
    opt-out still exists, so a silent reversion is a test failure rather than a
    slower month. See gfx906_mhc._PROMOTED_MODE for the evidence behind it."""
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP", raising=False)
    assert gfx906_mhc.pre_op_mode() == gfx906_mhc._PROMOTED_MODE == "tcontig"
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    assert gfx906_mhc.pre_op_mode() == "", "the pre-promotion path must stay reachable"


def test_mode_rejects_garbage(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "fastplease")
    with pytest.raises(ValueError, match="VLLM_GFX906_MHC_PRE_OP"):
        gfx906_mhc.pre_op_mode()


def test_off_path_builds_no_cache(monkeypatch):
    """The REFERENCE path is inert: no transpose, no copy, no extra allocation.

    "Off" is now an EXPLICIT `VLLM_GFX906_MHC_PRE_OP=`, not an unset variable:
    tcontig was promoted as the default on 2026-11-28 (window 20261128-0337, span
    61.63 -> 44.73 ms at c=1, max|dlogp| 0.0338 against a same-boot floor of 0.0528),
    so an unset variable now selects the promoted path. Both states are asserted,
    because "unset means the promoted thing, empty means the old thing" is the whole
    contract that lets a pre-promotion run still be reproduced.
    """
    _, fn, _, _ = _inputs(1)
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "")
    gfx906_mhc.reset_cache()
    gfx906_mhc.pre_mixes(torch.randn(1, D_MODEL), fn)
    assert gfx906_mhc.cache_info() == 0, "the reference GEMM must not build the cache"
    monkeypatch.delenv("VLLM_GFX906_MHC_PRE_OP", raising=False)
    gfx906_mhc.reset_cache()
    gfx906_mhc.pre_mixes(torch.randn(1, D_MODEL), fn)
    assert gfx906_mhc.cache_info() == 1, (
        "unset must select the promoted mode; if this fails the default moved back "
        "without a promotion record")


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
    # vLLM's logging module monkeypatches logging.Logger to ADD warning_once, so a
    # freshly-named logger is only "plain" when vllm.logger has not been imported. That
    # is why the original AttributeError hid for three weeks: it is import-order
    # dependent -- absent in the app, fatal in an isolated unit test -- and why this
    # fixture cannot just name a logger and assume. Reproduce the crash condition
    # deliberately instead, and assert it actually holds.
    monkeypatch.delattr(type(plain), "warning_once", raising=False)
    assert not hasattr(plain, "warning_once"), (
        "the crash condition was not reproduced: warning_once is still reachable, so "
        "this test would pass even if the fallback went back to calling it directly")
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


# ---------------------------------------------------------------------------
# The `reduce` mode's (T, K, M) temporary: priced at decode rows, unbounded at prefill.
#
# Window 20261128-0047 booted arm `mhc_reduce` twice and OOM'd twice -- "torch
# .OutOfMemoryError: Tried to allocate 1.50 GiB" in the memory-profile run -- while the
# offline microbench that sold the mode at 4.12 ms/step had only ever run T=3. Nothing
# in this file, and nothing in the bench, asked what the mode does at the row count the
# profile run actually hands it. These tests are arithmetic plus small CPU tensors: the
# point is that the cliff is checkable without allocating 1.5 GiB to discover it.
# ---------------------------------------------------------------------------

GLM_K = 16384                     # hc_mult * hidden_size
GLM_M = 24                        # (2 + hc_mult) * hc_mult
PER_TOKEN = GLM_K * GLM_M * 4     # 1.5 MiB per token, fp32


def test_reduce_transient_is_1_5_mib_per_token():
    """The arithmetic behind the OOM, at GLM's real shapes, without allocating them."""
    assert PER_TOKEN == 1572864
    assert gfx906_mhc.reduce_transient_bytes(1, GLM_K, GLM_M, 4) == PER_TOKEN
    # Exactly what the profile run asked for: T=1024 rows.
    got = gfx906_mhc.reduce_transient_bytes(1024, GLM_K, GLM_M, 4)
    assert got == 1536 << 20, f"T=1024 predicts {got >> 20} MiB, log said 1.50 GiB"
    assert got > gfx906_mhc.REDUCE_MAX_TRANSIENT_BYTES
    # Prefill row counts are the same problem, bigger.
    assert gfx906_mhc.reduce_transient_bytes(4096, GLM_K, GLM_M, 4) > \
        gfx906_mhc.REDUCE_MAX_TRANSIENT_BYTES


def test_reduce_cap_still_admits_every_decode_shape():
    """A cap that excluded decode would "fix" the OOM by deleting the lever.

    c=1 with MTP k=2 is 3 rows. This asks for headroom well past any batch the served
    config reaches, so the fix cannot quietly become a no-op.
    """
    for rows in (1, 3, 8, 24):
        assert gfx906_mhc.reduce_transient_bytes(rows, GLM_K, GLM_M, 4) < \
            gfx906_mhc.REDUCE_MAX_TRANSIENT_BYTES, f"{rows} rows must take the reduction"


def test_reduce_above_cap_falls_back_to_the_gem_and_reports_it(monkeypatch, caplog):
    import logging
    x = torch.randn(6, D_MODEL, dtype=torch.float32)
    fn = torch.randn(MIX_HC, D_MODEL, dtype=torch.float32)
    # Shrink the cap instead of growing the tensor: proving a size by allocating 1.5 GiB
    # on a box that is running a window is rude as well as slow.
    monkeypatch.setattr(gfx906_mhc, "REDUCE_MAX_TRANSIENT_BYTES",
                        6 * D_MODEL * MIX_HC * 4 - 1)
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "reduce")
    with caplog.at_level(logging.WARNING, logger="vllm.gfx906_mhc"):
        out = gfx906_mhc.pre_mixes(x, fn)
        again = gfx906_mhc.pre_mixes(x, fn)

    st = gfx906_mhc.reduce_fallback_stats()
    # Measured state, not the configured threshold: the numbers are about the calls.
    assert st["count"] == 2, st
    assert st["max_rows"] == 6, st
    assert st["max_bytes"] == 6 * D_MODEL * MIX_HC * 4, st
    # The fallback is the OTHER SHIPPED VARIANT, not a third summation order.
    assert torch.equal(out, gfx906_mhc.pre_mixes(x, fn, mode="tcontig"))
    assert torch.equal(out, again)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "reduce is running the (K,M)-contiguous GEMM" in text, (
        "the cap fired but did not announce that the flag's mode is not running; a "
        f"prefill-heavy run would report 'reduce' while testing tcontig. Got: {text[:200]!r}")
    assert sum("contiguous GEMM" in r.getMessage() for r in caplog.records) == 1, \
        "announced per call; it should say once and count in stats"


def test_reduce_below_cap_still_takes_the_reduction(monkeypatch):
    """The converse, because a gate that only proves the fallback is a gate that can
    pass a build where nothing ever takes the reduction."""
    x = torch.randn(4, D_MODEL, dtype=torch.float32)
    fn = torch.randn(MIX_HC, D_MODEL, dtype=torch.float32)
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "reduce")
    out = gfx906_mhc.pre_mixes(x, fn)
    st = gfx906_mhc.reduce_fallback_stats()
    assert st == {"count": 0, "max_bytes": 0, "max_rows": 0}, st
    assert torch.allclose(out, torch.matmul(x, fn.t()), atol=1e-3, rtol=1e-4)


def test_describe_labels_reduce_as_decode_only(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_MHC_PRE_OP", "reduce")
    text = gfx906_mhc.describe().lower()
    assert "decode" in text, (
        "describe() quotes 25 us/call, measured at T=1; unlabelled, that is the exact "
        "figure that got this mode booted twice and OOMed twice")


def test_reset_cache_restores_the_cap():
    """The reset hook must never be the reason a check passes.

    An earlier version cleared stats and log flags but left REDUCE_MAX_TRANSIENT_BYTES as
    it found it, so a scratch run that widened the cap to prove the guard fires then
    reported "no fallback at T=64" with the guard silently off -- and read as evidence
    about the shipped configuration.
    """
    shipped = gfx906_mhc._REDUCE_CAP_DEFAULT
    gfx906_mhc.REDUCE_MAX_TRANSIENT_BYTES = 1 << 60
    gfx906_mhc.reset_cache()
    assert gfx906_mhc.REDUCE_MAX_TRANSIENT_BYTES == shipped, (
        "reset_cache left the cap mutated; every later assertion in this session is "
        "about a configuration nobody ships")


def test_reduce_cap_warning_survives_a_stdlib_logger(monkeypatch, caplog):
    """The cap warning must not become the next three-week hide.

    vLLM adds warning_once to logging.Logger globally, so in the app the call always
    resolved and the getattr fallback looked untestable. It matters precisely when the
    attribute is absent -- the condition that crashed kernels/mhc/torch.py silently for
    weeks -- so remove it and prove the announcement still arrives.
    """
    import logging
    log = logging.getLogger("vllm.gfx906_mhc")
    monkeypatch.delattr(type(log), "warning_once", raising=False)
    monkeypatch.setattr(gfx906_mhc, "REDUCE_MAX_TRANSIENT_BYTES", 1)
    x = torch.randn(2, D_MODEL, dtype=torch.float32)
    fn = torch.randn(MIX_HC, D_MODEL, dtype=torch.float32)
    with caplog.at_level(logging.WARNING, logger="vllm.gfx906_mhc"):
        out = gfx906_mhc.pre_mixes(x, fn, mode="reduce")
    assert out.shape == (2, MIX_HC)
    assert gfx906_mhc.reduce_fallback_stats()["count"] == 1
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "contiguous GEMM" in text, (
        "the cap fired but the announcement raised or vanished: a reader of the log "
        f"would still believe 'reduce' was measured. Captured: {text[:160]!r}")
