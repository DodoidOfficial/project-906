"""Offline gate for the tiled indexer-logits kernel (VLLM_GFX906_MQA_LOGITS_TILED).

Why each test is here:

* correctness against a float64 reference, not just against the torch fallback --
  the fallback rounds every score to the bf16 grid before the relu, so comparing
  only to it would bless one arbitrary rounding instead of measuring error;
* selection-set overlap, because the consumer is top-k. A kernel that is more
  accurate than the reference can still pick a different set of tokens, and on a
  sparse-attention path that is the only thing the model sees;
* a peak-memory bound, because the bug this kernel exists to fix was an OOM
  (1 GiB per call at M=256, N=32768 -- window 20261124-0042, both sparse arms,
  both passes) and a fix that quietly trades allocation size for a different
  allocation is not a fix;
* flag-off behaviour, because the default must stay the path every historical
  window was measured on.

Needs a GPU; skips cleanly without one. No engine, no window.
"""
from __future__ import annotations

import math
import os

import pytest

torch = pytest.importorskip("torch")

from vllm import envs  # noqa: E402
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEV = "cuda"


def make_case(M, H, D, N, seed=0, ks=None, ke=None):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = (torch.randn(M, H, D, generator=g, device=DEV, dtype=torch.float32)
         ).to(torch.float8_e4m3fn)
    k = (torch.randn(N, D, generator=g, device=DEV, dtype=torch.float32)
         ).to(torch.float8_e4m3fn)
    scale = torch.rand(N, 1, generator=g, device=DEV, dtype=torch.float32) + 0.25
    w = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32)
    if ks is None:
        ks = torch.zeros(M, dtype=torch.int32, device=DEV)
    if ke is None:
        ke = torch.linspace(1, N, M).round().to(torch.int32).to(DEV)
    return q, (k, scale), w, ks.to(DEV), ke.to(DEV)


def reference_f64(q, kv, w, ks, ke):
    """Ground truth in float64: no bf16 rounding, no fp32 accumulation drift."""
    k_fp8, scale = kv
    kk = k_fp8.to(torch.float64)
    qq = q.to(torch.float64)
    N = kk.shape[0]
    out = torch.full((q.shape[0], N), float("-inf"), dtype=torch.float64,
                     device=q.device)
    for m in range(q.shape[0]):
        lo, hi = int(ks[m]), int(ke[m])
        if hi <= lo:
            continue
        s = (qq[m] @ kk[lo:hi].T) * scale[lo:hi].T          # [H, hi-lo]
        out[m, lo:hi] = (s.relu() * w[m].to(torch.float64)[:, None]).sum(0)
    return out


@needs_cuda
@pytest.mark.parametrize("M,N,H,D", [(8, 256, 4, 64), (16, 999, 32, 128),
                                     (64, 4096, 32, 128)])
def test_tiled_matches_float64_reference(M, N, H, D):
    args = make_case(M, H, D, N, seed=M + N)
    got = R.fp8_mqa_logits_tiled(*args)
    ref = reference_f64(*args)
    assert got.shape == ref.shape and got.dtype == torch.float32
    finite = torch.isfinite(ref)
    assert torch.isinf(got[~finite]).all(), "masked region must be -inf"
    err = (got.to(torch.float64)[finite] - ref[finite]).abs()
    denom = ref[finite].abs().clamp(min=1.0)
    # fp32 accumulation over D=128 plus 32 heads: a couple of 1e-5 is normal, an
    # order of magnitude more means the accumulation or the head loop is wrong.
    assert (err / denom).median() < 1e-4, (err / denom).median().item()
    assert (err / denom).quantile(0.999) < 5e-3, (err / denom).quantile(0.999).item()


@needs_cuda
def test_masking_edges():
    M, N, H, D = 8, 128, 4, 64
    ks = torch.tensor([0, 5, 0, 127, 64, 0, 128, 3], dtype=torch.int32)
    ke = torch.tensor([128, 5, 1, 128, 64, 0, 128, 128], dtype=torch.int32)
    args = make_case(M, H, D, N, seed=7, ks=ks, ke=ke)
    got = R.fp8_mqa_logits_tiled(*args)
    ref = R.fp8_mqa_logits_torch(*args)
    for m in range(M):
        lo, hi = int(ks[m]), int(ke[m])
        row = got[m]
        inside = row[lo:hi]
        outside = torch.cat([row[:lo], row[hi:]])
        assert torch.isinf(outside).all(), f"row {m}: outside the range leaked"
        if hi > lo:
            assert torch.isfinite(inside).all(), f"row {m}: valid range emptied"
            # Compared against float64, not against the fallback: the fallback
            # rounds every score to the bf16 grid before the relu and the head
            # weighting, which leaves it ~1e-2 off in the mean and ~0.5 off at the
            # worst entry (measured 2026-11-24). Requiring agreement with that
            # would be requiring the kernel to be wrong in the same shape.
            ex = reference_f64(*args)[m, lo:hi]
            e = (inside.to(torch.float64).cpu() - ex.cpu()).abs()
            assert e.max() < 1e-3, f"row {m} differs by {e.max().item():.2e}"
        else:
            assert torch.isinf(row).all(), f"row {m}: empty range should be all -inf"


@needs_cuda
def test_scale_may_arrive_as_a_column():
    """The docstring says callers hand scale as [N, 1]; the sparse caller passes a
    squeezed [N]. Both must work -- a silent broadcast slip here would multiply
    scores by the wrong token's scale."""
    M, N, H, D = 8, 512, 32, 128
    q, (k, scale), w, ks, ke = make_case(M, H, D, N, seed=11)
    # The logits buffer is a grow-once scratch view (see _prefill_scratch), so a
    # second call reuses the storage: clone the first result before comparing.
    a = R.fp8_mqa_logits_tiled(q, (k, scale), w, ks, ke).clone()
    b = R.fp8_mqa_logits_tiled(q, (k, scale.reshape(-1)), w, ks, ke)
    assert torch.equal(a, b)


@needs_cuda
def test_topk_selection_set_agrees_with_the_fallback():
    """The gate that matters. The fallback rounds to bf16 before the relu, so it is
    the *less* accurate of the two; selection agreement is what says the difference
    is invisible to the model."""
    M, N, H, D = 32, 8192, 32, 128
    args = make_case(M, H, D, N, seed=23)
    mine = R.fp8_mqa_logits_tiled(*args)
    ref = R.fp8_mqa_logits_torch(*args)
    exact = reference_f64(*args)
    K = 64
    ov_exact, ov_fallback = [], []
    for m in range(M):
        hi = int(args[4][m])
        if hi <= K:
            continue
        sel = set(mine[m, :hi].topk(K).indices.tolist())
        ov_exact.append(len(sel & set(exact[m, :hi].topk(K).indices.tolist())) / K)
        ov_fallback.append(len(sel & set(ref[m, :hi].topk(K).indices.tolist())) / K)
    # Measured 2026-11-24: the tiled kernel reproduces the float64 selection exactly
    # (1.000) and differs from the fallback by ~0.3% -- and the disagreement is the
    # fallback's fault. So the floor here is against float64, and the fallback
    # comparison is a tripwire: if it ever goes to 1.000 the two kernels have started
    # making the SAME rounding mistake, which would mean the bf16 pre-rounding came
    # back somewhere.
    assert sum(ov_exact) / len(ov_exact) >= 0.995, (
        f"top-k selection differs from float64: "
        f"{sum(ov_exact) / len(ov_exact):.4f}")
    assert sum(ov_fallback) / len(ov_fallback) >= 0.95

    fin = torch.isfinite(exact)
    e_mine = (mine.to(torch.float64)[fin] - exact[fin]).abs().mean()
    e_ref = (ref.to(torch.float64)[fin] - exact[fin]).abs().mean()
    # Four orders of magnitude, measured. If this ever passes with a ratio near 1,
    # the fallback got fixed upstream -- and then this kernel's numerics claim needs
    # re-reading, not deleting.
    assert e_mine * 100 < e_ref, f"tiled {e_mine} vs fallback {e_ref}: no longer distinct"


@needs_cuda
def test_memory_is_bounded_where_the_fallback_oomed():
    """M=256, N=131072 is inside the shape class that killed both sparse arms. The
    fallback needs H*M*N fp32 for scores -- 4.3 GiB here, on top of the 1 GiB it
    needed at the 32k chunk -- before it writes the 134 MB [M, N] output it was
    always supposed to return."""
    M, N, H, D = 256, 131072, 32, 128
    fallback_needs = H * M * N * 4
    assert fallback_needs >= 4 * 2**30, "shape must be the one that actually OOMed"
    args = make_case(M, H, D, N, seed=3)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = R.fp8_mqa_logits_tiled(*args)
    peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.synchronize()
    assert out.shape == (M, N) and torch.isfinite(out[0, 0])
    # output [M,N] fp32 is 134 MB; dequant scratch is ~68 MB. Anything near the
    # 4.3 GiB the fallback would have touched means the tiling regressed.
    assert peak < 600 * 2**20, f"peak {peak / 2**20:.0f} MiB, not tiled"
    del out, args
    torch.cuda.empty_cache()


@needs_cuda
def test_flag_off_still_uses_the_torch_fallback(monkeypatch):
    """Default behaviour must be the path every historical window ran on."""
    monkeypatch.setenv("VLLM_GFX906_MQA_LOGITS_TILED", "0")
    monkeypatch.setattr(envs, "VLLM_GFX906_MQA_LOGITS_TILED", False,
                        raising=False)
    called = {}
    real = R.fp8_mqa_logits_torch

    def spy(*a, **kw):
        called["hit"] = True
        return real(*a, **kw)

    monkeypatch.setattr(R, "fp8_mqa_logits_torch", spy)
    args = make_case(4, 64, 4, 64, seed=5)
    R.rocm_fp8_mqa_logits(*args)
    assert called.get("hit"), "flag off must not change the default path"


@needs_cuda
def test_flag_on_routes_to_the_tiled_kernel(monkeypatch):
    monkeypatch.setenv("VLLM_GFX906_MQA_LOGITS_TILED", "1")
    monkeypatch.setattr(envs, "VLLM_GFX906_MQA_LOGITS_TILED", True, raising=False)
    seen = {}
    real = R.fp8_mqa_logits_tiled

    def spy(*a, **kw):
        seen["hit"] = True
        return real(*a, **kw)

    monkeypatch.setattr(R, "fp8_mqa_logits_tiled", spy)
    args = make_case(4, 64, 4, 64, seed=5)
    R.rocm_fp8_mqa_logits(*args)
    assert seen.get("hit")


@needs_cuda
def test_ragged_query_rows_are_not_silently_dropped():
    """Chunked prefill hands us M that is not a multiple of BLOCK_M. Masked rows
    must come back as -inf, not as whatever the accumulator held."""
    M, N, H, D = 33, 777, 32, 128      # 33 % 32 == 1: one ragged row block
    args = make_case(M, H, D, N, seed=41)
    got = R.fp8_mqa_logits_tiled(*args)
    ref = reference_f64(*args)
    fin = torch.isfinite(ref)
    assert got[fin].shape == ref[fin].shape
    assert torch.isfinite(got[fin]).all()
    err = (got.to(torch.float64)[fin] - ref[fin]).abs()
    assert err.max() < 1.0, err.max().item()   # same order as the values
    assert (err / ref[fin].abs().clamp(min=1.0)).median() < 1e-4


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wide_dtypes_are_not_clamped_to_the_fp16_exponent_range(dtype):
    """The production call site does not necessarily hand us e4m3. Forcing every
    input through fp16 would clamp the exponent at 65504 and turn a large score into
    +inf, and on a path whose output is a top-k that is a silent wrong-answer
    machine, not a loud one. Values here are deliberately outside fp16's range."""
    M, N, H, D = 4, 64, 32, 128
    q, (k, scale), w, ks, ke = make_case(M, H, D, N, seed=31)
    qb = (q.to(dtype) * 1e6)
    kb = (k.to(dtype) * 1e6)
    got = R.fp8_mqa_logits_tiled(qb, (kb, scale), w, ks, ke)
    assert torch.isfinite(got[torch.isfinite(got)]).all()
    assert not torch.isnan(got).any(), "fp16 clamp produced NaNs"
    ex = m_exact = None
    # float64 reference on the same scaled inputs
    kk = kb.to(torch.float64); qq = qb.to(torch.float64)
    ref = torch.full((M, N), float("-inf"), dtype=torch.float64, device=qb.device)
    for i in range(M):
        lo, hi = int(ks[i]), int(ke[i])
        if hi > lo:
            s = (qq[i] @ kk[lo:hi].T) * scale[lo:hi].to(torch.float64).T
            ref[i, lo:hi] = (s.relu() * w[i].to(torch.float64)[:, None]).sum(0)
    fin = torch.isfinite(ref)
    rel = (got.to(torch.float64)[fin] - ref[fin]).abs() / ref[fin].abs().clamp(min=1.0)
    assert rel.median() < 1e-4, rel.median().item()


@needs_cuda
def test_context_sized_logits_buffer_is_reused_not_accumulated():
    """Chunked prefill calls this once per chunk with N growing by the chunk
    size. Fresh per-chunk allocation left one cached segment per distinct N in
    PyTorch's allocator (each request larger than the last, so nothing could be
    reused) -- 4.7 GiB of reserved VRAM at a 49k-token prompt, which OOMed a
    gmu 0.85 server. The logits buffer must be a grow-once scratch view.
    """
    M, H, D = 16, 4, 128
    ptrs = []
    sizes = []
    for chunk_n in (512, 1024, 2048):
        q, (k, scale), w, ks, ke = make_case(M, H, D, chunk_n, seed=chunk_n)
        out = R.fp8_mqa_logits_tiled(q, (k, scale), w, ks, ke)
        ptrs.append(out.data_ptr())
        sizes.append(out.shape)
    # Same storage reused as N grows (first call allocates it, later calls slice it).
    assert ptrs[0] == ptrs[1] == ptrs[2], ptrs
    assert sizes == [(M, 512), (M, 1024), (M, 2048)]
    # Content must still be correct after the reuse.
    torch.manual_seed(5)
    q, (k, scale), w, ks, ke = make_case(M, H, D, 2048, seed=7)
    out = R.fp8_mqa_logits_tiled(q, (k, scale), w, ks, ke)
    ref = reference_f64(q, (k, scale), w, ks, ke)
    fin = torch.isfinite(ref)
    err = (out.to(torch.float64)[fin] - ref[fin]).abs()
    assert err.max() < 1.0
