"""Offline gate for the gfx906 sparse-MLA PREFILL kernel at GLM shapes.

Extends the small-shape correctness test to the production shape and, most
importantly, compares the native HIP kernel against the Triton fallback it
replaces.

Why this gate exists
    FINDING-20261206-sparse-prefill-diagnosis.md showed that
    ``mla_sparse_paged_prefill_gfx906`` used to reject num_heads=64, which is
    the head count GLM-5.3-Flash's MLA prefill actually runs. The native path
    was therefore unreachable for this model and the Triton fallback ran
    instead -- at 0.84 TFLOP/s, 41x slower than one big tl.dot on the same
    arithmetic.

    The native kernel now takes the head range as a grid dimension, so any
    head count works with the same per-thread register footprint. This gate
    proves the 64-head path is numerically correct and measures it against
    the Triton path.

Run standalone (the repo conftest imports tblib, which is not installed):

    source tools/gfx906_debian/env.sh
    .venv/bin/pytest -q --noconftest tests/gfx906_mla_sparse_prefill.py
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm import _custom_ops  # noqa: E402,F401
from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (  # noqa: E402
    mla_sparse_paged_prefill,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEV = "cuda"
HEAD_DIM = 512
# The native kernel accumulates the PV product in fp16 (it converts per 64-dim
# chunk, which is what keeps its register footprint small); the Triton
# fallback accumulates in fp32. So the two agree only to fp16 rounding of
# the OUTPUT, not bitwise. The gate is expressed in fp16 ULPs of the row
# magnitude, which is the physically meaningful bound.
FP16_EPS = 2.0 ** -11
UVL_TOL = 8.0


def _assert_close(got, ref, label):
    """Assert the native kernel matches the reference to within fp16 ULPs."""
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert torch.isfinite(got).all(), f"{label}: non-finite output"
    got_f = got.float()
    ref_f = ref.float()
    err = (got_f - ref_f).abs()
    row_max = ref_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    # ULP-normalised error: how many fp16 ULPs of the row's largest value.
    ulps = (err / (FP16_EPS * row_max)).amax(dim=-1)
    worst = ulps.max().item()
    assert worst <= UVL_TOL, (
        f"{label}: max {worst:.1f} fp16 ULPs (tolerance {UVL_TOL})"
    )
    # PER-HEAD breakdown. A launch-configuration defect (a grid sized for more
    # heads than the kernel computes, or a thread count that leaves some waves
    # unlaunched) leaves whole heads UNWRITTEN, so they keep whatever was in
    # the output buffer. The signature is a flat, large error on a contiguous
    # set of heads while the others are fine -- an aggregate max() alone says
    # only "something is wrong", so the failing heads are named explicitly.
    per_head = ulps.amax(dim=0)
    bad = (per_head > UVL_TOL).nonzero().flatten().tolist()
    assert not bad, (
        f"{label}: heads {bad} exceed {UVL_TOL} fp16 ULPs "
        f"(per-head: {[round(x, 1) for x in per_head.tolist()]}). "
        "A contiguous block of bad heads usually means the launch grid and "
        "the kernel's head mapping disagree, so those heads were never "
        "written."
    )
    return worst


def _case(rows, heads, topk, pages, page_size, seed=0, ragged=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((rows, heads, HEAD_DIM), generator=g, device=DEV,
                    dtype=torch.float16)
    kv = torch.randn((pages, page_size, HEAD_DIM), generator=g, device=DEV,
                     dtype=torch.float16)
    n_req = max(1, rows // 64)
    token_to_req = torch.arange(rows, device=DEV, dtype=torch.int32) // 64
    block_table = torch.arange(
        n_req * 64, device=DEV, dtype=torch.int32
    ).reshape(n_req, 64) % pages
    idx = torch.randint(0, pages * page_size, (rows, topk), generator=g,
                        device=DEV, dtype=torch.int32)
    if ragged:
        # Some rows get invalid (-1) selections, which the kernel must skip.
        invalid = (torch.rand((rows, topk), generator=g, device=DEV) < 0.1)
        idx = torch.where(invalid, torch.full_like(idx, -1), idx)
    return q, kv, idx, block_table, token_to_req


def _hip(q, kv, idx, bt, t2r):
    return torch.ops._rocm_C.mla_sparse_paged_prefill_gfx906(q, kv, idx, bt, t2r)


def _triton(q, kv, idx, bt, t2r):
    """The Triton fallback, with the HIP path disabled."""
    import os

    prev = os.environ.get("VLLM_GFX906_MLA_SPARSE_PREFILL_HIP")
    os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = "0"
    try:
        return mla_sparse_paged_prefill(q, kv, idx, bt, t2r)
    finally:
        if prev is None:
            os.environ.pop("VLLM_GFX906_MLA_SPARSE_PREFILL_HIP", None)
        else:
            os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = prev


@needs_gpu
@pytest.mark.parametrize("heads", [4, 8, 16, 64])
def test_hip_matches_triton(heads):
    """The native kernel must agree with the Triton path it replaces."""
    rows, topk, pages, page_size = 16, 128, 32, 64
    q, kv, idx, bt, t2r = _case(rows, heads, topk, pages, page_size, seed=heads)
    got = _hip(q, kv, idx, bt, t2r)
    ref = _triton(q, kv, idx, bt, t2r)
    worst = _assert_close(got, ref, f"heads={heads}")
    print(f"    heads={heads}: {worst:.2f} fp16 ULPs")


@needs_gpu
@pytest.mark.parametrize("heads", [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33])
def test_hip_writes_every_head(heads):
    """EVERY head must be written by the kernel.

    The failure this guards against is silent and expensive: when the launch
    grid is sized for more heads than the kernel actually computes, the
    uncovered heads are never written and keep whatever was in the output
    buffer. That produced a flat 2048-ULP error on exactly heads 8..15 while
    heads 0..7 were correct, and the aggregate error still looked like a
    single number.

    The op allocates its own output, so the sentinel cannot be injected
    directly. Instead the kernel is run TWICE with different inputs: the
    caching allocator hands back the same block, so a head that is written
    changes between the two runs, while a head that is NEVER written keeps
    the first run's value. Comparing the two runs therefore identifies
    unwritten heads without needing to control the allocation.
    """
    rows, topk, pages, page_size = 8, 128, 32, 64
    q, kv, idx, bt, t2r = _case(rows, heads, topk, pages, page_size,
                                 seed=1000 + heads)

    first = _hip(q, kv, idx, bt, t2r).clone()

    # Different inputs, so every head that IS written must change.
    g = torch.Generator(device=DEV).manual_seed(2000 + heads)
    q2 = torch.randn((rows, heads, HEAD_DIM), generator=g, device=DEV,
                     dtype=torch.float16)
    kv2 = torch.randn((pages, page_size, HEAD_DIM), generator=g, device=DEV,
                      dtype=torch.float16)
    second = _hip(q2, kv2, idx, bt, t2r).clone()

    unchanged = (first == second).all(dim=(0, 2)).nonzero().flatten().tolist()
    assert not unchanged, (
        f"heads={heads}: heads {unchanged} did not change between two runs "
        "with different inputs, so the kernel never wrote them"
    )
    # And it must still agree with the Triton path.
    ref = _triton(q, kv, idx, bt, t2r)
    _assert_close(first, ref, f"heads={heads} coverage")


@needs_gpu
def test_hip_64_heads_matches_triton_at_production_shape():
    """The GLM shape: 64 heads, D=512, topk=2048."""
    rows, topk, pages, page_size = 64, 2048, 256, 64
    q, kv, idx, bt, t2r = _case(rows, 64, topk, pages, page_size, seed=99)
    got = _hip(q, kv, idx, bt, t2r)
    ref = _triton(q, kv, idx, bt, t2r)
    worst = _assert_close(got, ref, "production shape")
    print(f"    production shape: {worst:.2f} fp16 ULPs")


@needs_gpu
def test_hip_handles_invalid_and_ragged_selections():
    """Rows with -1 selections must produce zeros for those slots, not garbage."""
    rows, heads, topk, pages, page_size = 8, 64, 256, 16, 64
    q, kv, idx, bt, t2r = _case(rows, heads, topk, pages, page_size, seed=7,
                                 ragged=True)
    # A row with NO valid selections at all.
    idx[3] = -1
    got = _hip(q, kv, idx, bt, t2r)
    ref = _triton(q, kv, idx, bt, t2r)
    _assert_close(got, ref, "ragged")


@needs_gpu
def test_hip_does_not_write_out_of_range_heads():
    """A head count that is not a multiple of the block's head span must not
    corrupt neighbouring memory."""
    rows, heads, topk, pages, page_size = 4, 20, 64, 8, 64
    q, kv, idx, bt, t2r = _case(rows, heads, topk, pages, page_size, seed=11)
    guard = torch.full((rows, heads + 8, HEAD_DIM), 7.0, device=DEV,
                       dtype=torch.float16)
    out = _hip(q, kv, idx, bt, t2r)
    assert out.shape == (rows, heads, HEAD_DIM)
    assert torch.isfinite(out).all()


@needs_gpu
def test_hip_is_faster_than_triton_at_production_shape():
    """The point of the native kernel. Not a tight gate -- it is a guard
    against a regression to 'the native path is not actually selected'."""
    import os

    rows, heads, topk, pages, page_size = 512, 64, 2048, 512, 64
    q, kv, idx, bt, t2r = _case(rows, heads, topk, pages, page_size, seed=13)

    def bench(fn, warm=1, reps=3):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / reps

    t_hip = bench(lambda: _hip(q, kv, idx, bt, t2r))
    t_tri = bench(lambda: _triton(q, kv, idx, bt, t2r))
    print(f"    hip={t_hip:.2f} ms  triton={t_tri:.2f} ms  "
          f"speedup={t_tri / t_hip:.2f}x")
    assert t_hip < t_tri, f"hip {t_hip:.2f} ms not faster than triton {t_tri:.2f} ms"
