# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Split-K selection for the gfx906 sparse MLA decode attention, and its numerics.

Why this needs a gate of its own: `forward_mqa` ran `num_kv_splits = 1` forever, and the
measured cost of that is 2016 us vs 776 us per sparse layer at the GLM-5.3-Flash decode
shape (docs/gfx906/FINDINGS-sparse-decode-step-attribution.md). A change that reorders an
attention reduction is exactly the kind of change that must not be validated by "it got
faster", and the selection rule must not silently produce a silly answer when the shape or
the device is unlike the one it was tuned on.

Two halves:

1. `sparse_attn_kv_splits` as a pure function -- every branch, including the ones that must
   degrade to 1 (unknown CU count, tiny topk, batch already filling the machine, garbage in
   the env var). These run without a GPU, so they gate anywhere.
2. End-to-end through `forward_mqa` with splits forced: the answer must agree with the
   single-split answer to fp16 accumulation tolerance, including the padded/-1 case, because
   a split-K that mishandles partial coverage silently attends to fewer tokens and still
   returns a plausible-looking vector.

Bit-exactness is deliberately NOT the criterion: split-K reduces partials in a different
order, so ~1e-4 divergence at fp16 output precision is the expected shape of correct.

Run: .venv/bin/python -m pytest -q --noconftest tests/gfx906_sparse_attn_splits.py
"""
from __future__ import annotations

import math

import pytest
import torch

from vllm.v1.attention.backends.mla.gfx906_mla_sparse import sparse_attn_kv_splits

# The measured shape: 3 decode rows (target + 2 MTP) x 64 heads on a 60-CU MI50.
ROWS_HEADS = 3 * 64
CU = 60
TOPK = 2048


def test_default_is_the_historical_single_split():
    """Renamed in place: the default moved 1 -> auto after window 20261126-1719 won a PAIRED served
    A/B (-4.5% TPOT, accept_len inside +/-2%, witnesses non-empty), so "stays off until it wins a
    served A/B" is now satisfied and the old assertion would be asserting the superseded policy.
    What is preserved is the property that mattered: an unconfigured box must not do anything
    surprising. `auto` is a rule, not a constant -- it picks the measured split for a known device
    and degrades to 1 when the CU count is unknown."""
    import os
    import vllm.envs as envs
    os.environ.pop("VLLM_GFX906_SPARSE_ATTN_SPLITS", None)
    envs.__dict__.pop("VLLM_GFX906_SPARSE_ATTN_SPLITS", None)
    assert envs.VLLM_GFX906_SPARSE_ATTN_SPLITS == "auto"
    # Known device: the rule splits rather than serialising.
    assert sparse_attn_kv_splits(ROWS_HEADS, TOPK, CU) > 1
    # Unknown device: degrade to the historical behaviour, do not guess.
    assert sparse_attn_kv_splits(ROWS_HEADS, TOPK, 0) == 1


def test_auto_picks_the_real_per_rank_shape_optimum():
    """The shape that actually serves: 3 decode rows (target + 2 MTP) x 64/TP8 = 8 heads
    = 24 programs. Measured sweep at topk=2048, D=512: splits 1/2/4/8/16/32/64 ->
    1890 / 951 / 507 / 368 / 226 / 266 / 304 us, so 16 is optimal (8.38x) and 32 is
    already past the knee. This is the case that matters, and it is the case the 256-token
    floor used to fail by capping the answer at 8 (1.7x slower than necessary)."""
    assert sparse_attn_kv_splits(3 * 8, TOPK, CU, override="auto") == 16
    # and it must NOT choose 32: measured slower, and the cap enforces it
    assert sparse_attn_kv_splits(3 * 8, TOPK, CU, override="32") == 16


def test_auto_picks_the_measured_knee_on_the_measured_shape():
    # 12 programs per CU = 720 targets; 192 exist -> want 3.75 -> ceil pow2 = 4.
    assert sparse_attn_kv_splits(ROWS_HEADS, TOPK, CU, override="auto") == 4


def test_auto_backs_off_when_the_grid_already_fills_the_machine():
    assert sparse_attn_kv_splits(1024, TOPK, CU, override="auto") == 1
    assert sparse_attn_kv_splits(720, TOPK, CU, override="auto") == 1


def test_auto_never_splits_below_useful_work():
    # 128 topk tokens is one partial's worth of work: splitting it is pure overhead.
    assert sparse_attn_kv_splits(ROWS_HEADS, 128, CU, override="auto") == 1
    # 512 tokens allows at most 4 partials of 128, and the rule must respect that ceiling
    # even when the program-count target would ask for more.
    assert sparse_attn_kv_splits(ROWS_HEADS, 512, CU, override="auto") == 4
    assert sparse_attn_kv_splits(24, 512, CU, override="auto") == 4


def test_unknown_device_degrades_to_one_instead_of_raising():
    # A missing CU count must cost performance at most, never a serve.
    assert sparse_attn_kv_splits(ROWS_HEADS, TOPK, 0, override="auto") == 1
    assert sparse_attn_kv_splits(0, TOPK, CU, override="auto") == 1
    assert sparse_attn_kv_splits(ROWS_HEADS, 0, CU, override="auto") == 1


@pytest.mark.parametrize("raw,want", [("4", 4), ("1", 1), ("99", 16), ("0", 4),
                                      ("auto", 4), ("", 1), ("nonsense", 1)])
def test_explicit_override_is_honoured_or_declined(raw, want):
    # "0" is accepted as a synonym for auto (it is the historical "off" spelling on this
    # box); garbage must warn and fall back to 1 rather than raise inside a forward.
    assert sparse_attn_kv_splits(ROWS_HEADS, TOPK, CU, override=raw) == want


def test_splits_fall_as_the_grid_fills_up():
    # Anti-monotone by construction: more row-head programs means less need to split, and
    # once the grid fills the machine the answer is 1 and stays 1.
    got = [sparse_attn_kv_splits(n, TOPK, CU, override="auto")
           for n in (60, 120, 240, 480, 960, 1920)]
    assert got == sorted(got, reverse=True), got
    assert got[-1] == 1 and got[0] > 1, got
    # And never zero: a zero split count would launch nothing and return zeros.
    assert all(g >= 1 for g in got), got


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="attention kernel needs a GPU")


def _impl_with_topk(topk_tokens, device, D=64, H=4):
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import Gfx906MLASparseImpl

    impl = object.__new__(Gfx906MLASparseImpl)
    impl.kv_lora_rank = D
    impl.scale = 1.0 / math.sqrt(D)
    impl.topk_indices_buffer = torch.zeros((8, topk_tokens), dtype=torch.int32,
                                           device=device)
    impl._split_logged = True  # keep the test log readable
    return impl


@needs_cuda
@pytest.mark.parametrize("topk_tokens,ctx", [(512, 512), (512, 300)])
def test_split_output_matches_single_split_on_identical_inputs(topk_tokens, ctx):
    """Ragged coverage included: ctx < topk leaves -1 padding in the selection list."""
    import vllm.envs as envs
    from tests.gfx906_sparse_mla_decode import _metadata  # the real metadata builder

    dev = torch.device("cuda")
    D, H, B = 64, 4, 2
    BLOCK = 128
    pages = max(1, (ctx + BLOCK - 1) // BLOCK)
    torch.manual_seed(7)
    kv = torch.randn(pages, BLOCK, D, dtype=torch.float16, device=dev)
    q = torch.randn(B, H, D, dtype=torch.float16, device=dev)
    # Every request maps the SAME pages, and the table must have `pages` columns per row.
    # An earlier version here did arange(pages).view(B, -1), which instead dealt the pages
    # out BETWEEN the rows -- each row then pointed at only pages/B of them while claiming
    # `ctx` logical tokens, so the index conversion produced global ids belonging to the
    # other row. That looked like a split-K numerics failure (max diff 0.37) and was a test
    # bug. Sharing pages across rows is fine for a numerics probe; it is not realistic
    # serving, and if this test ever diverges again, check the table before the kernel.
    bt = (torch.arange(pages, dtype=torch.int32, device=dev)
          .unsqueeze(0).expand(B, pages).contiguous())
    md = _metadata(B, topk_tokens, bt, dev)
    md.block_size = BLOCK

    # The selection is drawn ONCE, outside the splits loop. Seeding once and then calling
    # randperm inside the loop hands each split count a DIFFERENT set of top-k tokens, and
    # the two runs then disagree by ~0.4 for a perfectly correct kernel -- which is exactly
    # what this test did before, and it read as "split-K is numerically wrong". A
    # numerics test must hold every input fixed except the thing under test, including the
    # random ones.
    sel = []
    for b in range(B):
        n = min(ctx, topk_tokens) if b == 0 else max(1, min(ctx, topk_tokens) // 2)
        idx = torch.randperm(ctx, device=dev)[:n].to(torch.int32)
        row = torch.full((topk_tokens,), -1, dtype=torch.int32, device=dev)
        row[:n] = idx
        sel.append(row)
    sel = torch.stack(sel)

    outs = {}
    for splits in ("1", "4"):
        impl = _impl_with_topk(topk_tokens, dev, D, H)
        impl.topk_indices_buffer[:B] = sel
        envs.VLLM_GFX906_SPARSE_ATTN_SPLITS = splits
        try:
            o, lse = impl.forward_mqa(q, kv, md, None)
        finally:
            envs.VLLM_GFX906_SPARSE_ATTN_SPLITS = "1"
        outs[splits] = (o.clone(), lse.clone())
        assert torch.isfinite(o.float()).all(), f"non-finite output at splits={splits}"

    a, b = outs["1"][0].float(), outs["4"][0].float()
    # fp16 in, fp32 accumulate, different reduction order: ~1e-4 is correct, ~1e-1 is a
    # kernel that attends to a different set of tokens than it was told to.
    assert (a - b).abs().max().item() < 2e-2, (a - b).abs().max().item()
    assert (a - b).abs().max().item() < 5e-3, (
        f"diff above accumulation noise: {(a - b).abs().max().item()}")
    la, lb = outs["1"][1].float(), outs["4"][1].float()
    finmask = torch.isfinite(la)
    assert bool((finmask == torch.isfinite(lb)).all())
    if finmask.any():
        assert (la[finmask] - lb[finmask]).abs().max().item() < 5e-2
