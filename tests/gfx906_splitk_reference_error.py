#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Is split-K WORSE than the shipped default, or just different?

`VLLM_GFX906_SPARSE_ATTN_SPLITS` defaults to 1. The faster route (splits=16) measured 8.38x on the
kernel and served --3.5 ms TPOT against 41.67 ms -- a real single-stream decode gain that has been
sitting unadopted for one reason: a split-K reorders an attention reduction, and the promotion rule
requires more than "it got faster". The existing gate (`gfx906_sparse_attn_splits.py`) compares
splits against splits, which proves they agree with EACH OTHER. Agreement between two implementations
of the same idea is not accuracy: two of them can be wrong together, and more importantly it cannot
answer the question the promotion turns on, which is whether the shipped default is the more accurate
of the two.

So this file brings a third opinion: an exact fp64 reference computed from the SAME gathered KV and
the SAME per-row valid counts, using the kernel's own index conversion for the physical addresses (the
address math is not under test; the reduction is). Then:

  * the shipped splits=1 must agree with the reference. If it does not, the reference model is wrong,
    and the run says so by name rather than reporting that a serving kernel has been wrong for months;
  * every split count must be no worse than splits=1 by more than a hair. If splits=16 is closer to
    exact than the default -- entirely plausible, since splitting accumulates shorter fp16 runs and
    combines in fp32 -- then the numerics objection to promoting it is not merely answered, it is
    backwards.

Prints the workload and the error table, and refuses on a workload too small to exercise a reduction:
a silent zero error on a 4-token context would look like a pass.

    .venv/bin/python -m pytest -q --noconftest tests/gfx906_splitk_reference_error.py -s
"""
from __future__ import annotations

import math
import os

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a GPU (all 8 are shared with the serving model)")


def _reference(q, compact, valid_counts, D, scale):
    """Exact fp64 attention over the same gathered KV, per-row valid counts respected.

    compact: [B*topk, 1, D] as the kernel receives it. valid_counts: [B] selected tokens per row.
    Reduction in float64 with no online-softmax rescaling: this is the definition, not an algorithm.
    """
    B, H = q.shape[0], q.shape[1]
    topk = compact.shape[0] // B
    kv = compact.view(B, topk, D).to(torch.float64)
    qf = q.to(torch.float64)
    out = torch.zeros(B, H, D, dtype=torch.float64, device=q.device)
    for b in range(B):
        n = int(valid_counts[b].item())
        if n <= 0:
            continue
        k = kv[b, :n]                                   # [n, D]
        s = (qf[b] @ k.T) * scale                       # [H, n]
        s = s - s.max(dim=-1, keepdim=True).values
        p = torch.softmax(s, dim=-1)                    # [H, n]
        out[b] = p @ k                                  # [H, D]
    return out


@needs_cuda
@pytest.mark.parametrize("topk,ctx", [(2048, 32768), (2048, 900)])
def test_splits_are_not_worse_than_the_shipped_default(topk, ctx):
    """GLM-5.3-Flash decode shape: index_topk=2048, 32k context, ragged coverage included.

    ctx < topk leaves -1 padding in the selection list, which is the case that makes a split-K
    attend to fewer tokens and still return a plausible vector, so it is tested, not skipped.
    """
    import vllm.envs as envs
    from tests.gfx906_sparse_attn_splits import _impl_with_topk
    from tests.gfx906_sparse_mla_decode import _metadata
    # Both helpers live in sparse_utils, which is where the backend imports them from -- the
    # ops.rocm_aiter_mla_sparse module has a same-named convert with a different signature, and
    # importing that one builds a reference over the wrong addresses.
    from vllm.v1.attention.backends.mla.sparse_utils import (
        flat_kv_row_view,
        triton_convert_req_index_to_global_index,
    )

    dev = torch.device("cuda")
    B, H, D = 2, 8, 128
    BLOCK = 128
    # The guard is about REDUCTION WORK, not context length: the ctx < topk case is the ragged
    # padding case and it is the most interesting row here, so a floor on ctx would have rejected
    # the very coverage case this file exists to test (it did, on its first run).
    assert topk >= 512 and ctx >= 64, "workload too small to exercise a split reduction"

    pages = max(1, (ctx + BLOCK - 1) // BLOCK)
    torch.manual_seed(11)
    kv = torch.randn(pages, BLOCK, D, dtype=torch.float16, device=dev)
    q = torch.randn(B, H, D, dtype=torch.float16, device=dev)
    bt = (torch.arange(pages, dtype=torch.int32, device=dev)
          .unsqueeze(0).expand(B, pages).contiguous())
    md = _metadata(B, topk, bt, dev)
    md.block_size = BLOCK

    # One selection, drawn before the splits loop. Reseeding per split would hand each split count a
    # different top-k set and the runs would disagree for reasons that have nothing to do with the
    # kernel -- the exact trap this file's predecessor documented.
    sel = []
    for b in range(B):
        n = min(ctx, topk) if b == 0 else max(1, min(ctx, topk) // 2)
        idx = torch.randperm(ctx, device=dev)[:n].to(torch.int32)
        row = torch.full((topk,), -1, dtype=torch.int32, device=dev)
        row[:n] = idx
        sel.append(row)
    sel = torch.stack(sel)

    kv_rows, stride_rows = flat_kv_row_view(kv, BLOCK)
    phys, valid = triton_convert_req_index_to_global_index(
        md.req_id_per_token[:B], md.block_table, sel,
        BLOCK_SIZE=BLOCK, BLOCK_STRIDE_ROWS=stride_rows,
        NUM_TOPK_TOKENS=topk, return_valid_counts=True)
    idx = phys.long().clamp_(0, kv_rows.shape[0] - 1)
    compact = kv_rows.index_select(0, idx.reshape(-1)).view(B * topk, 1, D).to(torch.float16)
    scale = 1.0 / math.sqrt(D)
    ref = _reference(q, compact, valid, D, scale)

    print(f"\n[splitk-witness] B={B} H={H} D={D} topk={topk} ctx={ctx} pages={pages} "
          f"valid={[int(x) for x in valid.tolist()]} reference=float64 exact")

    errs = {}
    for splits in ("1", "2", "4", "8", "16", "32"):
        impl = _impl_with_topk(topk, dev, D, H)
        impl.topk_indices_buffer[:B] = sel
        envs.VLLM_GFX906_SPARSE_ATTN_SPLITS = splits
        try:
            o, _lse = impl.forward_mqa(q, kv, md, None)
        finally:
            envs.VLLM_GFX906_SPARSE_ATTN_SPLITS = "1"
        d = (o.to(torch.float64) - ref).abs()
        denom = ref.abs().clamp_min(1e-6)
        errs[splits] = (float(d.max()), float(d.mean()))
        # max_rel is printed for shape only and is NOT a verdict: it is taken over elements whose
        # reference value is ~0 (denominator clamped), where fp16 output precision makes any ratio
        # meaningless. It ranged 0.18-0.33 across split counts that produce IDENTICAL max_abs.
        print(f"  splits={splits:>2s}  max_abs={float(d.max()):.3e}  mean_abs={float(d.mean()):.3e}  "
              f"(max_rel on near-zero elements: {float((d / denom).max()):.2f} -- not a verdict)")

    base_abs, base_mean = errs["1"]
    if base_abs > 1e-2:
        pytest.fail(f"REFERENCE MISMATCH: the shipped splits=1 path disagrees with the fp64 reference "
                    f"by {base_abs:.3e}. Either this file's model of the semantics is wrong or a "
                    "long-serving default is wrong; either way the split comparison below is "
                    "meaningless and must not be read as a numerics verdict.")

    worse = []
    for s in ("2", "4", "8", "16", "32"):
        a, _m = errs[s]
        # 'no worse by more than a hair': twice the default's absolute error, or its error plus the
        # fp16 output quantum, whichever is looser. Tighter than this and the gate rejects on noise.
        bound = max(2.0 * base_abs, base_abs + 2e-3)
        if a > bound:
            worse.append(f"splits={s} max_abs={a:.3e} > bound {bound:.3e}")
    assert not worse, "split-K is materially less accurate than the shipped default: " + "; ".join(worse)
    better_max = [s for s in ("2", "4", "8", "16", "32") if errs[s][0] < base_abs]
    better_mean = [s for s in ("2", "4", "8", "16", "32") if errs[s][1] < base_mean]
    print(f"[splitk-witness] PASS -- default max_abs={base_abs:.3e} mean_abs={base_mean:.3e}; "
          f"better on max: {better_max or 'none'}; better on mean: {better_mean or 'none'}")
    print("  reading: identical worst-case error means the reordered reduction costs nothing in "
          "accuracy; 'better on mean' is the expected shape of correct, since split-K accumulates "
          "shorter fp16 runs and combines partials in fp32.")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "--noconftest", "-s"]))
