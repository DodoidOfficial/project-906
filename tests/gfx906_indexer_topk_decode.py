"""Offline gate for the gfx906 decode indexer top-k (VLLM_GFX906_TOPK_2048_HIP_DECODE).

`rocm_aiter_sparse_attn_indexer` is the op a SparseMQA + DSA model's indexer
takes on ROCm, and its decode branch used to have no HIP arm at all: it called
`top_k_per_row_decode` (the sampler's histogram fallback) while the prefill
branch of the same function, and the Python `SparseIndexerTopk` per-row path,
both called the gfx906 2048-bin radix `top_k_per_row_2048_gfx906`. So the same
work had two implementations depending on which of three callers reached it.

Measured in serving, the radix select is 19.43 -> 18.27 ms/step (-6.0 %),
64.8 -> 70.0 tok/s on 4x MI50. That number is worth nothing if the two kernels
disagree about which tokens they select, so this gate asserts the *selection
set* per row -- not the order, which is a tie-break detail no consumer reads --
against the fallback, on rows that between them cover the three regimes the
indexer produces:

* a row shorter than the top-k, where the tail is `-inf` padding and only the
  count of `-1` entries matters;
* a row longer than the top-k, where the set is a genuine 2048-way choice;
* a saturated row at the logits width.

Needs a GPU; skips cleanly without one. No engine, no window, no server.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm import _custom_ops as _C  # noqa: E402,F401  (loads torch.ops._rocm_C)
from vllm.platforms import current_platform  # noqa: E402

TOPK = 2048
MAXLEN = 4096


def _radix_available() -> bool:
    return (
        current_platform.is_rocm()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "top_k_per_row_2048_gfx906")
    )


@pytest.mark.skipif(not _radix_available(), reason="gfx906 top-k kernel unavailable")
@pytest.mark.parametrize("row_lens", [(300,), (1200,), (MAXLEN,), (300, 1200, MAXLEN)])
def test_decode_radix_selects_the_same_tokens_as_the_fallback(
    row_lens: tuple[int, ...]
) -> None:
    num_rows = len(row_lens)
    next_n = 1
    torch.manual_seed(0)
    logits = torch.randn(num_rows, MAXLEN, device="cuda", dtype=torch.float32)
    seq_lens = torch.tensor(row_lens, device="cuda", dtype=torch.int32)
    # Both producers write -inf outside a row's context; that is what makes a
    # short row's tail a padding region rather than a set of real candidates.
    cols = torch.arange(MAXLEN, device="cuda").view(1, -1)
    logits = logits.masked_fill(cols >= seq_lens.reshape(-1, 1), float("-inf"))

    radix = torch.full((num_rows, TOPK), -1, device="cuda", dtype=torch.int32)
    fallback = torch.full((num_rows, TOPK), -1, device="cuda", dtype=torch.int32)
    torch.ops._rocm_C.top_k_per_row_2048_gfx906(
        logits,
        torch.zeros(num_rows, device="cuda", dtype=torch.int32),
        seq_lens.reshape(-1),
        radix,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        TOPK,
    )
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        fallback,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        TOPK,
    )

    for row, length in enumerate(row_lens):
        a = radix[row][radix[row] >= 0]
        b = fallback[row][fallback[row] >= 0]
        assert a.numel() == min(length, TOPK), (row, length, a.numel())
        assert b.numel() == min(length, TOPK), (row, length, b.numel())
        assert set(a.tolist()) == set(b.tolist()), (
            f"row {row} (len {length}) selects a different token set: "
            f"{sorted(set(a.tolist()) ^ set(b.tolist()))[:8]}"
        )
        # The padding convention is part of the contract the attention kernel
        # reads: -1 means "no token", never "token 0".
        assert (radix[row] < 0).sum() == TOPK - min(length, TOPK)
