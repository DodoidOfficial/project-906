# SPDX-License-Identifier: Apache-2.0
"""Offline correctness harness for gfx906 sparse-MLA decode (one GPU, no server).

`Gfx906MLASparseImpl.forward_mqa` is the decode path a GLM-5.3-Flash sparse serve
runs once per layer per step. Before this file its entire verification record was
"a TP8 server booted once and emitted text", which cannot distinguish *correct*
from *plausible* -- the distinction that matters when a wrong gather produces
fluent nonsense.

Everything here runs on one GPU in seconds with synthetic tensors: no engine, no
distributed init, no window, no downtime for the caller's server.

The function under test is the real production one. The impl is built with
``object.__new__`` and given exactly the three attributes ``forward_mqa`` reads
(``topk_indices_buffer``, ``kv_lora_rank``, ``scale``); stubbing a whole
``VllmConfig`` would tie this file to builder internals it does not exercise, and
the body of ``forward_mqa`` is fully covered either way.

The harness is itself mutation-tested against the production file: ignoring
`req_id_per_token`, attending the top-k padding, assuming `block_size` instead of
the cache's real page stride, and dropping the within-page offset each fail 4, 8, 1
and 9 of these tests respectively (the surviving one under the last mutation is the
direct-conversion test, which does not go through `forward_mqa`). Run that check
again if these tests ever look suspiciously quiet.

Limits, so nobody over-reads a green run: synthetic weights, single GPU, decode only
(`forward_mha`, the sparse *prefill* path, is not covered), no tensor parallelism and
no real checkpoint. It proves the gather/mapping/masking machinery; it does not prove
the indexer selects good tokens or that sparse matches dense on real weights -- that
is the served numerics comparison.

Reference model, independent of the code under test: expected rows are derived by
this file from the logical ids and the block table (``kv[block_id, offset]``, i.e.
indexing the paged tensor directly -- never through the conversion kernel or
``flat_kv_row_view``), then exact fp64 attention with natural-log lse
(``e_max + log(e_sum)``, matching the Triton kernel).
"""

import math
from types import SimpleNamespace

import pytest
import torch

BLOCK = 128  # production kernel block size for this backend
D = 64  # kv_lora_rank; qk_rope_head_dim == 0, so this is also the head dim
H = 4
# Smallest legal top-k: `triton_convert_req_index_to_global_index` tiles columns at
# BLOCK_N=128 and asserts NUM_TOPK_TOKENS % BLOCK_N == 0. Production is 2048.
TOPK = 128
TOL = dict(atol=2e-2, rtol=2e-2)  # fp16 in, fp32 accumulate

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton decode kernels need a GPU"
)


def _impl(topk_tokens: int, device) -> object:
    """A real Gfx906MLASparseImpl carrying only what forward_mqa reads."""
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import Gfx906MLASparseImpl

    impl = object.__new__(Gfx906MLASparseImpl)
    impl.kv_lora_rank = D
    impl.scale = 1.0 / math.sqrt(D)
    impl.topk_indices_buffer = torch.zeros(
        (32, topk_tokens), dtype=torch.int32, device=device
    )
    return impl


def _metadata(B, topk_tokens, block_table, device):
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
        SparseMLACommonMetadata,
    )

    return SparseMLACommonMetadata(
        num_actual_tokens=B,
        num_reqs=B,
        max_query_len=1,
        max_seq_len=topk_tokens,
        slot_mapping=torch.zeros(B, dtype=torch.int64, device=device),
        query_start_loc=torch.arange(B + 1, dtype=torch.int32, device=device),
        block_table=block_table,
        req_id_per_token=torch.arange(B, dtype=torch.int32, device=device),
        seq_lens=torch.full((B,), topk_tokens, dtype=torch.int32, device=device),
        block_size=BLOCK,
        topk_tokens=topk_tokens,
        num_decodes=B,
        num_prefills=0,
        num_decode_tokens=B,
    )


def _set_topk(impl, sel):
    """Write logical selections (padded to topk with -1) into the persistent buffer."""
    topk = impl.topk_indices_buffer.shape[1]
    rows = []
    for s in sel:
        s = list(s) + [-1] * (topk - len(s))
        assert len(s) == topk, f"selection {len(s)} exceeds topk {topk}"
        rows.append(s)
    impl.topk_indices_buffer[: len(sel)].copy_(
        torch.tensor(rows, dtype=torch.int32, device=impl.topk_indices_buffer.device)
    )


def _expected_paged(block_table_row, logical):
    """Logical token id -> (block_id, offset) in the paged tensor, or None if invalid.

    Invalid means -1 (indexer padding) or a block index past this request's table,
    which is the second case `triton_convert_req_index_to_global_index` guards.
    """
    block_table_row = (
        block_table_row.tolist()
        if torch.is_tensor(block_table_row)
        else list(block_table_row)
    )
    out = []
    n = len(block_table_row)
    for t in logical:
        t = int(t)
        if t < 0:
            out.append(None)
            continue
        blk = t // BLOCK
        if blk >= n:
            out.append(None)
            continue
        out.append((int(block_table_row[blk]), t % BLOCK))
    return out


def _reference(q_row, kv, positions):
    """Exact fp64 attention over the selected rows. positions: [(blk, off) | None]."""
    keep = [p for p in positions if p is not None]
    if not keep:
        return torch.zeros(H, D, dtype=torch.float64), torch.full((H,), -torch.inf)
    idx_b = torch.tensor([p[0] for p in keep], device=kv.device)
    idx_o = torch.tensor([p[1] for p in keep], device=kv.device)
    k = kv[idx_b, idx_o].to(torch.float64)  # [n, D]
    q = q_row.to(torch.float64)  # [H, D]
    scores = q @ k.transpose(0, 1) / math.sqrt(D)
    lse = torch.logsumexp(scores, dim=-1)
    p = torch.softmax(scores, dim=-1)
    return p @ k[:, :D], lse


def _assert_matches(impl, md, q, kv, sel, tables, label):
    o, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())
    worst = 0.0
    for b in range(q.shape[0]):
        exp, _ = _reference(q[b].double(), kv, _expected_paged(tables[b], sel[b]))
        got = o[b].double()
        worst = max(worst, (got - exp).abs().max().item())
        torch.testing.assert_close(got.float(), exp.float(), **TOL)
    assert worst < 0.2, f"{label}: worst row error {worst}"
    return worst


def _kv_with_poison_rows(device, num_blocks, poison_rows, value=200.0):
    """Cache whose first rows hold a large sentinel: if an invalid entry is ever
    attended instead of skipped, the output collapses and every assertion below
    fails loudly rather than drifting."""
    kv = torch.randn(num_blocks, BLOCK, D, dtype=torch.float16, device=device)
    for blk, off in poison_rows:
        kv[blk, off] = value
    return kv


@needs_cuda
def test_attends_exactly_the_selected_rows_with_permuted_blocks():
    """The mapping that matters: logical id -> block_table[id // BLOCK] page, offset
    id % BLOCK. Block tables are permuted and differ per request, so a mapping that
    assumed contiguity or a shared table cannot pass."""
    dev = torch.device("cuda")
    sel = [
        [3, 130, 260, 4, 7, 129, 2, 128],
        [5, 6, 7, 0, 1, 2, 3, 4],
    ]
    tables = [[5, 0, 3, 9], [1, 7, 2, 8]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(2, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(2, H, D, dtype=torch.float16, device=dev)
    _assert_matches(impl, md, q, kv, sel, tables, "basic-selection")


@needs_cuda
def test_block_boundary_indices_map_to_the_right_pages():
    """Ids at and around page boundaries (127/128, 255/256, 383/384) -- the
    off-by-one class of bug in `id // BLOCK` / `id % BLOCK`, and the case a decode
    chain walks into within ~40 steps at 3 tokens/step."""
    dev = torch.device("cuda")
    sel = [[127, 128, 255, 256, 383, 0, 384, 126]]
    tables = [[7, 2, 11, 4]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(1, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)
    _assert_matches(impl, md, q, kv, sel, tables, "boundary")


@needs_cuda
def test_trailing_padding_is_skipped_and_cannot_leak():
    """Short sequences produce topk lists padded with -1. forward_mqa clamps invalid
    entries to a real row (`physical_topk.clamp_(0, rows-1)`) and relies on
    `valid_counts` to exclude them, so the clamped row must not be attended.
    Physical row (0,0) holds a large sentinel to make any leak unmistakable."""
    dev = torch.device("cuda")
    sel = [[7, 130, 260], [3, 4]]  # padded to 8 with -1 by _set_topk
    tables = [[6, 1, 9, 2], [3, 8, 0, 5]]
    kv = _kv_with_poison_rows(dev, 12, [(0, 0), (0, 1)])
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(2, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(2, H, D, dtype=torch.float16, device=dev)
    _assert_matches(impl, md, q, kv, sel, tables, "trailing-padding")


@needs_cuda
def test_logical_id_past_the_block_table_is_treated_as_invalid():
    """The conversion's second guard: a derived block id outside the request's table
    becomes -1 and must be dropped, not wrapped or read out of bounds."""
    dev = torch.device("cuda")
    sel = [[3, 4, 900, 500], [1, 2, 3, 4]]  # 900 -> block 7, 500 -> block 3 (width 2)
    tables = [[6, 1], [3, 8]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(2, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(2, H, D, dtype=torch.float16, device=dev)
    _assert_matches(impl, md, q, kv, sel, tables, "out-of-range")


@needs_cuda
def test_padding_position_is_irrelevant_because_valid_rows_are_compacted():
    """`forward_mqa` reads the first `valid_counts[b]` gathered rows, so it is only
    correct if valid entries occupy a contiguous prefix. They do: the conversion
    kernel's COMPACT_TO_FRONT is tied to `return_valid_counts`, which forward_mqa
    passes (sparse_utils.py:586), so a -1 in the MIDDLE of a top-k list is squeezed
    out exactly like trailing padding.

    Worth pinning because the indexer's contract is only "the set is these tokens";
    where it puts the padding is an implementation detail that this decode path
    would otherwise silently depend on.
    """
    dev = torch.device("cuda")
    dense = [3, 130, 260]
    gapped = [3, -1, 130, -1, 260]
    tables = [[6, 1, 9, 2]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)
    outs = []
    for sel in (dense, gapped):
        impl = _impl(TOPK, dev)
        _set_topk(impl, [sel])
        md = _metadata(1, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
        o, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())
        exp, _ = _reference(q[0].double(), kv, _expected_paged(tables[0], sel))
        torch.testing.assert_close(o[0].double().float(), exp.float(), **TOL)
        outs.append(o[0])
    torch.testing.assert_close(
        outs[0].double().float(), outs[1].double().float(), **TOL
    )


@needs_cuda
def test_that_compaction_is_tied_to_requesting_valid_counts():
    """The other half of the property above, and the sharp edge.

    Ask the same conversion WITHOUT `return_valid_counts` and it no longer compacts:
    the gap stays in place. So "compacts" and "tells me how many are valid" are one
    switch, and any caller that reads a `valid_counts`-length prefix must request
    both -- a caller that got these separately would attend a clamped sentinel row
    and drop a real selection, silently.
    """
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    dev = torch.device("cuda")
    sel = [3, -1, 130, -1, 260] + [-1] * (TOPK - 5)
    topk = torch.tensor([sel], dtype=torch.int32, device=dev)
    bt = torch.tensor([[6, 1, 9, 2]], dtype=torch.int32, device=dev)
    req = torch.zeros(1, dtype=torch.int32, device=dev)
    kw = dict(BLOCK_SIZE=BLOCK, BLOCK_STRIDE_ROWS=BLOCK, NUM_TOPK_TOKENS=TOPK)

    phys, counts = triton_convert_req_index_to_global_index(
        req, bt, topk, return_valid_counts=True, **kw
    )
    got = phys[0][: int(counts[0])].tolist()
    assert -1 not in got, f"compaction off: {got}"
    assert len(got) == 3

    phys_raw = triton_convert_req_index_to_global_index(req, bt, topk, **kw)
    assert phys_raw[0, 1].item() == -1, "kernel now compacts unconditionally"


@needs_cuda
def test_lse_is_natural_log_logsumexp_of_the_selected_scores():
    """The lse convention (`e_max + log(e_sum)`) is what a future flash-style or
    split-K path has to reproduce; pin it while it is cheap."""
    dev = torch.device("cuda")
    sel = [[3, 130, 260, 4, 7, 129, 2, 128]]
    tables = [[5, 0, 3, 9]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(1, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)
    _, lse = impl.forward_mqa(q, kv, md, SimpleNamespace())
    _, exp_lse = _reference(q[0].double(), kv, _expected_paged(tables[0], sel[0]))
    torch.testing.assert_close(lse[0].double().float(), exp_lse.float(), **TOL)


@needs_cuda
def test_batch_padding_rows_do_not_change_a_real_request():
    """CUDA graphs run padded batch sizes, so a padded slot must not perturb a real
    row. Row 0 here is a garbage request; row 1 is the one measured in isolation."""
    dev = torch.device("cuda")
    sel = [[3, 130, 260, 4]]
    tables = [[5, 0, 3, 9]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)

    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(1, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    solo, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())

    # Same request as row 1, with a padded row 0 whose table points elsewhere and
    # whose topk is all padding.
    impl2 = _impl(TOPK, dev)
    padded_rows = [[-1] * TOPK, sel[0] + [-1] * (TOPK - len(sel[0]))]
    impl2.topk_indices_buffer[:2].copy_(
        torch.tensor(padded_rows, dtype=torch.int32, device=dev)
    )
    bt = torch.tensor([[1, 2, 3, 4], [5, 0, 3, 9]], dtype=torch.int32, device=dev)
    md2 = _metadata(2, TOPK, bt, dev)
    q2 = torch.cat([torch.randn_like(q), q], dim=0)
    padded, _ = impl2.forward_mqa(q2, kv, md2, SimpleNamespace())
    torch.testing.assert_close(
        padded[1].double().float(), solo[0].double().float(), **TOL
    )


@needs_cuda
def test_in_place_buffer_writes_are_seen_by_the_next_call():
    """The behavioural proof behind the no-op `update_draft_decode_metadata` in
    eef9a06ea5. Inside a captured draft-decode graph nothing rebuilds metadata: the
    indexer rewrites `topk_indices_buffer` and the block-table buffer is extended in
    place, and the next replay must attend the NEW set. If forward_mqa ever snapshots
    or copies these buffers, this fails -- and the fused draft loop would be reading
    stale KV silently."""
    dev = torch.device("cuda")
    sel_a = [[3, 130, 260, 4]]
    tables = [[5, 0, 3, 9]]
    kv = torch.randn(12, BLOCK, D, dtype=torch.float16, device=dev)
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel_a)
    bt = torch.tensor(tables, dtype=torch.int32, device=dev)
    md = _metadata(1, TOPK, bt, dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)
    o_a, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())

    # 1. indexer picks different tokens: write through the SAME buffer object.
    buf_before = impl.topk_indices_buffer
    new_sel = [9, 8, 7, 100] + [-1] * (TOPK - 4)
    buf_before[:1].copy_(torch.tensor([new_sel], dtype=torch.int32, device=dev))
    assert impl.topk_indices_buffer is buf_before
    o_b, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())
    exp_b, _ = _reference(q[0].double(), kv, _expected_paged(tables[0], new_sel))
    torch.testing.assert_close(o_b[0].double().float(), exp_b.float(), **TOL)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(o_b[0].double().float(), o_a[0].double().float(), **TOL)

    # 2. block-table extension mid-chain: allocate a new page and point a logical id
    #    at it, writing into the block_table tensor metadata already references.
    bt[0, 3] = 10
    sel_c = [3, 130, 260, 400] + [-1] * (TOPK - 4)  # 400 -> block 3, now page 10
    impl.topk_indices_buffer[:1].copy_(
        torch.tensor([sel_c], dtype=torch.int32, device=dev)
    )
    o_c, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())
    exp_c, _ = _reference(q[0].double(), kv, _expected_paged(bt[0].tolist(), sel_c))
    torch.testing.assert_close(o_c[0].double().float(), exp_c.float(), **TOL)


@needs_cuda
def test_interleaved_pages_from_other_layers_are_never_read():
    """`flat_kv_row_view` addresses blocks by stride, so when other layers' pages sit
    between this cache's blocks, the mapping is block_id * stride + offset. Fill the
    interposed rows with a sentinel: reading one changes every output."""
    dev = torch.device("cuda")
    num_blocks, stride_pages = 12, 3
    # Build the strided view on-device: moving a non-contiguous slice across devices
    # would silently re-pack it contiguous and defeat the whole point of the test.
    big = torch.randn(num_blocks, BLOCK * stride_pages, D, dtype=torch.float16, device=dev)
    big[:, BLOCK:, :] = 300.0  # other layers' pages
    kv = big[:, :BLOCK, :]  # stride(0) == stride_pages * BLOCK rows
    sel = [[1, 130, 260, 5]]
    tables = [[2, 0, 7, 5]]
    impl = _impl(TOPK, dev)
    _set_topk(impl, sel)
    md = _metadata(1, TOPK, torch.tensor(tables, dtype=torch.int32, device=dev), dev)
    q = torch.randn(1, H, D, dtype=torch.float16, device=dev)

    o, _ = impl.forward_mqa(q, kv, md, SimpleNamespace())
    exp, _ = _reference(q[0].double(), kv, _expected_paged(tables[0], sel[0]))
    err = (o[0].double().float() - exp.float()).abs().max().item()
    assert torch.isfinite(o).all(), "non-finite output: strided rows were indexed"
    assert err < 0.05, f"interleaved rows leaked (max err {err})"
