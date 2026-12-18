# SPDX-License-Identifier: Apache-2.0
"""gfx906 (CDNA1, no AITER) sparse-MLA decode for GLM-5.3-Flash.

Route (b) from docs/gfx906/plan-glm5-dsa-gfx906.md: the sparse-MLA *decode*
gathers the indexer's top-k pool-K rows into a compact buffer and runs the
already-working Triton MLA decode kernel (``decode_attention_fwd``) over that
compact set -- no new attention kernel. Prefill falls back to dense MLA
(``_sparse_mla_force_dense_mha``), which is correct but O(n^2); a Triton masked
prefill is a later optimization.

Opt-in: selected only when ``VLLM_GLM5NEXT_DENSE_MLA`` is off and
``VLLM_GLM5NEXT_DSA_FORCE=1`` (see platforms/rocm.py::_get_backend_priorities).
"""
import functools
import math
import os
from typing import Any

import torch

from vllm import envs
from vllm import gfx906_ablate as _ablate
from vllm import gfx906_step_timer
from vllm.distributed import get_dcp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

logger = init_logger(__name__)


@functools.lru_cache(maxsize=8)
def _cu_count(device: int) -> int:
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception as exc:  # a missing CU count must not break a serve
        logger.warning("gfx906 sparse attention: cannot read multiProcessorCount (%s); "
                       "using split=1", exc)
        return 0


def _selection_signature(row: torch.Tensor) -> tuple[int, int, int, int, int, str]:
    """Return a canonical signature for cross-TP selection comparison."""
    import hashlib

    x = row.to(torch.int64)
    x = x[x >= 0].sort().values.to(torch.int32).contiguous()
    if x.numel() == 0:
        return (0, 0, 0, 0, 0, "0" * 16)
    digest = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()[:16]
    return (
        int(x.numel()), int(x.min().item()), int(x.max().item()),
        int(x.sum().item()), int((x.to(torch.int64) ** 2).sum().item()), digest,
    )


def sparse_attn_kv_splits(rows_heads: int, topk: int, cu_count: int,
                          override: str | None = None) -> int:
    """How many split-K partials the sparse MLA decode attention should use.

    `forward_mqa` used to hardcode `num_kv_splits = 1`, which means one program per
    (decode row, head) and each program serially walking all `index_topk` gathered
    tokens. At the REAL per-TP-rank decode shape (3 rows with MTP, 64/8 = 8 heads per
    rank = 24 programs on a 60-CU MI50) it costs 1890 us per sparse layer at 3 GB/s, and
    the sweep over splits is: 2 -> 1.99x, 4 -> 3.73x, 8 -> 5.14x, 16 -> 225.5 us = 8.38x,
    32 -> 7.11x, 64 -> 6.21x. So 16 is the optimum and this is a parallelism failure, not
    a bandwidth limit.

    An earlier version of this comment claimed 2.6x with the knee at 4. That was measured
    at H=64 -- the full head count, i.e. 192 programs -- on a TP8 serve where each rank
    holds 8 heads. Wrong shape, and it understated the win by more than 3x while also
    putting the knee in the wrong place. Shape assumptions are load-bearing in both
    directions.

    The rule encodes the measured knee (~12 programs per CU) rather than a constant, so
    it behaves sensibly when the batch or the head count changes instead of assuming the
    shape it was tuned on. Splitting below 256 tokens per partial is pointless work, and
    the result is clamped to a power of two in [1, 16].

    Kept a pure function of its arguments so the selection is unit-testable without a
    GPU, and `override` exists so the test can drive every branch.
    """
    raw = envs.VLLM_GFX906_SPARSE_ATTN_SPLITS if override is None else override
    raw = (raw or "1").strip()
    if raw not in ("auto", "0", ""):
        try:
            forced = int(raw)
        except ValueError:
            logger.warning("gfx906 sparse attention: ignoring "
                           "VLLM_GFX906_SPARSE_ATTN_SPLITS=%r (expected 'auto' or an "
                           "integer); using split=1", raw)
            return 1
        return max(1, min(16, forced))
    if rows_heads <= 0 or cu_count <= 0 or topk <= 0:
        return 1
    target = 12 * cu_count
    if rows_heads >= target:
        return 1
    want = target / rows_heads
    splits = 1 if want < 1.5 else (1 << math.ceil(math.log2(want)))
    # Never split below 128 tokens per partial. This cap was 256 when this rule was
    # written, and it silently cost 1.7x: at the real per-rank decode shape (3 rows x 8
    # heads = 24 programs, topk 2048) it capped the answer at 8, and the measured optimum
    # is 16 -- 225.5 us at 16 vs 367.9 us at 8, 8.38x vs 5.14x over splits=1. 128 tokens
    # per partial is what the sweep prefers and still keeps each partial doing real work;
    # 32 splits (64 tokens) measured SLOWER (265.9 us), so this is a floor with a reason,
    # not a formality.
    splits = min(splits, max(1, topk // 128))
    return max(1, min(16, splits))


class Gfx906MLASparseMetadataBuilder(SparseMLACommonMetadataBuilder):
    """Builder for the gfx906 sparse-MLA metadata (adds the concrete cls)."""

    metadata_cls = SparseMLACommonMetadata

    # This declaration is the whole reason sparse decode has never been captured.
    # The base builder sets nothing, so the class inherits AttentionCGSupport.NEVER
    # (vllm/v1/attention/backend.py:586-600), which the worker takes as the minimum
    # over attention groups (vllm/v1/worker/gpu/attn_utils.py:319-338) and
    # config/compilation.py:1434-1439 turns into decode_mode NONE: no FULL graphs at
    # all, and target_dependent_ar/speculator.py:99-102 then hands the MTP drafts
    # NONE as well, so the fused draft loop cannot engage either. That is why the
    # 2026-11-24 sparse arms logged NONE=8/28 with zero FULL rows while the dense
    # arms captured 99 and 153 -- triton_mla.py:54 declares UNIFORM_BATCH.
    #
    # UNIFORM_BATCH (not ALWAYS) is the honest claim: decode batches under MTP are
    # query_len = 1 + num_spec, equal across requests, and prefill is not captured
    # in FULL_DECODE_ONLY. It mirrors ROCMAiterMLASparseMetadataBuilder
    # (rocm_aiter_mla_sparse.py:427) for the same backend family.
    #
    # Opt-in because a capability declaration is a promise, not a feature: with it
    # set, a host sync inside the decode path shows up as a capture-time failure
    # rather than a clean boot. The two known syncs are sparse_indexer.py:314
    # (prefill-only, and only when metadata lacks max_prefill_seq_len) and :470
    # (a legacy branch documented as unreached); both now raise legibly under
    # capture instead of hanging, so the worst case is a message we can read.
    _cudagraph_support = (
        AttentionCGSupport.UNIFORM_BATCH
        if envs.VLLM_GFX906_SPARSE_CG
        else AttentionCGSupport.NEVER
    )

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Opt-in until it wins a serving A/B (standing rule). Without it the MTP
        # speculator captures one CUDA graph per draft step
        # (`_generate_draft`) with host-side metadata rebuilds in between; with
        # it, `TargetDependentARSpeculator` captures `_generate_fused_drafts`,
        # i.e. the whole draft loop in one graph. See
        # docs/gfx906/plan-sparse-mla-mtp-metadata.md.
        # DCP local seq lens are not advanced between draft steps, so the same
        # `dcp_world_size == 1` guard used by mla/triton_mla.py and
        # flash_attn.py applies.
        self.supports_draft_decode_metadata_update = bool(
            envs.VLLM_GFX906_SPARSE_FUSED_DRAFT and self.dcp_world_size == 1
        )

    def update_draft_decode_metadata(
        self, metadata: SparseMLACommonMetadata
    ) -> None:
        """Refresh draft-decode metadata in place: nothing to do, and that is a
        property of this backend rather than an oversight.

        This runs once at graph capture and never again in Python, so its only
        job is to leave `metadata` pointing at persistent tensors whose
        *contents* the graph itself keeps correct. Everything this backend's
        decode path reads is device-resident and written by another captured op:

        * `metadata.seq_lens` / `metadata.block_table` are views of the
          speculator's persistent input buffers; the draft sample kernel stores
          the advanced positions/seq_lens between draft steps, and
          `compute_slot_mappings` re-derives slots from positions each step.
        * `topk_indices_buffer` is rewritten on-device by the indexer every step.
        * The per-row KV length the attention actually uses comes from
          `valid_counts`, computed on device by
          `triton_convert_req_index_to_global_index` -- not from a host scalar.
        * Launch shape depends only on batch size, heads and `topk_tokens`
          (`num_kv_splits = 1`), so nothing about it goes stale as a draft chain
          grows. This is what makes sparse MLA tractable where dense MLA is not:
          dense sizes its split count and grid from a host-visible max seq len.

        Concretely: `Gfx906MLASparseImpl.forward` contains no `.item()`, `.cpu()`
        or `.tolist()` on the decode path (all of them live in prefill), which is
        the invariant this no-op rests on. Guarded by
        `tests/gfx906_sparse_mtp_metadata.py`.
        """
        if metadata.num_prefills:
            # Prefill metadata is built with host syncs (`.item()` on query and
            # seq lens), so it cannot be refreshed capture-safely. Draft decode
            # graphs are captured over uniform decode batches, and the decode
            # forward already refuses mixed batches; fail loudly at capture
            # instead of serving a stale prefill plan.
            raise NotImplementedError(
                "gfx906 sparse MLA cannot update draft decode metadata for a "
                f"batch with {metadata.num_prefills} prefill rows (capture-safe "
                "refresh covers decode only)."
            )
        return None


@triton.jit
def _mla_sparse_paged_prefill_kernel(
    q_ptr,
    kv_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    output_ptr,
    lse_ptr,
    stride_q_row,
    stride_q_head,
    stride_kv_block,
    stride_kv_token,
    stride_indices_row,
    stride_table_req,
    stride_out_row,
    stride_out_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RETURN_LSE: tl.constexpr = False,
):
    """Single-load sparse MLA prefill kernel: loads each kv_c tile once and
    reuses it for both Q@K^T and P@V."""
    row = tl.program_id(0)
    head_base = tl.program_id(1) * BLOCK_M
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = head_base + tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    col_offsets = tl.arange(0, BLOCK_N)
    head_mask = head_offsets < NUM_HEADS

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + head_offsets[:, None] * stride_q_head
        + dim_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM ** -0.5) * 1.4426950408889634

    num_tiles = tl.cdiv(TOPK, BLOCK_N)
    for tile in range(0, num_tiles):
        columns = tile * BLOCK_N + col_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)

        kv = tl.load(
            kv_cache_ptr
            + safe_page[:, None] * stride_kv_block
            + page_offset[:, None] * stride_kv_token
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )

        scores = tl.dot(query, tl.trans(kv))
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)

        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probs = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(probs.to(kv.dtype), kv, acc=accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    out_val = tl.where(
        has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1.0e-20), 0.0
    )
    tl.store(
        output_ptr
        + row * stride_out_row
        + head_offsets[:, None] * stride_out_head
        + dim_offsets[None, :],
        out_val,
        mask=head_mask[:, None],
    )
    if RETURN_LSE:
        lse_val = tl.where(
            has_values,
            max_value * 0.6931471805599453 + tl.log(tl.maximum(normalizer, 1.0e-20)),
            float("-inf"),
        )
        tl.store(
            lse_ptr + row * NUM_HEADS + head_offsets,
            lse_val,
            mask=head_mask,
        )


def _time_sparse_prefill_shape(call, q, logical_indices, head_dim):
    """Time ONE sparse-MLA prefill call and log its real shape (opt-in).

    The offline benches used a single shape, but a served prefill's chunk sizes
    and contexts VARY, and the Triton fallback re-reads the kv tile once per
    head group while the native kernel does not. If the served advantage is
    larger than the single-shape offline advantage, the gain is concentrated in
    the shapes where Triton is worst -- and this log says which.

    Enabled with VLLM_GFX906_SPARSE_PREFILL_SHAPE_LOG=1.
    """
    import os

    rows = int(q.shape[0])
    heads = int(q.shape[1])
    # The context each row actually selects: the number of valid (non -1)
    # entries in the top-k selection.
    ctx = int((logical_indices >= 0).sum(dim=1).max().item()) if rows else 0
    # Synchronise BEFORE starting the event: the call is queued behind other
    # work (other ranks, other layers), and an unsynchronised event pair
    # measures the QUEUE WAIT plus the kernel, which over-reports it.
    # Host-clock timing with a synchronise either side. The CUDA-event pair
    # over-reports here because the call is queued behind the OTHER workers'
    # work on the same device, so the event pair includes queue wait.
    import time as _time
    torch.cuda.synchronize()
    _t0 = _time.perf_counter()
    out = call()
    torch.cuda.synchronize()
    ms = (_time.perf_counter() - _t0) * 1e3
    print(
        "[sparse-prefill-shape] rows=%d heads=%d ctx=%d dim=%d ms=%.3f"
        % (rows, heads, ctx, head_dim, ms),
        file=__import__("sys").stderr,
        flush=True,
    )
    return out


@triton.jit
def _filter_dcp_logical_indices_kernel(
    in_ptr,
    out_ptr,
    N,
    dcp_rank,
    dcp_world_size,
    cp_interleave,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    idx = tl.load(in_ptr + offs, mask=mask, other=-1)
    valid = idx >= 0
    safe = tl.where(valid, idx, 0)
    chunk = safe // cp_interleave
    is_local = valid & ((chunk % dcp_world_size) == dcp_rank)
    local_idx = (chunk // dcp_world_size) * cp_interleave + (safe % cp_interleave)
    out = tl.where(is_local, local_idx, -1).to(in_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, out, mask=mask)


def _filter_dcp_logical_indices(
    indices: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
) -> torch.Tensor:
    """Filter global logical indices to this DCP rank's local shard."""
    import os

    if indices.is_cuda and os.environ.get("VLLM_GFX906_DCP_TRITON_FILTER", "1") != "0":
        src = indices if indices.is_contiguous() else indices.contiguous()
        out = torch.empty_like(src)
        n = src.numel()
        if n > 0:
            block_size = 512
            grid = (triton.cdiv(n, block_size),)
            _filter_dcp_logical_indices_kernel[grid](
                src,
                out,
                n,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                BLOCK_SIZE=block_size,
            )
        return out

    valid = indices >= 0
    safe = indices.clamp(min=0)
    chunk = safe // cp_interleave
    is_local = valid & ((chunk % dcp_world_size) == dcp_rank)
    local_idx = (chunk // dcp_world_size) * cp_interleave + (safe % cp_interleave)
    return torch.where(is_local, local_idx, torch.full_like(indices, -1)).to(
        indices.dtype
    )


def mla_sparse_paged_prefill(
    q: torch.Tensor,
    kv_c_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Single-load sparse MLA prefill over paged kv_c ``[num_blocks, page_size, D]``."""
    Sq = q.shape[0]
    if Sq == 0:
        out = torch.empty_like(q)
        if return_lse:
            lse = torch.empty(
                (0, q.shape[1]), dtype=torch.float32, device=q.device
            )
            return out, lse
        return out
    if Sq < 32 and not return_lse:
        from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

        kv_4d = kv_c_cache.unsqueeze(2)
        return qsa_sparse_paged_attention(
            q, kv_4d, kv_4d, logical_indices, block_table, token_to_req
        )

    assert q.ndim == 3 and kv_c_cache.ndim == 3
    assert q.stride(2) == 1 and kv_c_cache.stride(2) == 1
    assert logical_indices.stride(1) == 1 and block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    num_heads, head_dim = q.shape[1], q.shape[2]
    import os

    if (
        os.environ.get("VLLM_GFX906_MLA_SPARSE_PREFILL_HIP", "0") == "1"
        and head_dim == 512
        and q.dtype == torch.float16
        and kv_c_cache.dtype == torch.float16
    ):
        # Any head count is fine: the native kernel takes the head range as a
        # grid dimension, so its per-thread register footprint does not grow
        # with the head count. GLM-5.3-Flash runs 16 heads per rank under TP4.
        if os.environ.get("VLLM_GFX906_SPARSE_PREFILL_SHAPE_LOG") == "1":
            return _time_sparse_prefill_shape(
                lambda: torch.ops._rocm_C.mla_sparse_paged_prefill_gfx906(
                    q, kv_c_cache, logical_indices, block_table, token_to_req
                ),
                q,
                logical_indices,
                head_dim,
            )
        if return_lse:
            return torch.ops._rocm_C.mla_sparse_paged_prefill_lse_gfx906(
                q, kv_c_cache, logical_indices, block_table, token_to_req
            )
        return torch.ops._rocm_C.mla_sparse_paged_prefill_gfx906(
            q, kv_c_cache, logical_indices, block_table, token_to_req
        )
    block_m = 8
    num_head_groups = triton.cdiv(num_heads, block_m)
    out = torch.empty_like(q)
    lse = (
        torch.empty((Sq, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else torch.empty((0,), dtype=torch.float32, device=q.device)
    )
    _mla_sparse_paged_prefill_kernel[(Sq, num_head_groups)](
        q,
        kv_c_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        kv_c_cache.stride(0),
        kv_c_cache.stride(1),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        Sq,
        kv_c_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=kv_c_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=16,
        RETURN_LSE=return_lse,
        num_warps=2,
        num_stages=2,
    )
    return (out, lse) if return_lse else out


class Gfx906MLASparseImpl(SparseMLACommonImpl[SparseMLACommonMetadata]):
    """Sparse-MLA decode via gather + Triton decode_attention_fwd (gfx906)."""

    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Prefill: run the ABSORBED sparse path via the QSA paged kernel
        # (forward_mha override below). Escape hatch: VLLM_GFX906_DSA_DENSE_PREFILL=1
        # reverts to dense MLA prefill (correct, O(n^2)) -- the parent's masked
        # FA4 prefill hard-imports CUDA flash-attn, so the dense fallback here is
        # the parent GRANDPARENT's dense MLA path, forced via the parent flag.
        import os
        self._dsa_dense_prefill = (
            os.environ.get("VLLM_GFX906_DSA_DENSE_PREFILL", "0") == "1"
        )
        self._use_mla_sparse_prefill = (
            os.environ.get("VLLM_GFX906_MLA_SPARSE_PREFILL", "0") == "1"
            or self.dcp_world_size > 1
        )
        if self._dsa_dense_prefill:
            self._sparse_mla_force_dense_mha = True
        assert self.topk_indices_buffer is not None, (
            "Gfx906MLASparseImpl requires an indexer / topk_indices_buffer"
        )
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0

    def forward_mha(  # type: ignore[override]
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: "SparseMLACommonMetadata",
        k_scale: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
    ) -> None:
        if self._dsa_dense_prefill:
            return super().forward_mha(
                q, kv_c_normed, k_pe, kv_c_and_k_pe_cache, attn_metadata,
                k_scale, output, output_scale,
            )
        # Absorbed (data-movement-friendly) sparse MLA prefill over the top-k
        # selected paged kv_c -- see mla_attention.py forward_mqa doc:
        #   ql_nope = einsum("snh,lnh->snl", q_nope, W_UK)   # into kv_lora space
        #   sdpa_o  = sparseattn(ql_nope, kv_c)              # over the top-k
        #   o       = einsum("snl,lnv->snv", sdpa_o, W_UV)
        from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention
        from vllm.model_executor.layers.attention.mla_attention import (
            split_kv_b_proj,
        )

        Sq = q.shape[0]
        if Sq == 0:
            return
        qk_nope = self.qk_nope_head_dim
        D = self.kv_lora_rank
        W_UK, W_UV = split_kv_b_proj(
            self.kv_b_proj, q.dtype, D, self.num_heads, qk_nope, self.v_head_dim
        )
        q_nope = q[..., :qk_nope]  # [Sq, N, qk_nope] (qk_rope_head_dim==0 here)
        num_decode = attn_metadata.num_decode_tokens
        logical_indices = self.topk_indices_buffer[
            num_decode : num_decode + Sq
        ].to(torch.int32)
        req_ids = attn_metadata.req_id_per_token[num_decode : num_decode + Sq]

        if self._use_mla_sparse_prefill:
            ql_nope = torch.bmm(
                q_nope.transpose(0, 1), W_UK.permute(1, 2, 0)
            ).transpose(0, 1).contiguous()
            ql_nope.mul_(self.scale * math.sqrt(D))
            if self.dcp_world_size > 1:
                from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs

                ql_nope = get_dcp_group().all_gather(ql_nope, dim=1).contiguous()
                local_indices = _filter_dcp_logical_indices(
                    logical_indices,
                    self.dcp_rank,
                    self.dcp_world_size,
                    attn_metadata.cp_kv_cache_interleave_size,
                )
                with gfx906_step_timer.region("attn_sparse_prefill"):
                    sdpa_o, lse = mla_sparse_paged_prefill(
                        ql_nope,
                        kv_c_and_k_pe_cache[..., :D],
                        local_indices,
                        attn_metadata.block_table,
                        req_ids,
                        return_lse=True,
                    )
                sdpa_o = cp_lse_ag_out_rs(
                    sdpa_o, lse, get_dcp_group(), is_lse_base_on_e=True
                )
            else:
                with gfx906_step_timer.region("attn_sparse_prefill"):
                    sdpa_o = mla_sparse_paged_prefill(
                        ql_nope,
                        kv_c_and_k_pe_cache[..., :D],
                        logical_indices,
                        attn_metadata.block_table,
                        req_ids,
                    )  # [Sq, N, D]
            attn_out = torch.bmm(
                sdpa_o.transpose(0, 1), W_UV.permute(1, 0, 2)
            ).transpose(0, 1)
            output.copy_(attn_out.reshape(Sq, -1))
            return

        ql_nope = torch.einsum("snh,lnh->snl", q_nope, W_UK)  # [Sq, N, D]
        # QSA scales internally by D**-0.5; rescale so the effective scale is
        # self.scale (MLA's 1/sqrt(qk_head_dim)).
        ql_nope = ql_nope * (self.scale * math.sqrt(D))

        # Paged kv_c as [num_blocks, block_size, 1, D] (MQA: one shared kv head).
        kv_paged = kv_c_and_k_pe_cache[..., :D].unsqueeze(2)

        sdpa_o = qsa_sparse_paged_attention(
            ql_nope,
            kv_paged,
            kv_paged,
            logical_indices,
            attn_metadata.block_table,
            req_ids,
        )  # [Sq, N, D]
        attn_out = torch.einsum("snl,lnv->snv", sdpa_o, W_UV)  # [Sq, N, v_head_dim]
        output.copy_(attn_out.flatten(start_dim=-2))

    def forward_mha_dcp_qrep(
        self,
        q_full: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: "SparseMLACommonMetadata",
        k_scale: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        W_UK_T_full: torch.Tensor | None = None,
        W_UV_local: torch.Tensor | None = None,
    ) -> None:
        """DCP prefill with query replication: q_full already holds all DCP
        heads, so compute ql_nope locally with the full W_UK and skip the
        32 MiB/rank query all-gather. Output is reduced/scattered to this
        rank's local head shard as in forward_mha."""
        if W_UK_T_full is None or W_UV_local is None:
            raise ValueError("forward_mha_dcp_qrep requires full W_UK_T and local W_UV")
        Sq = q_full.shape[0]
        if Sq == 0:
            return
        qk_nope = self.qk_nope_head_dim
        D = self.kv_lora_rank
        q_nope = q_full[..., :qk_nope]
        ql_nope = torch.bmm(
            q_nope.transpose(0, 1), W_UK_T_full
        ).transpose(0, 1).contiguous()
        ql_nope.mul_(self.scale * math.sqrt(D))
        num_decode = attn_metadata.num_decode_tokens
        logical_indices = self.topk_indices_buffer[
            num_decode : num_decode + Sq
        ].to(torch.int32)
        req_ids = attn_metadata.req_id_per_token[num_decode : num_decode + Sq]
        from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs

        local_indices = _filter_dcp_logical_indices(
            logical_indices,
            self.dcp_rank,
            self.dcp_world_size,
            attn_metadata.cp_kv_cache_interleave_size,
        )
        with gfx906_step_timer.region("attn_sparse_prefill"):
            sdpa_o, lse = mla_sparse_paged_prefill(
                ql_nope,
                kv_c_and_k_pe_cache[..., :D],
                local_indices,
                attn_metadata.block_table,
                req_ids,
                return_lse=True,
            )
        sdpa_o = cp_lse_ag_out_rs(
            sdpa_o, lse, get_dcp_group(), is_lse_base_on_e=True
        )
        attn_out = torch.bmm(sdpa_o.transpose(0, 1), W_UV_local).transpose(0, 1)
        output.copy_(attn_out.reshape(Sq, -1))

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: SparseMLACommonMetadata,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with gfx906_step_timer.region("attn_forward_mqa"):
            return self._forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def _forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: SparseMLACommonMetadata,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)  # [B, H, kv_lora_rank + qk_rope_head_dim]
        B, H, D = q.shape
        num_decode = attn_metadata.num_decode_tokens
        if num_decode == 0:
            # No decode rows this step (pure prefill) -- nothing to do here.
            o = torch.zeros(B, H, self.kv_lora_rank, dtype=q.dtype, device=q.device)
            lse = torch.zeros(B, H, dtype=q.dtype, device=q.device)
            return o, lse
        assert B == num_decode, (
            f"gfx906 sparse decode expects a pure-decode batch, got B={B} "
            f"num_decode={num_decode} (mixed prefill+decode not yet handled)"
        )

        topk_tokens = self.topk_indices_buffer.shape[1]
        topk_indices = self.topk_indices_buffer[:B]  # [B, topk_tokens] logical
        if self.dcp_world_size > 1:
            topk_indices = _filter_dcp_logical_indices(
                topk_indices,
                self.dcp_rank,
                self.dcp_world_size,
                attn_metadata.cp_kv_cache_interleave_size,
            )

        # Diagnostic only: attention is permutation-invariant mathematically,
        # but sorting tests whether gfx906 reduction order makes that false in
        # practice. Keep padding at the end and preserve the valid set.
        import os
        if os.environ.get("VLLM_GFX906_SPARSE_SORT_SELECTION") == "1":
            valid = topk_indices >= 0
            sorted_indices = torch.sort(
                torch.where(valid, topk_indices, torch.iinfo(topk_indices.dtype).max),
                dim=1,
            ).values
            topk_indices = torch.where(
                sorted_indices == torch.iinfo(topk_indices.dtype).max,
                torch.full_like(sorted_indices, -1),
                sorted_indices,
            )

        # Optional cross-check at the consumer boundary.  The indexer writes
        # rows in flattened decode-token order; this records the exact rows
        # sparse MLA consumes, including request ids and a cheap row checksum.
        # It is specifically for detecting stale/misaligned rows after the
        # indexer has returned, not a production validation path.
        import os
        if os.environ.get("VLLM_GFX906_SPARSE_INDEX_CONSUMER_TRACE") == "1":
            if not getattr(self, "_consumer_trace_logged", False):
                import json
                import os
                record = {
                    "pid": os.getpid(),
                    "B": B,
                    "num_decode": num_decode,
                    "req": attn_metadata.req_id_per_token[:B].detach().cpu().tolist(),
                    "seq": attn_metadata.seq_lens[:B].detach().cpu().tolist(),
                    "prefix": topk_indices[:, : min(16, topk_tokens)].detach().cpu().tolist(),
                    "signatures": [_selection_signature(topk_indices[b]) for b in range(B)],
                }
                logger.info("gfx906 sparse consumer rows: %s", record)
                path = os.environ.get("VLLM_GFX906_SPARSE_INDEX_TRACE_FILE")
                if path:
                    with open(f"{path}.{os.getpid()}", "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                self._consumer_trace_logged = True

        if (
            os.environ.get("VLLM_GFX906_MLA_SPARSE_DECODE_HIP", "0") == "1"
            and self.kv_lora_rank == 512
            and (H in (4, 8) or (H >= 16 and H % 16 == 0))
            and D in (512, 576)
            and q.dtype == torch.float16
            and kv_c_and_k_pe_cache.dtype == torch.float16
            and kv_c_and_k_pe_cache.dim() == 3
            and kv_c_and_k_pe_cache.shape[2] == D
            and not _ablate.on("attn_sparse_decode")
        ):
            bt = attn_metadata.block_table.index_select(
                0, attn_metadata.req_id_per_token[:B]
            )
            with gfx906_step_timer.region("attn_sparse_decode"):
                if (
                    os.environ.get("VLLM_GFX906_MLA_SPARSE_DECODE_V2", "1")[:1] == "1"
                    and hasattr(torch.ops._rocm_C, "mla_sparse_paged_decode_gfx906_v2")
                ):
                    o, lse = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906_v2(
                        q.contiguous(),
                        kv_c_and_k_pe_cache,
                        topk_indices.contiguous(),
                        bt.contiguous(),
                        float(self.scale),
                    )
                else:
                    o, lse = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
                        q.contiguous(),
                        kv_c_and_k_pe_cache,
                        topk_indices.contiguous(),
                        bt.contiguous(),
                        float(self.scale),
                    )
            return o, lse if self.dcp_world_size > 1 else lse.to(q.dtype)

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        physical_topk, valid_counts = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[:B],
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_tokens,
            return_valid_counts=True,
        )  # physical_topk: [B, topk_tokens] int32 row ids; valid_counts: [B]

        # Gather the top-k pool-K rows into a compact buffer. MLA decode uses
        # page_size=1 (one token per block): each request's top-k rows become
        # `topk_tokens` consecutive 1-token blocks. Valid entries sit at the
        # front of each request's rows (per the conversion), so seq_len =
        # valid_counts[b] reads exactly the selected set.
        idx = physical_topk.long().clamp_(0, kv_rows.shape[0] - 1)  # [B, topk]
        compact = kv_rows.index_select(0, idx.reshape(-1))  # [B*topk, D]
        D = compact.shape[-1]
        compact = compact.view(B * topk_tokens, 1, D).to(q.dtype)  # blocks,page,D

        o = torch.zeros(B, H, self.kv_lora_rank, dtype=q.dtype, device=q.device)
        lse = torch.zeros(B, H, dtype=q.dtype, device=q.device)
        num_kv_splits = sparse_attn_kv_splits(
            B * H, topk_tokens, _cu_count(q.device.index or 0))
        if num_kv_splits > 1 and not getattr(self, "_split_logged", False):
            self._split_logged = True
            logger.info(
                "gfx906 sparse MLA decode: num_kv_splits=%d for %d row-head programs "
                "on %d CUs (topk=%d)", num_kv_splits, B * H,
                _cu_count(q.device.index or 0), topk_tokens)
        attn_logits = torch.empty(
            (B, H, num_kv_splits, self.kv_lora_rank + 1),
            dtype=torch.float32,
            device=q.device,
        )
        kv_c_cache_c = compact[..., : self.kv_lora_rank]  # [B*topk, 1, kv_lora]

        # Marginal-cost seam for the ONE disputed number in the decode step. A standalone
        # bench put this kernel at 20.8 ms/step at 32k; the served split-K A/B
        # (window 20261124-2304) then moved the step by 3.5 ms, not the ~18 ms the bench
        # predicted, which inverts to ~4 ms/step. That is a 5x disagreement between an
        # isolated bench and a served delta, and it cannot be settled by re-reading the
        # bench -- the bench's shapes are right (its indices are even sequential, i.e.
        # best-case locality) while its context is not the engine's. So delete exactly this
        # launch and read the step delta off VLLM_GFX906_STEP_TIMER. o and lse are already
        # zeros, which is what returning here leaves them as.
        #
        # Deliberately narrow: the top-k gather that built `compact` above, the indexer, and
        # the prologue all still run, so this is "the attention math", not "attention".
        # attn_mla is the wider seam (attention including its memory traffic).
        if _ablate.on("attn_sparse_decode"):
            return o, lse


        # Request b owns blocks [b*topk, b*topk + topk); page_size=1.
        block_table_c = (
            torch.arange(B * topk_tokens, dtype=torch.int32, device=q.device)
            .view(B, topk_tokens)
        )
        seq_lens = valid_counts.to(torch.int32)

        decode_attention_fwd(
            q,
            compact,
            kv_c_cache_c,
            o,
            lse,
            block_table_c,
            seq_lens,
            attn_logits,
            num_kv_splits,
            self.scale,
            1,  # page_size (MLA: one token per block)
            k_scale=getattr(layer, "_k_scale", None),
            v_scale=getattr(layer, "_k_scale", None),
            is_mla=True,
        )

        # Real-weight served diagnostic: compare the production Triton result
        # with an independent dense reference over exactly the same gathered
        # rows.  This isolates sparse MLA math/gather from indexer selection.
        # It is deliberately opt-in and does not replace the production result.
        import os
        if os.environ.get("VLLM_GFX906_SPARSE_DECODE_REFERENCE") == "1":
            ref = torch.zeros_like(o)
            ref_lse = torch.zeros_like(lse)
            k_ref = kv_c_cache_c[:, 0, :].view(B, topk_tokens, self.kv_lora_rank)
            for b in range(B):
                n = int(valid_counts[b].item())
                if n <= 0:
                    continue
                scores = torch.einsum(
                    "hd,nd->hn", q[b].float(), k_ref[b, :n].float()
                ) * self.scale
                ref_lse[b] = torch.logsumexp(scores, dim=-1).to(ref_lse.dtype)
                ref[b] = torch.softmax(scores, dim=-1).to(k_ref.dtype) @ k_ref[b, :n]
            err = (o.float() - ref.float()).abs()
            if not getattr(self, "_reference_logged", False):
                logger.info(
                    "gfx906 sparse MLA reference: max_abs=%.6g mean_abs=%.6g "
                    "max_lse_abs=%.6g topk=%d B=%d",
                    err.max().item(), err.mean().item(),
                    (lse.float() - ref_lse.float()).abs().max().item(),
                    topk_tokens, B,
                )
                self._reference_logged = True
        return o, lse


class Gfx906MLASparseBackend(AttentionBackend):
    """AttentionBackend selecting Gfx906MLASparseImpl for gfx906 sparse MLA."""

    supported_dtypes = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(64)]

    @staticmethod
    def get_name() -> str:
        return "GFX906_MLA_SPARSE"

    @staticmethod
    def get_builder_cls():
        return Gfx906MLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Gfx906MLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls):
        return []

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return True  # gfx906

    @classmethod
    def supports_combination(
        cls,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_mla,
        has_sink,
        use_sparse,
        use_mm_prefix,
        device_capability,
    ):
        if kv_cache_dtype not in (None, "auto", "float16", "bfloat16"):
            return "gfx906 sparse MLA supports only FP16/BF16 KV cache"
        if not use_sparse:
            return "gfx906 sparse MLA requires use_sparse=True"
        return None

    @classmethod
    def customize_spec(cls, spec):
        from vllm.v1.attention.backends.mla.sparse_utils import align_blocks_to_rows

        return align_blocks_to_rows(spec)