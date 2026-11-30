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
from typing import Any

import torch

from vllm import envs
from vllm import gfx906_ablate as _ablate
from vllm.logger import init_logger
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


class Gfx906MLASparseImpl(SparseMLACommonImpl[SparseMLACommonMetadata]):
    """Sparse-MLA decode via gather + Triton decode_attention_fwd (gfx906)."""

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
        if self._dsa_dense_prefill:
            self._sparse_mla_force_dense_mha = True
        assert self.topk_indices_buffer is not None, (
            "Gfx906MLASparseImpl requires an indexer / topk_indices_buffer"
        )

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
        ql_nope = torch.einsum("snh,lnh->snl", q_nope, W_UK)  # [Sq, N, D]
        # QSA scales internally by D**-0.5; rescale so the effective scale is
        # self.scale (MLA's 1/sqrt(qk_head_dim)).
        ql_nope = ql_nope * (self.scale * math.sqrt(D))

        # Paged kv_c as [num_blocks, block_size, 1, D] (MQA: one shared kv head).
        kv_paged = kv_c_and_k_pe_cache[..., :D].unsqueeze(2)
        num_decode = attn_metadata.num_decode_tokens
        logical_indices = self.topk_indices_buffer[
            num_decode : num_decode + Sq
        ].to(torch.int32)

        sdpa_o = qsa_sparse_paged_attention(
            ql_nope,
            kv_paged,
            kv_paged,
            logical_indices,
            attn_metadata.block_table,
            attn_metadata.req_id_per_token[num_decode : num_decode + Sq],
        )  # [Sq, N, D]
        attn_out = torch.einsum("snl,lnv->snv", sdpa_o, W_UV)  # [Sq, N, v_head_dim]
        output.copy_(attn_out.flatten(start_dim=-2))

    def forward_mqa(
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