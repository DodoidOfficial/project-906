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
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.v1.attention.backend import AttentionBackend, MultipleOf
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

logger = init_logger(__name__)


class Gfx906MLASparseMetadataBuilder(SparseMLACommonMetadataBuilder):
    """Builder for the gfx906 sparse-MLA metadata (adds the concrete cls)."""

    metadata_cls = SparseMLACommonMetadata


class Gfx906MLASparseImpl(SparseMLACommonImpl[SparseMLACommonMetadata]):
    """Sparse-MLA decode via gather + Triton decode_attention_fwd (gfx906)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Prefill: use dense MLA (correct, O(n^2)) -- the parent's masked FA4
        # prefill hard-imports the CUDA flash-attn extension, absent on gfx906.
        self._sparse_mla_force_dense_mha = True
        assert self.topk_indices_buffer is not None, (
            "Gfx906MLASparseImpl requires an indexer / topk_indices_buffer"
        )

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
        num_kv_splits = 1
        attn_logits = torch.empty(
            (B, H, num_kv_splits, self.kv_lora_rank + 1),
            dtype=torch.float32,
            device=q.device,
        )
        kv_c_cache_c = compact[..., : self.kv_lora_rank]  # [B*topk, 1, kv_lora]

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