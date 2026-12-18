# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import os

import torch

import vllm.envs as envs
from vllm import _custom_ops  # noqa: F401  # registers the torch.ops._C kernels
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global
from vllm.models.glm5next.amd.ops import kpool_compress as kpool_ops
from vllm.models.glm5next.amd.streaming_topk import (
    streaming_mqa_topk_enabled,
    streaming_mqa_topk_from_logits_tiles,
    streaming_mqa_topk_hip,
)
from vllm.models.glm5next.common.sparse_indexer import (
    RADIX_TOPK_WORKSPACE_SIZE,
    _build_decode_scatter_indices,
    _decode_topk_seq_lens,
    _fill_causal_indices,
    _fill_short_decode_causal_indices,
    _gather_workspace_shapes,
    _scatter_decode_tokens_by_request,
    kv_cache_as_quant_view,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_GFX950_KPOOL_AITER_MAX_POOLS = 256 * 1024  # (1M ctx)
_GFX950_KPOOL_AITER_MIN_POOLS = 16 * 1024

# kpool write helper: form pools from the current token batch and compress them
# into the index K cache via the fused Triton kernel.


def _kpool_compress_insert(
    k: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kpool: int,
    head_dim: int,
    round_scale: bool,
) -> None:
    """Pool ``kpool`` consecutive tokens into one fp8 K and write at pool slots.

    ``slot_mapping`` is pool-granular (compress_ratio == kpool on the spec):
    only the *last* token of each complete pool carries a valid (>=0) slot;
    intra-pool tokens are -1. Every position is treated as a pool-completion
    candidate and non-completions are masked off inside the kernel. Compacting
    the valid rows first costs two device syncs on the eager prefill path and
    buys nothing numerically. Assumes pool-aligned chunk starts.
    """
    n = slot_mapping.shape[0]
    # No pool can complete in a batch smaller than one pool; also keeps the
    # clamped gather indices below in bounds.
    if n < kpool:
        return
    pos = torch.arange(n, device=k.device)
    valid = slot_mapping >= 0
    # Drop pools whose start falls before the batch (leading padding); their
    # gate/k data is undefined anyway.
    write_mask = valid & (pos >= kpool - 1)
    offs = torch.arange(kpool, device=k.device)
    idx = (pos - (kpool - 1)).clamp_min(0)[:, None] + offs[None, :]
    kpool_ops.kpool_compress_and_write_cache(
        kv_cache,
        k[idx],  # [n, kpool, head_dim]
        gate_score[idx],
        ape,
        slot_mapping.to(torch.int64),
        pool_size=kpool,
        head_dim=head_dim,
        write_mask=write_mask,
        round_scale=round_scale,
        write_cache=True,
        return_compressed=False,
    )
    # Capture the exact compression output for a same-input offline reference.
    # This is diagnostic-only; the normal path does not launch this second pass.
    import os
    if os.environ.get("VLLM_GFX906_DUMP_KPOOL_COMPRESSED") == "1":
        ck, cs = kpool_ops.kpool_compress_and_write_cache(
            kv_cache, k[idx], gate_score[idx], ape,
            torch.zeros((k.shape[0],), dtype=torch.int64, device=k.device),
            pool_size=kpool, head_dim=head_dim, round_scale=round_scale,
            write_cache=False, return_compressed=True,
        )
        outdir = os.environ.get("VLLM_GFX906_DUMP_KPOOL_INPUTS", ".")
        os.makedirs(outdir, exist_ok=True)
        torch.save({
            "idx": idx.detach().cpu(),
            "write_mask": write_mask.detach().cpu(),
            "slot_mapping": slot_mapping.detach().cpu(),
            "raw_k": k[idx].detach().cpu(),
            "raw_gate": gate_score[idx].detach().cpu(),
            "ape": ape.detach().float().cpu(),
            "compressed_k": ck.detach().cpu(),
            "compressed_scale": cs.detach().cpu(),
            "pool_size": kpool,
        }, os.path.join(outdir, "compressed.pt"))


_LOGITS_SHAPE_STATE = {"n": 0, "total_us": 0.0, "calls": 0, "rows": 0, "tokens": 0}


# Which top-k path was chosen. A served run has to PROVE which path ran: the
# tiled path falls back to dense during graph capture and under an FP4 cache,
# so "the flag was set" is not evidence that the tiled kernel executed.
#
# Per-call logging is useless here -- one prefill makes hundreds of these calls
# across layers and chunks, and the columns grow as the context fills. So the
# stats are accumulated and printed once at exit (the pattern the AR census
# uses). "Never reached" and "cost nothing" must not look the same, hence the
# explicit atexit line even when nothing was recorded.
_TOPK_PATH_STATS: dict = {
    "calls": 0, "tiled": 0, "dense": 0,
    "cols_min": None, "cols_max": None,
    "first_over_threshold": None,
    "atexit_hooked": False,
}


def _topk_path_stats_log() -> None:
    import sys
    st = _TOPK_PATH_STATS
    n = st["calls"]
    if n == 0:
        print("[topk-path] NO DECISIONS RECORDED -- this is not the prefill path "
              "the engine uses, so a zero here means 'unmeasured', not 'cheap'",
              file=sys.stderr, flush=True)
        return
    print(f"[topk-path] calls={n} dense={st['dense']} tiled={st['tiled']} "
          f"cols_min={st['cols_min']} cols_max={st['cols_max']} "
          f"min_ctx={_tiled_min_ctx()} "
          f"first_over_threshold={st['first_over_threshold']}",
          file=sys.stderr, flush=True)


def _tiled_min_ctx() -> int:
    try:
        from vllm.models.glm5next.amd.tiled_topk import min_ctx_columns
        return min_ctx_columns()
    except Exception:
        return -1


def _log_topk_decision(desc: str, cols: int = -1, tiled: bool = False) -> None:
    """Accumulate the top-k path decision (opt-in). Prints a summary at exit."""
    import os

    if os.environ.get("VLLM_GFX906_TOPK_PATH_LOG") != "1":
        return
    st = _TOPK_PATH_STATS
    if not st["atexit_hooked"]:
        import atexit
        atexit.register(_topk_path_stats_log)
        st["atexit_hooked"] = True
        print(f"[topk-path] logging enabled ({desc})",
              file=__import__("sys").stderr, flush=True)
    st["calls"] += 1
    st["tiled" if tiled else "dense"] += 1
    if cols >= 0:
        st["cols_min"] = cols if st["cols_min"] is None else min(st["cols_min"], cols)
        st["cols_max"] = cols if st["cols_max"] is None else max(st["cols_max"], cols)
        thr = _tiled_min_ctx()
        if cols > thr and st["first_over_threshold"] is None:
            st["first_over_threshold"] = cols


def _dump_logits_shape(q_slice, k_quant, select_k) -> None:
    """Record the REAL shape of the indexer MQA-logits call (opt-in).

    The roofline question is "what (M, N) does the logits kernel actually see
    during a served long prefill". The offline benches used M=2048/N=32768,
    but the production chunking may keep N far smaller, in which case the
    logits are NOT the dominant prefill cost and a faster fused kernel is not
    worth writing.

    Enabled with VLLM_GFX906_DUMP_LOGITS_SHAPE=1. Writes one line per chunk
    to stderr; deliberately cheap and side-effect free otherwise.
    """
    import os

    if os.environ.get("VLLM_GFX906_DUMP_LOGITS_SHAPE") != "1":
        return
    limit = int(os.environ.get("VLLM_GFX906_DUMP_LOGITS_SHAPE_MAX", "40"))
    if _LOGITS_SHAPE_STATE["n"] >= limit:
        return
    _LOGITS_SHAPE_STATE["n"] += 1
    rows = int(q_slice.shape[0])
    tokens = int(k_quant.shape[0])
    print(
        "[logits-shape] rows=%d tokens=%d heads=%d dim=%d select_k=%d "
        "logits_mib=%.2f" % (
            rows,
            tokens,
            int(q_slice.shape[1]),
            int(q_slice.shape[2]),
            int(select_k),
            rows * tokens * 4 / (1024 * 1024),
        ),
        file=__import__("sys").stderr,
        flush=True,
    )


_LOGITS_TIME_STATE = {"calls": 0, "us": 0.0, "rows": 0, "tokens": 0}


def _time_logits(call, q_slice, k_quant) -> None:
    """Device-time the REAL MQA-logits call, per worker process (opt-in).

    This is the number that decides whether a competitive fused HIP logits
    kernel is worth writing: it is the time the engine actually spends in the
    logits, at the shapes the engine actually uses.

    Enabled with VLLM_GFX906_TIME_LOGITS=1. Uses CUDA events around the real
    call, so it measures the kernel without a host sync in the hot path (the
    events are resolved lazily and only summarised on the next call).
    """
    import os

    if os.environ.get("VLLM_GFX906_TIME_LOGITS") != "1":
        # Still must run the call and return its result: this wrapper is the
        # call site, not a probe around one.
        return call()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = call()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)
    st = _LOGITS_TIME_STATE
    st["calls"] += 1
    st["us"] += ms * 1000.0
    st["rows"] += int(q_slice.shape[0])
    st["tokens"] += int(k_quant.shape[0])
    print(
        "[logits-time] rank=%s calls=%d total_ms=%.1f avg_ms=%.2f rows=%d tokens=%d"
        % (
            os.environ.get("VLLM_TP_RANK", "?"),
            st["calls"],
            st["us"] / 1000.0,
            ms,
            st["rows"],
            st["tokens"],
        ),
        file=__import__("sys").stderr,
        flush=True,
    )
    return result


def _kpool_decode_topk_backend(
    configured: str,
    *,
    num_rows: int,
    max_valid_seq_len: int,
    select_k: int,
    index_kpool: int,
    full_cudagraph: bool,
) -> str:
    """Select the topk backend for decodes.

    Heuristic based on ctx lengths:
    - <16k pools: in-tree hip kernel
    - 16-256k pools: use aiter
    - >256k pools: in-tree because not measured on >1m ctx

    Since under FULL cudagraphs we cannot access the context length,
    and the aiter kernel does not always outperform the in-tree kernel,
    we default to in-tree kernel under FULL cudagraphs. Users can opt in
    if they know their context length is long enough to benefit from aiter.
    """
    if (
        configured != "auto"
        or full_cudagraph
        or not rocm_aiter_ops.is_indexer_top_k_enabled()
    ):
        return configured
    if rocm_aiter_ops.is_indexer_top_k_supported(
        is_prefill=False,
        compress_ratio=index_kpool,
        num_rows=num_rows,
        max_valid_seq_len=max_valid_seq_len,
    ):
        return "aiter"
    if (
        index_kpool > 1
        and select_k == 512
        and _GFX950_KPOOL_AITER_MIN_POOLS
        <= max_valid_seq_len
        <= _GFX950_KPOOL_AITER_MAX_POOLS
    ):
        return "aiter"
    return configured


@eager_break_during_capture
def _prefill_max_len(positions, lo: int, hi: int) -> int:
    """max(positions[lo:hi]) + 1, guarded: this is a device sync and it only runs
    when the metadata could not supply max_prefill_seq_len."""
    _reject_host_sync_under_capture("positions.max() on prefill")
    return int(positions[lo:hi].max().item())


def _reject_host_sync_under_capture(what: str) -> None:
    """Fail loudly instead of hanging when a host sync lands inside a capture.

    Worth the two call sites: on this box the failure mode of a sync during CUDA
    graph capture is indistinguishable from the TP8 freeze we have never root-caused
    (docs/gfx906/FINDINGS-tp8-worker-freeze.md) -- a wedged worker at 100% busy and
    0% memory. A named RuntimeError costs nothing and is readable after the fact.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"gfx906 kpool indexer hit a host sync ({what}) while a CUDA graph was "
            "being captured. Decode must reach this branch with uniform lengths; "
            "if it does not, this backend's _cudagraph_support claim "
            "(VLLM_GFX906_SPARSE_CG) is too strong for this batch shape -- run with "
            "VLLM_GFX906_SPARSE_CG=0 to get the eager path back."
        )


def sparse_attn_indexer_kpool(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_pool_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    # kpool params (Plan-A: gate is consumed at write time and read back at
    # topk time to softmax-weight the pool).
    gate_score: torch.Tensor | None = None,
    compress_ape: torch.Tensor | None = None,
    index_kpool: int = 1,
    positions: torch.Tensor | None = None,
    # Paged tail cache (in-progress pool's raw K + gate score), replacing the
    # transient _DECODE_TAIL ring. tail_prefix resolves attn_metadata[tail_prefix]
    # for the tail group's token-granular slot_mapping. None on the dummy/profiling
    # path and when the tail cache is disabled.
    tail_kv_cache: torch.Tensor | None = None,
    tail_prefix: str | None = None,
    topk_backend: str = "auto",
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        )

        # Reserve profiler-visible memory for the worst-case decode logits,
        # whose shape is [B * next_n, max_pool_len]. This profiling branch
        # returns before invoking the logits kernel itself.
        cfg = get_current_vllm_config_or_none()
        worst_decode_tokens = 0
        if cfg is not None:
            sched = cfg.scheduler_config
            num_spec = (
                cfg.speculative_config.num_speculative_tokens
                if cfg.speculative_config is not None
                else 0
            )
            worst_decode_tokens = min(
                sched.max_num_seqs * (num_spec + 1),
                sched.max_num_batched_tokens,
            )
        # float32 logits -> 4 bytes/element; uint8 sentinel so elems == bytes.
        decode_logits_elems = worst_decode_tokens * max_pool_len * 4
        prefill_cap_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_elems = max(decode_logits_elems, prefill_cap_elems)
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        return topk_indices_buffer
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    pool_cp_interleave = (
        cp_kv_cache_interleave_size // max(index_kpool, 1)
        if dcp_world_size > 1
        else cp_kv_cache_interleave_size
    )

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        if index_kpool > 1 and gate_score is not None and compress_ape is not None:
            # kpool prefill write: pool kpool consecutive prefill tokens via
            # softmax(gate+ape)-weighted sum -> Hadamard -> fp8 -> pool slots.
            # Decode tokens (the first num_decode_tokens in the batch) cannot be
            # pooled here — their pool's earlier tokens are not in this batch —
            # so they are deferred to the tail-buffer kernel in has_decode.
            # compress_ratio == index_kpool makes slot_mapping pool-granular.
            n_prefill = num_tokens - num_decode_tokens
            if n_prefill > 0:
                # decode tokens are batched first; prefill tokens follow.
                prefill_slice = slice(num_decode_tokens, num_tokens)
                _kpool_compress_insert(
                    k[prefill_slice],
                    gate_score[prefill_slice],
                    compress_ape,
                    kv_cache,
                    slot_mapping[prefill_slice],
                    index_kpool,
                    head_dim,
                    round_scale=(scale_fmt is not None),
                )
                _dump_kpool_inputs(
                    k[prefill_slice], gate_score[prefill_slice], compress_ape,
                    "prefill", k_cache_prefix, index_kpool,
                )
                # Persist each request's incomplete prefill pool so decode can
                # finish it, including after PD transfer. Tail slots use
                # ``pos % kpool`` within the request's tail block. Processing
                # only the batch's trailing tokens would miss all but the last
                # request in a multi-request prefill.
                if tail_kv_cache is not None and tail_prefix is not None:
                    tail_meta = attn_metadata.get(_resolve_layer_name(tail_prefix))
                    if tail_meta is not None:
                        assert isinstance(tail_meta, DeepseekV32IndexerMetadata)
                        kpool_ops.kpool_seed_tail_cache(
                            tail_kv_cache,
                            k[prefill_slice],
                            gate_score[prefill_slice],
                            tail_meta.slot_mapping[prefill_slice],
                            index_kpool,
                            head_dim,
                        )
        else:
            # standard: per-token fp8 quant + scatter (all tokens).
            assert scale_fmt is not None
            from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                indexer_k_quant_and_cache_triton,
            )

            indexer_k_quant_and_cache_triton(
                k,
                kv_cache,
                slot_mapping,
                quant_block_size,
                scale_fmt,
            )

    topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None

        # Short sequences select every pool, so skip sparse scoring and fill
        # the top-k buffer with all causal token indices. The index-K cache was
        # already written above.
        n_prefill_sf = num_tokens - num_decode_tokens
        # Host-side short-prefill predicate: max_prefill_seq_len is computed
        # in the metadata builder (exact for prefill rows) and equals
        # positions[prefill_slice].max() + 1, so this replaces a
        # positions.max().item() device sync per layer. -1 (unknown metadata)
        # falls back to the device-side check.
        if prefill_metadata.max_prefill_seq_len >= 0:
            short_prefill = (
                n_prefill_sf > 0
                and positions is not None
                and prefill_metadata.max_prefill_seq_len <= topk_tokens
            )
        else:
            short_prefill = (
                n_prefill_sf > 0
                and positions is not None
                and _prefill_max_len(positions, num_decode_tokens, num_tokens) + 1
                <= topk_tokens
            )
        if short_prefill:
            # short_prefill is only True when positions is not None (above),
            # but narrow explicitly for the indexer below.
            assert positions is not None
            _pos = positions[num_decode_tokens:num_tokens].to(torch.int32)
            _buf = topk_indices_buffer[num_decode_tokens:num_tokens]
            _fill_causal_indices(_buf, _pos)

        # Get the full shared workspace buffers once (will allocate on first use).
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
        )
        for chunk in prefill_metadata.chunks if not short_prefill else ():
            if dcp_world_size > 1:
                assert chunk.local_cu_seq_lens is not None
                k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
                k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            else:
                k_quant = k_quant_full[: chunk.total_seq_lens]
                k_scale = k_scale_full[: chunk.total_seq_lens]

            if not chunk.skip_kv_gather and (
                dcp_world_size <= 1 or chunk.local_total_seq_lens > 0
            ):
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    cp_gather_indexer_k_quant_cache_triton,
                )

                if dcp_world_size > 1:
                    assert chunk.local_cu_seq_lens is not None
                    local_counts = (
                        chunk.local_cu_seq_lens[1:] - chunk.local_cu_seq_lens[:-1]
                    )
                    local_token_to_seq = torch.repeat_interleave(
                        torch.arange(
                            local_counts.shape[0],
                            dtype=torch.int32,
                            device=chunk.local_cu_seq_lens.device,
                        ),
                        local_counts,
                        output_size=chunk.local_total_seq_lens,
                    )
                    cp_gather_indexer_k_quant_cache_triton(
                        kv_cache,
                        k_quant[: chunk.local_total_seq_lens],
                        k_scale[: chunk.local_total_seq_lens],
                        chunk.block_table,
                        chunk.local_cu_seq_lens,
                        token_to_seq=local_token_to_seq,
                    )
                else:
                    cp_gather_indexer_k_quant_cache_triton(
                        kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.cu_seq_lens,
                        token_to_seq=chunk.token_to_seq,
                    )

            q_slice = q_quant[chunk.token_start : chunk.token_end]
            q_scale_slice = (
                q_scale[chunk.token_start : chunk.token_end]
                if q_scale is not None
                else None
            )
            # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
            # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
            if use_fp4_cache:
                q_slice_cast = q_slice.view(torch.int8)
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
            else:
                q_slice_cast = q_slice
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
            from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                rocm_fp8_mqa_logits,
            )

            assert q_scale_slice is None
            chunk_weights = weights[chunk.token_start : chunk.token_end]
            select_k = topk_tokens // index_kpool if index_kpool > 1 else topk_tokens
            _dump_logits_shape(q_slice_cast, k_quant_cast, select_k)
            # Tiled top-k: same selection as the dense path, but the dense
            # [M, N] fp32 logits matrix is never materialised. The peak logits
            # buffer becomes [M, tile] instead, which is the whole point: at
            # M=2048, N=32768 the dense buffer is 256 MiB.
            # "auto" (default) tiles only when the dense [rows, cols] fp32
            # logits buffer would be large; below the threshold the dense
            # path is ~3% faster and the buffer is small. The decision is a
            # pure function so it can be gated offline.
            from vllm.models.glm5next.amd.tiled_topk import (
                describe_decision as _describe_topk,
                should_use_tiled_topk as _should_tile,
            )

            tiled_topk = (
                False
                if dcp_world_size > 1
                else _should_tile(
                    n_cols=int(k_quant_cast.shape[0]),
                    n_rows=int(q_slice_cast.shape[0]),
                    use_fp4_cache=use_fp4_cache,
                    capturing=torch.cuda.is_current_stream_capturing(),
                )
            )
            _log_topk_decision(
                _describe_topk(int(k_quant_cast.shape[0]),
                               int(q_slice_cast.shape[0]), tiled_topk),
                cols=int(k_quant_cast.shape[0]),
                tiled=bool(tiled_topk),
            )
            streaming = (
                dcp_world_size == 1
                and streaming_mqa_topk_enabled()
                and not use_fp4_cache
                and not torch.cuda.is_current_stream_capturing()
                and not tiled_topk
            )
            if tiled_topk:
                from vllm.models.glm5next.amd.tiled_topk import tiled_mqa_topk
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    fp8_mqa_logits_tiled,
                )

                topk_result = tiled_mqa_topk(
                    q_slice_cast,
                    k_quant_cast,
                    k_scale_cast,
                    chunk_weights,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    select_k,
                    fp8_mqa_logits_tiled,
                    tile=envs.VLLM_GFX906_TILED_TOPK_TILE,
                )
                num_rows = topk_result.shape[0]
                logits = None
            elif streaming:
                # The HIP prototype is the default opt-in implementation. It
                # accepts FP16 after the gfx906 FP8 narrowing step. Keep the
                # Python tiled route as an explicit fallback for development
                # environments whose extension predates this op.
                try:
                    topk_result = streaming_mqa_topk_hip(
                        q_slice_cast,
                        k_quant_cast,
                        k_scale_cast,
                        chunk_weights,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        select_k,
                    )
                except (AttributeError, RuntimeError):
                    topk_result = streaming_mqa_topk_from_logits_tiles(
                        q_slice_cast,
                        k_quant_cast,
                        k_scale_cast,
                        chunk_weights,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        select_k,
                        rocm_fp8_mqa_logits,
                    )
                num_rows = topk_result.shape[0]
                logits = None
            else:
                if dcp_world_size > 1 and chunk.local_total_seq_lens == 0:
                    logits = q_slice_cast.new_empty(
                        (q_slice_cast.shape[0], 0), dtype=torch.float32
                    )
                else:
                    if dcp_world_size > 1:
                        k_q_arg = k_quant_cast[: chunk.local_total_seq_lens]
                        k_s_arg = k_scale_cast[: chunk.local_total_seq_lens]
                    else:
                        k_q_arg = k_quant_cast
                        k_s_arg = k_scale_cast
                    logits = _time_logits(
                        lambda: rocm_fp8_mqa_logits(
                            q_slice_cast,
                            (k_q_arg, k_s_arg),
                            chunk_weights,
                            chunk.cu_seqlen_ks,
                            chunk.cu_seqlen_ke,
                        ),
                        q_slice_cast,
                        k_q_arg,
                    )
                num_rows = logits.shape[0]
                topk_result = None

            # kpool: logits are pool-granular (compress_ratio == index_kpool),
            # so topk selects pools. We pick topk_tokens // kpool pools then
            # expand each pool back to its kpool constituent tokens.
            if index_kpool > 1:
                pool_topk = torch.empty(
                    (num_rows, select_k), dtype=torch.int32, device=q_slice_cast.device
                )
                topk_dst = pool_topk
            else:
                topk_dst = topk_indices_buffer[
                    chunk.token_start : chunk.token_end, :topk_tokens
                ]

            if topk_result is not None:
                topk_dst.copy_(topk_result)
            elif logits is not None and logits.shape[1] == 0:
                topk_dst.fill_(-1)
            else:
                assert logits is not None
                if (
                    os.environ.get("VLLM_GFX906_TOPK_2048_HIP", "1")[:1] == "1"
                    and select_k == 2048
                    and logits.dtype == torch.float32
                    and logits.stride(1) == 1
                    and hasattr(torch.ops._rocm_C, "top_k_per_row_2048_gfx906")
                ):
                    torch.ops._rocm_C.top_k_per_row_2048_gfx906(
                        logits,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        topk_dst,
                        num_rows,
                        logits.stride(0),
                        logits.stride(1),
                        select_k,
                    )
                else:
                    torch.ops._C.top_k_per_row_prefill(
                        logits,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        topk_dst,
                        num_rows,
                        logits.stride(0),
                        logits.stride(1),
                        select_k,
                    )
            if dcp_world_size > 1:
                assert logits is not None
                _merge_dcp_topk_global(
                    logits,
                    topk_dst,
                    select_k,
                    dcp_rank,
                    dcp_world_size,
                    pool_cp_interleave,
                    row_starts=chunk.cu_seqlen_ks,
                )

            if index_kpool > 1:
                pool_ids = pool_topk.to(torch.int64)
                if positions is not None:
                    # Fused expand-pools + append-tail into one Triton kernel
                    # (replaces ~25 elementwise ops). seq_len is token-granular
                    # (pos+1); the kernel derives pool_len internally.
                    q_seq = (
                        positions[chunk.token_start : chunk.token_end].to(torch.int32)
                        + 1
                    )
                    expanded = kpool_ops.expand_pools_and_append_tail(
                        pool_ids, q_seq, index_kpool
                    )
                else:
                    valid = pool_ids >= 0
                    expanded = kpool_ops.expand_pools_to_tokens(
                        pool_ids, valid, topk_tokens, index_kpool
                    )
                topk_indices_buffer[
                    chunk.token_start : chunk.token_end, : expanded.shape[-1]
                ] = expanded

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache_raw = kv_cache  # raw [num_blocks, block_size, head_dim+4] for writes
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)

        # Update the tail before reading logits; completed pools are compressed
        # into the slot supplied by slot_mapping.
        # Spec verification groups tokens by request and preserves position
        # order so each token is stashed before the next completes its pool.
        # Positions must remain token-granular because the kernel derives the
        # pool phase and tail index from ``pos % kpool``.
        if (
            index_kpool > 1
            and gate_score is not None
            and compress_ape is not None
            and positions is not None
            and not skip_k_cache_insert
        ):
            num_requests = attn_metadata_narrowed.num_decodes
            # Kpool writes must recover the original request grouping after the
            # indexer's flattened decode path. Host metadata avoids a CUDA graph
            # sync when choosing the uniform or padded layout.
            per_req_lens = decode_metadata.per_req_decode_lens
            if per_req_lens is not None:
                use_uniform = (
                    decode_metadata.decode_is_uniform
                    and num_decode_tokens
                    == num_requests * decode_metadata.write_max_decode_len
                )
                group_lens = per_req_lens
                lmax = decode_metadata.write_max_decode_len
            else:
                # Legacy metadata without per-request lens: fall back to the
                # host-side requires_padding flag. Unreached now (per-request
                # lens is always populated for decode), kept defensive.
                use_uniform = not decode_metadata.requires_padding
                group_lens = decode_metadata.decode_lens
                _reject_host_sync_under_capture("decode_lens.max()")
                lmax = int(decode_metadata.decode_lens.max().item())
            if not use_uniform:
                # Non-uniform decode_lens (mixed plain-decode + spec-verify, or
                # a variable MTP-verify batch): scatter actual tokens into a
                # padded [B, lmax] layout. int32 tensors can't go through
                # pack_seq_triton (float/uint8 only). The scatter indices are
                # shared by all five scatters below (and the tail slot one).
                scatter_idx = _build_decode_scatter_indices(
                    group_lens, num_requests, num_decode_tokens
                )
                dec_k = _scatter_decode_tokens_by_request(
                    k[:num_decode_tokens], 0, num_requests, lmax, scatter_idx
                )
                dec_gate = _scatter_decode_tokens_by_request(
                    gate_score[:num_decode_tokens],
                    0,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_slot = _scatter_decode_tokens_by_request(
                    slot_mapping[:num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_pos = _scatter_decode_tokens_by_request(
                    positions[:num_decode_tokens].to(torch.int32),
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                next_n = num_decode_tokens // num_requests
                shape2 = (num_requests, next_n)
                dec_k = k[:num_decode_tokens].view(*shape2, head_dim)
                dec_gate = gate_score[:num_decode_tokens].view(*shape2, head_dim)
                dec_slot = slot_mapping[:num_decode_tokens].view(shape2)
                dec_pos = positions[:num_decode_tokens].to(torch.int32).view(shape2)
            tail_meta = (
                attn_metadata.get(_resolve_layer_name(tail_prefix))
                if tail_prefix is not None
                else None
            )
            # Paged tail cache replaces the transient _DECODE_TAIL ring. Group
            # the tail group's token-granular slot_mapping per-request, mirroring
            # dec_slot / dec_pos, so the kernel gets each request's current-token
            # tail slot (block * kpool + pos % kpool).
            if tail_meta is not None:
                assert isinstance(tail_meta, DeepseekV32IndexerMetadata)
            if tail_meta is None or tail_kv_cache is None:
                dec_tail_slot = None
            elif not use_uniform:
                dec_tail_slot = _scatter_decode_tokens_by_request(
                    tail_meta.slot_mapping[:num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                dec_tail_slot = tail_meta.slot_mapping[:num_decode_tokens].view(shape2)
            # The compress kernel writes the raw fp8 cache (not the quant view);
            # pass the underlying kv_cache, not kv_cache_quant_view.
            if dec_tail_slot is not None:
                # Single batched launch over [num_requests, next_n] replaces the
                # per-token sequential loop. The kernel iterates each request's
                # tokens in position order internally, preserving the
                # pool-completion read-after-stash dependency that the loop
                # provided. Inputs are already grouped per request (uniform:
                # view; non-uniform: _scatter_decode_tokens_by_request padded to
                # [B, lmax]) — no per-token .contiguous() copies needed.
                kpool_ops.kpool_decode_update_and_maybe_write_cache_batched(
                    kv_cache_raw,
                    tail_kv_cache,
                    dec_tail_slot,
                    dec_k,
                    dec_gate,
                    compress_ape,
                    dec_slot,
                    dec_pos,
                    index_kpool,
                    head_dim,
                    round_scale=(scale_fmt is not None),
                )
        if current_platform.is_cuda_alike() and _fill_short_decode_causal_indices(
            topk_indices_buffer,
            positions,
            num_decode_tokens,
            attn_metadata_narrowed.max_seq_len,
            topk_tokens,
        ):
            _trace_short_decode_indices(
                topk_indices_buffer, positions, num_decode_tokens, topk_tokens
            )
            return topk_indices_buffer
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # Padding also covers short chunked prefills classified as decode.
            # MXFP4 uses zero-byte padding so padded slots dequantize to zero.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
            padded_weights = pack_seq_triton(
                weights[:num_decode_tokens], decode_lens, pad_value=0
            ).reshape(-1, *weights.shape[1:])
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
            padded_weights = weights[:num_decode_tokens]
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_fp8_paged_mqa_logits,
        )

        assert padded_q_scale is None
        logits = rocm_fp8_paged_mqa_logits(
            padded_q_quant_cast,
            kv_cache,
            padded_weights[:num_padded_tokens],
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=max_pool_len,
        )
        _dump_indexer_reference(
            k_cache_prefix,
            padded_q_quant_cast,
            padded_weights[:num_padded_tokens],
            logits,
            kv_cache,
            seq_lens,
            decode_metadata.block_table,
            index_kpool,
            max_pool_len,
        )
        num_rows = logits.shape[0]
        # kpool: logits are pool-granular -> select topk_tokens//kpool pools,
        # then expand each pool back to its kpool tokens.
        select_k = topk_tokens // index_kpool if index_kpool > 1 else topk_tokens
        if index_kpool > 1:
            pool_topk = torch.empty(
                (num_rows, select_k), dtype=torch.int32, device=logits.device
            )
            topk_dst = pool_topk
        else:
            topk_dst = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        full_cudagraph = (
            get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        )
        if full_cudagraph:
            topk_max_seq_len = max_pool_len * index_kpool
        else:
            topk_max_seq_len = attn_metadata_narrowed.max_seq_len

        resolved_backend = _kpool_decode_topk_backend(
            topk_backend,
            num_rows=num_rows,
            max_valid_seq_len=cdiv(topk_max_seq_len, index_kpool),
            select_k=select_k,
            index_kpool=index_kpool,
            full_cudagraph=full_cudagraph,
        )
        get_indexer_topk(resolved_backend)(
            logits,
            seq_lens,
            next_n,
            topk_dst,
            select_k,
            topk_max_seq_len,
        )
        if dcp_world_size > 1:
            _merge_dcp_topk_global(
                logits,
                topk_dst,
                select_k,
                dcp_rank,
                dcp_world_size,
                pool_cp_interleave,
            )

        # Resolve to token-level indices in the output buffer.
        if index_kpool > 1:
            pool_ids = pool_topk.to(torch.int64)
            n = pool_topk.shape[0]
            # Decode seq_lens are pool-granular; recover token lengths from
            # positions using the padded [B, next_n] row layout when needed.
            if positions is not None:
                dec_seq = _decode_topk_seq_lens(
                    positions,
                    decode_lens,
                    num_decode_tokens,
                    batch_size,
                    next_n,
                    decode_metadata.requires_padding,
                )
            else:
                dec_seq = decode_metadata.seq_lens[:n]
                if dec_seq.ndim == 2:
                    dec_seq = dec_seq[:, -1]
                dec_seq = dec_seq.to(torch.int32)
            out = kpool_ops.expand_pools_and_append_tail(pool_ids, dec_seq, index_kpool)
        else:
            out = topk_dst

        if decode_metadata.requires_padding:
            # Drop padded query rows introduced by the next_n padding above.
            out = unpack_seq_triton(
                out.reshape(batch_size, -1, out.shape[-1]), decode_lens
            )
        _dump_kpool_topk(logits, pool_topk, out, select_k, index_kpool, dec_seq)
        patched = _sticky_selection(out, dec_seq, topk_indices_buffer.shape[1])
        patched = _force_selection_ranges(patched, dec_seq)
        topk_indices_buffer[: patched.shape[0], : patched.shape[-1]] = patched

    return topk_indices_buffer


# Prototype: VLLM_GFX906_TOPK_STICKY=1 (file form: ..._STICKY_FILE)
#
# "Freeze the retrieved evidence, keep a rolling recent window" instead of
# re-deriving the whole top-k against a drifting decode query.
#
# WHAT IT IS FOR (read this before quoting any result)
#   It is first a CONTROL CONDITION. Measured 2026-11-30: the per-step selection is
#   faithful (pool_topk == exact top-select_k of the pool logits, every step) but
#   not stable -- on a 13,460-token prompt the two passages answering the question
#   were fully selected at step 0, partial by step 3, and absent from step 4 on,
#   on a run that answered wrong. Freezing the evidence makes "the evidence is in
#   the window at every step" true, which is the single variable the drift
#   hypothesis says matters. If errors collapse -> drift is causal and this is a
#   fix. If they persist -> presence is not sufficient, the failure is in the
#   binding itself, and this becomes the diagnostic that excluded the alternative.
#
# WHY IT IS CAPTURABLE
#   The first version did `int(dec_seq[r])`, a host sync, so it needed
#   --enforce-eager and cost ~15-20 s/request to measure. This version keeps all
#   state on device and touches no host scalar, so it is recorded into the decode
#   CUDA graph like any other op. State: a frozen [rows, ev] id block plus the last
#   sequence length seen per row; a row whose sequence length DROPS is a new
#   request and rebuilds its frozen block.
#
# WHY THE SPLIT EXISTS
#   Freezing the whole buffer also freezes the tail, removing the model's view of
#   its own recent tokens: measured 16/60 (27%) versus 56/60 baseline. The tail is
#   therefore always rebuilt from the current sequence length.
_STICKY_TAIL_DEFAULT = 128
_STATE = {"frozen": None, "last_seq": None, "was_on": False}
_FORCE_RANGES_CACHE = {"path": None, "mtime_ns": None, "ranges": None}
_SHORT_TRACE_DONE = False


def _trace_short_decode_indices(buffer, positions, num_decode_tokens, width):
    """Check the short-decode causal-buffer invariant when explicitly enabled."""
    import os

    global _SHORT_TRACE_DONE
    if os.environ.get("VLLM_GFX906_SPARSE_INDEX_TRACE") != "1":
        return
    # A single representative call per worker is enough to catch stale rows;
    # checking every layer would only add synchronization and log volume.
    if _SHORT_TRACE_DONE:
        return
    _SHORT_TRACE_DONE = True
    n = min(num_decode_tokens, buffer.shape[0], positions.shape[0])
    if n <= 0:
        return
    pos = positions[:n].to(torch.int32)
    cols = torch.arange(width, device=buffer.device, dtype=torch.int32)
    expected = torch.where(cols[None, :] <= pos[:, None], cols[None, :], -1)
    actual = buffer[:n, :width].to(torch.int32)
    mismatch = (actual != expected).any(dim=1)
    print(
        "[short-index-trace] n=%d width=%d positions=%s mismatch=%s "
        "rows=%s" % (
            n,
            width,
            pos[: min(n, 8)].tolist(),
            mismatch.tolist(),
            actual[: min(n, 2), : min(width, 16)].tolist(),
        ),
        file=__import__("sys").stderr,
        flush=True,
    )


def _force_selection_ranges(out, dec_seq):
    """Debug-only: force specified logical token ranges into every row.

    The file contains JSON ``[[start, end], ...]`` ranges, with an exclusive
    end.  Forced tokens are placed first, followed by the normal selection
    with duplicates removed.  This deliberately runs after sticky selection so
    it can be combined with the rolling-tail control.  It is an intervention,
    not a serving policy: file I/O and host-side range construction are
    acceptable only for the explicit debug experiment (normally eager).
    """
    import json
    import os

    path = os.environ.get("VLLM_GFX906_TOPK_FORCE_RANGES_FILE")
    if not path:
        return out
    try:
        st = os.stat(path)
    except OSError:
        return out
    cache = _FORCE_RANGES_CACHE
    if cache["path"] != path or cache["mtime_ns"] != st.st_mtime_ns:
        try:
            raw = json.loads(open(path, encoding="utf-8").read())
            ranges = [(int(a), int(b)) for a, b in raw]
            ranges = [(a, b) for a, b in ranges if b > a]
        except (OSError, ValueError, TypeError):
            ranges = []
        cache.update(path=path, mtime_ns=st.st_mtime_ns, ranges=ranges)
    ranges = cache.get("ranges") or []
    if not ranges:
        return out

    rows, width = out.shape
    # This is intentionally a small, readable debug implementation.  The
    # production path never enters it, and the experiment uses --enforce-eager.
    forced = []
    for a, b in ranges:
        forced.extend(range(max(a, 0), b))
    forced = list(dict.fromkeys(forced))
    result = torch.full_like(out, -1)
    for r in range(rows):
        seq = int(dec_seq.reshape(-1)[r].item())
        chosen = [p for p in forced if p < seq]
        seen = set(chosen)
        for value in out[r].tolist():
            value = int(value)
            if 0 <= value < seq and value not in seen:
                chosen.append(value)
                seen.add(value)
            if len(chosen) >= width:
                break
        if chosen:
            result[r, : min(len(chosen), width)] = torch.tensor(
                chosen[:width], dtype=out.dtype, device=out.device
            )
    if not cache.get("logged"):
        print(
            f"[force-selection] engaged: ranges={ranges} width={width} rows={rows}",
            file=__import__("sys").stderr,
            flush=True,
        )
        cache["logged"] = True
    return result


def _sticky_on():
    import os

    if os.environ.get("VLLM_GFX906_TOPK_STICKY") == "1":
        return True
    path = os.environ.get("VLLM_GFX906_TOPK_STICKY_FILE")
    return bool(path) and os.path.exists(path)


def _sticky_selection(out, dec_seq, width):
    import os

    on = _sticky_on()
    if not on:
        _STATE["was_on"] = False
        return out
    if not _STATE.get("logged"):
        _STATE["logged"] = True
        print(f"[sticky] engaged: width={width} tail={int(os.environ.get('VLLM_GFX906_TOPK_STICKY_TAIL', str(_STICKY_TAIL_DEFAULT)))} rows={out.shape[0]}",
              file=__import__("sys").stderr, flush=True)
    if not _STATE["was_on"]:
        # mode just turned on: drop any evidence from a previous request so an
        # interleaved A/B cannot leak one request's selection into the next
        _STATE.update(frozen=None, last_seq=None)
        _STATE["was_on"] = True
    tail = int(os.environ.get("VLLM_GFX906_TOPK_STICKY_TAIL", str(_STICKY_TAIL_DEFAULT)))
    ev = max(width - tail, 0)
    rows = out.shape[0]
    sel = torch.full((rows, ev), -1, dtype=out.dtype, device=out.device)
    take = min(out.shape[1], ev)
    sel[:, :take] = out[:, :take]
    if _STATE["frozen"] is None or _STATE["frozen"].shape[0] < rows:
        _STATE["frozen"] = torch.full(
            (rows, ev), -1, dtype=out.dtype, device=out.device)
        _STATE["last_seq"] = torch.zeros(
            (rows,), dtype=torch.int32, device=out.device)
    frozen = _STATE["frozen"][:rows]
    last = _STATE["last_seq"][:rows]
    seq = dec_seq.reshape(-1)[:rows].to(last.dtype)
    keep = ~(seq < last)                     # length dropped => new request
    frozen.copy_(torch.where(keep.unsqueeze(1), frozen, sel))
    _STATE["last_seq"][:rows] = torch.maximum(last, seq)
    n_tail = min(tail, width - ev)
    if n_tail <= 0:
        return torch.cat([frozen, frozen[:, :0]], dim=1)[:, :width]
    s = seq.to(out.dtype)
    base = (s - n_tail).clamp_min(0).unsqueeze(1)
    offs = torch.arange(n_tail, dtype=out.dtype, device=out.device).unsqueeze(0)
    hi = (s - 1).clamp_min(0).unsqueeze(1)
    tailpos = (base + offs).clamp_max(hi)
    return torch.cat([frozen, tailpos], dim=1)[:, :width]


_KP_DUMP_STATE = {"n": 0}
_INDEXER_REF_STATE = {"n": 0}
_KPOOL_INPUT_STATE = {"n": 0}


def _dump_kpool_inputs(k, gate_score, ape, phase, layer_name, pool_size):
    """Save one raw kpool input bundle for an independent compression check."""
    import os

    outdir = os.environ.get("VLLM_GFX906_DUMP_KPOOL_INPUTS")
    if not outdir or _KPOOL_INPUT_STATE["n"] >= int(
        os.environ.get("VLLM_GFX906_DUMP_KPOOL_STEPS", "1")
    ):
        return
    _KPOOL_INPUT_STATE["n"] += 1
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"kpool_{_KPOOL_INPUT_STATE['n']}_{phase}.pt")
    torch.save({
        "layer": str(layer_name),
        "phase": phase,
        "k": k.detach().cpu(),
        "gate_score": gate_score.detach().cpu(),
        "ape": ape.detach().float().cpu(),
        "pool_size": int(pool_size),
    }, path)
    print(f"[kpool-inputs] saved {path} k={tuple(k.shape)}", file=__import__("sys").stderr, flush=True)


def _dump_indexer_reference(
    layer_name,
    q_quant,
    weights,
    logits,
    kv_cache,
    seq_lens,
    block_table,
    index_kpool,
    max_pool_len,
):
    """Save one decode-logit input bundle for an offline FP32 comparison.

    This is deliberately opt-in and eager-only.  It saves the complete local
    quantized index cache because page metadata differs between backends and a
    self-contained dump is more useful than a fragile reconstruction of the
    page addressing object.
    """
    import os

    outdir = os.environ.get("VLLM_GFX906_DUMP_INDEXER_REF")
    if not outdir or _INDEXER_REF_STATE["n"] >= int(
        os.environ.get("VLLM_GFX906_DUMP_INDEXER_REF_STEPS", "1")
    ):
        return
    _INDEXER_REF_STATE["n"] += 1
    os.makedirs(outdir, exist_ok=True)
    rank = os.environ.get("VLLM_TP_RANK", "unknown")
    safe = str(layer_name).replace("/", "_").replace(".", "_")
    path = os.path.join(outdir, f"ref_{rank}_{_INDEXER_REF_STATE['n']}_{safe}.pt")
    payload = {
        "layer": str(layer_name),
        "rank": rank,
        "index_kpool": int(index_kpool),
        "max_pool_len": int(max_pool_len),
        "q_quant": q_quant.detach().cpu(),
        "weights": weights.detach().float().cpu(),
        "logits": logits.detach().float().cpu(),
        "kv_cache": kv_cache.detach().cpu(),
        "seq_lens": seq_lens.detach().to(torch.int32).cpu(),
        "block_table": block_table.detach().to(torch.int32).cpu(),
    }
    torch.save(payload, path)
    print(
        f"[indexer-ref] saved {path} layer={layer_name} "
        f"q={tuple(q_quant.shape)} logits={tuple(logits.shape)} "
        f"cache={tuple(kv_cache.shape)}",
        file=__import__("sys").stderr,
        flush=True,
    )


def _dump_kpool_topk(logits, pool_topk, out, select_k, index_kpool, dec_seq):
    """Diagnostic dump of the GLM kpool decode selection (VLLM_GFX906_DUMP_TOPK).

    Selection here is POOL-granular: `select_k` pools of `index_kpool` tokens are
    chosen from `logits`, then expanded to token ids and a tail appended. Two
    things have never been checked on this path:

      * is `pool_topk` actually the top-`select_k` of `logits` (the top-k op, not
        just the logits kernel, which is verified separately against float64);
      * is `out` exactly that expansion (no dropped pool, no duplicated token,
        tail present, count == select_k*index_kpool + tail).

    Under CUDA graphs this Python body only runs at capture time, so an arm that
    uses this must also run --enforce-eager.
    """
    import os

    outdir = os.environ.get("VLLM_GFX906_DUMP_TOPK")
    if not outdir:
        return
    steps = int(os.environ.get("VLLM_GFX906_DUMP_TOPK_STEPS", "12"))
    n = _KP_DUMP_STATE["n"]
    if n >= steps:
        return
    _KP_DUMP_STATE["n"] = n + 1
    try:
        os.makedirs(outdir, exist_ok=True)
        torch.save(
            {
                "step": n,
                "logits": logits.detach().float().cpu(),
                "pool_topk": pool_topk.detach().to(torch.int32).cpu(),
                "out": out.detach().to(torch.int32).cpu(),
                "select_k": int(select_k),
                "index_kpool": int(index_kpool),
                "dec_seq": dec_seq.detach().to(torch.int32).cpu(),
            },
            os.path.join(outdir, f"step{n:03d}.pt"),
        )
    except Exception as exc:
        print(f"[dump-kpool] step {n} failed: {exc}", flush=True)


@CustomOp.register("sparse_attn_indexer_kpool")
class SparseAttnIndexerKpool(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_pool_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        tail_cache=None,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.tail_cache = tail_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_pool_len = max_pool_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        cfg = get_current_vllm_config_or_none()
        self.topk_backend = (
            cfg.kernel_config.sparse_indexer_topk_backend if cfg is not None else "auto"
        )
        _parallel = cfg.parallel_config if cfg is not None else None
        self._parallel_config = _parallel
        self._cp_kv_cache_interleave_size: int | None = None
        self.dcp_world_size = 1
        self.dcp_rank = 0
        if _parallel is not None and _parallel.decode_context_parallel_size > 1:
            if _parallel.prefill_context_parallel_size > 1:
                raise NotImplementedError(
                    "SparseAttnIndexerKpool on ROCm does not support PCP+DCP."
                )
            self.dcp_world_size = _parallel.decode_context_parallel_size
            self.dcp_rank = get_dcp_group().rank_in_group

    @property
    def cp_kv_cache_interleave_size(self) -> int:
        if self.dcp_world_size == 1:
            return 1
        if self._cp_kv_cache_interleave_size is None:
            assert self._parallel_config is not None
            value = self._parallel_config.cp_kv_cache_interleave_size
            if isinstance(get_forward_context().attn_metadata, dict):
                self._cp_kv_cache_interleave_size = value
            return value
        return self._cp_kv_cache_interleave_size

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor | None = None,
        compress_ape: torch.Tensor | None = None,
        index_kpool: int = 1,
        positions: torch.Tensor | None = None,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        if not rocm_aiter_ops.is_enabled():
            # gfx906 (CDNA1) has no AITER. The kpool>1 path below degrades to
            # torch / in-tree Triton fallbacks (fp8_mqa_logits_torch,
            # deep_select_topk) -- opt in via VLLM_GLM5NEXT_DSA_FORCE=1. The
            # index_kpool<=1 path calls an AITER-only op and still can't run.
            # See docs/gfx906/plan-glm5-dsa-gfx906.md.
            if index_kpool <= 1 or not envs.VLLM_GLM5NEXT_DSA_FORCE:
                raise RuntimeError(
                    "Sparse attention indexer ROCm path is only supported on AITER. "
                    "Please enable aiter with VLLM_ROCM_USE_AITER=1"
                )
        if index_kpool <= 1:
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_pool_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
            )
        return sparse_attn_indexer_kpool(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_quant,
            None,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_pool_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_fp4_cache,
            gate_score,
            compress_ape,
            index_kpool,
            positions,
            self.tail_cache.kv_cache if self.tail_cache is not None else None,
            self.tail_cache.prefix if self.tail_cache is not None else None,
            self.topk_backend,
            self.dcp_rank,
            self.dcp_world_size,
            self.cp_kv_cache_interleave_size,
        )

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor | None = None,
        compress_ape: torch.Tensor | None = None,
        index_kpool: int = 1,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_hip(
            hidden_states,
            q_quant,
            k,
            weights,
            gate_score=gate_score,
            compress_ape=compress_ape,
            index_kpool=index_kpool,
            positions=positions,
        )
