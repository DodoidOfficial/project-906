# SPDX-License-Identifier: Apache-2.0
"""Reference streaming MQA-logits -> top-k selection for gfx906 prefill.

This module intentionally contains no custom op and is not wired into serving yet.
It is the correctness reference for the planned fused HIP implementation: score K
in sequence tiles, retain only bounded candidates, and never materialize [M, T]
logits.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch


def streaming_mqa_topk_enabled() -> bool:
    """Whether the eager contiguous-prefill prototype is requested."""
    return os.environ.get("VLLM_GFX906_STREAMING_MQA_TOPK", "0") == "1"


def streaming_mqa_topk_hip(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Call the fused gfx906 HIP op after narrowing FP8 inputs to FP16.

    The current HIP kernel intentionally accepts FP16 because gfx906 has no
    native FP8 arithmetic. This adapter is a bridge for correctness and
    integration; the eventual optimized kernel should fuse the narrowing or
    consume the already-narrowed workspace without an extra full-K copy.
    """
    if not hasattr(torch.ops._rocm_C, "mqa_logits_topk_gfx906"):
        raise RuntimeError("gfx906 streaming MQA/top-k HIP op is not built")
    q16 = q.to(torch.float16).contiguous() if q.dtype != torch.float16 else q.contiguous()
    k16 = k.to(torch.float16).contiguous() if k.dtype != torch.float16 else k.contiguous()
    return torch.ops._rocm_C.mqa_logits_topk_gfx906(
        q16,
        k16,
        k_scale.reshape(-1).to(torch.float32).contiguous(),
        weights.to(torch.float32).contiguous(),
        row_starts.contiguous(),
        row_ends.contiguous(),
        int(topk),
    )


def streaming_mqa_topk_two_pass_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    logits_fn: Callable,
    *,
    tile_size: int = 1024,
    local_k: int = 64,
) -> torch.Tensor:
    """Two-pass reference: bounded tile candidates, then one final merge.

    This models the intended HIP architecture while remaining a simple oracle:
    pass one stores only ``local_k`` candidates per row/tile; pass two merges the
    bounded candidate workspace. It never retains a dense logits matrix.
    """
    rows, total = q.shape[0], k.shape[0]
    starts = row_starts.to(device=q.device, dtype=torch.int64)
    ends = row_ends.to(device=q.device, dtype=torch.int64)
    tiles = (total + tile_size - 1) // tile_size
    values = torch.full((rows, tiles, local_k), -float("inf"), device=q.device)
    indices = torch.full((rows, tiles, local_k), -1, dtype=torch.int64, device=q.device)
    for tile_id in range(tiles):
        lo, hi = tile_id * tile_size, min((tile_id + 1) * tile_size, total)
        rs = (starts - lo).clamp(0, hi - lo).to(torch.int32)
        re = (ends - lo).clamp(0, hi - lo).to(torch.int32)
        logits = logits_fn(q, (k[lo:hi], k_scale[lo:hi]), weights, rs, re)
        take = min(local_k, hi - lo)
        v, ix = torch.topk(logits, take, dim=1, sorted=False)
        valid = (ix >= rs[:, None]) & (ix < re[:, None])
        values[:, tile_id, :take] = v.masked_fill(~valid, -float("inf"))
        indices[:, tile_id, :take] = (ix + lo).masked_fill(~valid, -1).to(torch.int64)
    flat_v = values.reshape(rows, -1)
    flat_i = indices.reshape(rows, -1)
    take = min(topk, flat_v.shape[1])
    v, order = torch.topk(flat_v, take, dim=1, sorted=True)
    del v
    return torch.gather(flat_i, 1, order).to(torch.int32)


def streaming_mqa_topk_from_logits_tiles(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    logits_fn: Callable,
    *,
    tile_size: int = 1024,
) -> torch.Tensor:
    """Eager prototype using the existing MQA logits op one K tile at a time.

    This is intentionally a correctness/memory prototype, not a performance
    implementation: it launches one existing logits operation per sequence tile
    and merges bounded candidates with PyTorch. The eventual fused HIP op can use
    this function's output contract and tile-coordinate semantics.
    """
    if tile_size <= 0 or topk < 0:
        raise ValueError("tile_size must be positive and topk non-negative")
    rows = q.shape[0]
    starts = row_starts.to(device=q.device, dtype=torch.int64)
    ends = row_ends.to(device=q.device, dtype=torch.int64)
    total = k.shape[0]
    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=q.device)
    out_val = torch.full((rows, topk), -float("inf"), dtype=torch.float32, device=q.device)
    if topk == 0 or total == 0:
        return out_idx

    for tile_start in range(0, total, tile_size):
        tile_end = min(tile_start + tile_size, total)
        # Convert global row bounds to this tile's local logits coordinates.
        local_start = (starts - tile_start).clamp(0, tile_end - tile_start).to(torch.int32)
        local_end = (ends - tile_start).clamp(0, tile_end - tile_start).to(torch.int32)
        logits = logits_fn(
            q,
            (k[tile_start:tile_end], k_scale[tile_start:tile_end]),
            weights,
            local_start,
            local_end,
        )
        tile_n = tile_end - tile_start
        take = min(topk, tile_n)
        tile_val, tile_local = torch.topk(logits, take, dim=1, sorted=False)
        tile_idx = tile_local.to(torch.int64) + tile_start
        valid = (tile_local >= local_start[:, None]) & (tile_local < local_end[:, None])
        tile_val = tile_val.masked_fill(~valid, -float("inf"))
        tile_idx = tile_idx.masked_fill(~valid, -1)
        cand_val = torch.cat((out_val, tile_val.float()), dim=1)
        cand_idx = torch.cat((out_idx.to(torch.int64), tile_idx), dim=1)
        merged_val, order = torch.topk(cand_val, topk, dim=1, sorted=True)
        out_val = merged_val
        out_idx = torch.gather(cand_idx, 1, order).to(torch.int32)
    return out_idx


def streaming_mqa_topk_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Return row-local top-k token positions without a dense logits matrix.

    Args:
        q: ``[rows, heads, head_dim]`` query vectors.
        k: ``[tokens, head_dim]`` contiguous gathered index-K vectors.
        weights: ``[rows, heads]`` MQA head weights.
        row_starts/row_ends: half-open token ranges into ``k`` for each row.
        topk: Number of token positions returned per row.
        chunk_size: Maximum K sequence tile scored at once.

    Returns:
        ``int32 [rows, topk]`` global token positions. Positions beyond a row's
        valid range are ``-1``. Values are ordered by decreasing score, matching
        the useful contract of the existing prefill top-k path; ties have no
        promised ordering.

    This is deliberately a PyTorch reference, suitable for CPU tests and replay
    dumps. It is not intended to be fast and must not be used as a production
    fallback on gfx906.
    """
    if q.ndim != 3 or k.ndim != 2 or weights.ndim != 2:
        raise ValueError("q=[M,H,D], k=[T,D], weights=[M,H] are required")
    rows, heads, dim = q.shape
    if k.shape[1] != dim or weights.shape != (rows, heads):
        raise ValueError("incompatible q/k/weights shapes")
    if row_starts.numel() != rows or row_ends.numel() != rows:
        raise ValueError("one start/end bound is required per row")
    if topk < 0 or chunk_size <= 0:
        raise ValueError("topk must be non-negative and chunk_size must be positive")
    if topk == 0:
        return torch.empty((rows, 0), dtype=torch.int32, device=q.device)

    starts = row_starts.to(device=q.device, dtype=torch.int64)
    ends = row_ends.to(device=q.device, dtype=torch.int64)
    if torch.any(starts < 0) or torch.any(ends < starts) or torch.any(ends > k.shape[0]):
        raise ValueError("row bounds must be half-open ranges inside k")

    output = torch.full((rows, topk), -1, dtype=torch.int32, device=q.device)
    for row in range(rows):
        start = int(starts[row].item())
        end = int(ends[row].item())
        if end <= start:
            continue

        # Keep only top-k candidates from each sequence tile. The candidate set
        # is sufficient because no discarded tile element can outrank the tile's
        # retained top-k elements in the final union.
        candidate_values = []
        candidate_indices = []
        weighted_q = q[row] * weights[row].unsqueeze(-1)
        for tile_start in range(start, end, chunk_size):
            tile_end = min(tile_start + chunk_size, end)
            scores = torch.matmul(k[tile_start:tile_end], weighted_q.transpose(0, 1)).sum(dim=1)
            take = min(topk, tile_end - tile_start)
            values, indices = torch.topk(scores, take, sorted=False)
            candidate_values.append(values)
            candidate_indices.append(indices.to(torch.int64) + tile_start)

        values = torch.cat(candidate_values)
        indices = torch.cat(candidate_indices)
        take = min(topk, values.numel())
        values, order = torch.topk(values, take, sorted=True)
        del values
        output[row, :take] = indices[order].to(torch.int32)
    return output
