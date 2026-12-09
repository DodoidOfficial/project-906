# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiled top-k for the gfx906 sparse-indexer prefill path.

WHY THIS EXISTS
    The production gfx906 sparse-indexer prefill computes MQA logits for every
    query row against the whole gathered index-K and materialises the result as
    a dense ``[M, N]`` fp32 matrix before the per-row top-k consumes it. At
    M=2048, N=32768 that intermediate is 256 MiB, and it is the dominant memory
    cost of the prefill path on a 32 GiB card that also has to hold weights,
    KV cache and the MTP drafter.

    Measured on this box (H=16, D=128, K=512):

        Triton tiled logits (M=2048, N=32768)   72.45 ms -> 256 MiB output
        native top_k_per_row_prefill on [M,N]    1.20 ms
        MQA scoring itself is NOT the bottleneck; the DENSE OUTPUT is.

    So this module keeps the existing, fast tiled-logits kernel and simply
    never lets a dense ``[M, N]`` exist: the logits are computed in column
    tiles, each tile is reduced to its own top-k candidates by the same native
    kernel production uses, and the candidates are merged into a running
    per-row top-k. The peak logits buffer is ``[M, tile]`` instead of
    ``[M, N]``.

INDEX CONVENTION (verified against the native op, not assumed)
    ``torch.ops._C.top_k_per_row_prefill`` returns ROW-RELATIVE indices
    (relative to ``row_starts``), UNSORTED, with ``-1`` padding for rows
    shorter than k. This module reproduces that convention, so it is a drop-in
    replacement for the dense call in the indexer.

    The ORDER of the returned indices is NOT the same as the dense path's
    order. The selection SET and the selected VALUES are identical; only the
    permutation differs. Callers treat the buffer as a set of attended tokens,
    so the difference is a float summation-order change, not a semantic one.
    Gate on set equality, never on ``torch.equal`` against the dense path.
"""
from __future__ import annotations

import torch


def _dense_topk_reference(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Reference for the native op's exact output convention."""
    rows = logits.shape[0]
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    for r in range(rows):
        lo, hi = int(row_starts[r]), int(row_ends[r])
        if hi <= lo:
            continue
        take = min(topk, hi - lo)
        vals = logits[r, lo:hi]
        idx = torch.topk(vals, take, sorted=False).indices.to(torch.int32)
        out[r, :take] = idx
    return out


def _native_topk_tile(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Per-tile top-k using the same native kernel production uses.

    ``logits`` is ``[M, tile]``; the bounds are tile-LOCAL. The native op
    returns indices relative to ``row_starts``, so the result is tile-local and
    relative to the local row start.
    """
    rows = logits.shape[0]
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    if rows == 0 or topk == 0:
        return out
    torch.ops._C.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        out,
        rows,
        logits.stride(0),
        logits.stride(1),
        topk,
    )
    return out


def tiled_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    logits_fn,
    *,
    tile: int = 4096,
) -> torch.Tensor:
    """Per-row top-k over column tiles, without a dense ``[M, N]`` logits matrix.

    Args:
        q: ``[M, H, D]`` query vectors (already narrowed to the dtype the
            logits kernel wants).
        k: ``[N, D]`` contiguous gathered index-K.
        k_scale: ``[N]`` per-token scale.
        weights: ``[M, H]`` per-head MQA weights.
        row_starts/row_ends: half-open valid K range per row, in the gathered
            K buffer's coordinates.
        topk: number of indices returned per row.
        logits_fn: ``(q, (k_tile, scale_tile), weights, row_starts_local,
            row_ends_local) -> [M, tile] fp32`` -- the existing tiled logits
            kernel, called on one column tile at a time.
        tile: number of K columns scored per call.

    Returns:
        ``int32 [M, topk]`` row-relative indices (relative to ``row_starts``),
        unsorted, ``-1`` padded -- the same convention as
        ``torch.ops._C.top_k_per_row_prefill``.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    rows, tokens = q.shape[0], k.shape[0]
    device = q.device

    if rows == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=device)
    if topk == 0 or tokens == 0:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=device)

    starts = row_starts.to(device=device, dtype=torch.int64)
    ends = row_ends.to(device=device, dtype=torch.int64)

    # Running top-k state, held as (value, absolute token id) pairs. The index
    # conversion to the row-relative convention happens once, at the end.
    best_val = torch.full((rows, topk), -float("inf"), dtype=torch.float32,
                          device=device)
    best_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)

    for tile_start in range(0, tokens, tile):
        tile_end = min(tile_start + tile, tokens)
        width = tile_end - tile_start

        # Row bounds expressed in THIS tile's local coordinates. The logits
        # kernel masks on these, so a row whose range does not intersect the
        # tile contributes nothing.
        local_start = (starts - tile_start).clamp(0, width)
        local_end = (ends - tile_start).clamp(0, width)
        touches = local_end > local_start
        if not bool(touches.any()):
            continue
        safe_start = torch.where(touches, local_start, torch.zeros_like(local_start))
        safe_end = torch.where(touches, local_end, torch.ones_like(local_end))

        logits = logits_fn(
            q,
            (k[tile_start:tile_end], k_scale[tile_start:tile_end]),
            weights,
            safe_start.to(torch.int32),
            safe_end.to(torch.int32),
        )

        # The native tile top-k returns indices relative to the LOCAL row start
        # (verified: out == absolute - row_start). So:
        #   tile_rel          = absolute - safe_start
        #   tile column       = tile_rel + safe_start
        #   global token id   = tile_rel + safe_start + tile_start
        tile_rel = _native_topk_tile(
            logits, safe_start.to(torch.int32), safe_end.to(torch.int32), topk)

        tile_col = tile_rel.to(torch.int64) + safe_start[:, None]
        tile_abs = tile_col + tile_start
        # A row that does not touch this tile must contribute nothing. The
        # native op cannot express an empty range, so such rows are given the
        # placeholder range [0, 1) and masked out here.
        valid = (tile_rel >= 0) & touches[:, None]
        tile_abs = torch.where(valid, tile_abs, torch.full_like(tile_abs, -1))

        # Values of this tile's candidates. The gather index is the TILE COLUMN
        # (relative to the tile, not to the row's start), because `logits` holds
        # only this tile's columns.
        gather_idx = tile_col.clamp(min=0).clamp(max=width - 1)
        tile_val = torch.gather(logits, 1, gather_idx)
        tile_val = tile_val.masked_fill(~valid, -float("inf"))

        # Merge: the global top-k is contained in (running top-k) U (tile top-k),
        # so selecting the top-k of the union is exact. The running values are
        # already the values of the running candidates -- they must NOT be
        # re-derived from the current tile, whose columns do not contain them.
        cand_val = torch.cat((best_val, tile_val), dim=1)
        cand_idx = torch.cat((best_idx.to(torch.int64), tile_abs), dim=1)
        merged_val, order = torch.topk(cand_val, topk, dim=1, sorted=False)
        best_val = merged_val
        best_idx = torch.gather(cand_idx, 1, order).to(torch.int32)
        # A -inf value means "no candidate"; its index must be -1 as well.
        best_idx = torch.where(
            best_val == -float("inf"),
            torch.full_like(best_idx, -1),
            best_idx,
        )

    # Convert absolute token ids to the row-relative convention.
    rel = best_idx.to(torch.int64) - starts[:, None]
    out = torch.where(best_idx >= 0, rel, torch.full_like(rel, -1))
    return out.to(torch.int32)


# ---------------------------------------------------------------------------
# When to take the tiled path.
#
# The tiled path is a MEMORY trade, not a speed win: it costs ~3 % at the
# production shape (74.2 -> 76.4 ms at M=2048, N=32768) and ~9 % with K=2048,
# because each column tile pays a separate PyTorch ``topk`` merge. What it buys
# is a peak logits buffer of ``[M, tile]`` instead of ``[M, N]``.
#
# So a blanket on/off flag is the wrong shape. At short context the dense path
# is faster and the dense buffer is small; at long context the dense buffer is
# the thing that cannot exist. The default is therefore a column threshold.
#
# Dense buffer size is ``rows * cols * 4 B`` (fp32 logits), and the column
# count is NOT the context length: the indexer K is k-pooled 4:1
# (``index_kpool = 4``), so ``cols = context / 4``. Pinned by two served
# observations -- context 14,094 -> cols_max 3,523 (ratio 4.001) and context
# 21,445 -> cols_max 5,361 (ratio 4.000):
#
#     context    cols        dense buffer (rows 2048)
#      65,536    16,384         128 MiB
#     131,072    32,768         256 MiB   <- default threshold
#     524,288   131,072        1.00 GiB
#   1,048,576   262,144        2.00 GiB
#
# The dense path does not scale to long context, but it is a 2 GiB problem at
# 1M rather than the 8 GiB it would be if cols equalled the context.
#
# The boot-time activation budget measured on this box is ~1.46 GiB, of which
# ~1.0 GiB is the MLA chunked-prefill workspace (FINDING-20261209-activation).
# The two are transients in the same forward pass and their co-residency is not
# directly measured, so the threshold is set to keep the dense buffer modest
# (256 MiB) rather than to consume the whole apparent budget: 256 MiB dense +
# 1.0 GiB workspace ~= 1.26 GiB, inside the 1.46 GiB reservation.
#
# 32,768 cols is ~128K context, far above every context this configuration
# serves today (max_model_len 65,536 -> 16,384 cols), so the default resolves
# to DENSE for all current production shapes and served behaviour is unchanged.

#: Take the tiled path above this many columns when the mode is "auto".
DEFAULT_MIN_CTX_COLUMNS = 32_768

_TRUE_TOKENS = ("1", "on", "true", "yes", "always", "tiled")
_FALSE_TOKENS = ("0", "off", "false", "no", "never", "dense")


def tiled_topk_mode() -> str:
    """Resolve VLLM_GFX906_TILED_TOPK to "off" | "on" | "auto".

    Anything unrecognised is treated as "auto" rather than silently becoming
    "off": a typo should not quietly disable a long-context safety path that is
    the only reason a >190K request can run at all. The resolved mode is
    reported by ``describe_decision`` so it can be checked from a served log.
    """
    from vllm import envs

    raw = getattr(envs, "VLLM_GFX906_TILED_TOPK", "auto")
    if isinstance(raw, bool):  # tolerate the old boolean accessor
        return "on" if raw else "off"
    tok = str(raw).strip().lower()
    if tok in _FALSE_TOKENS:
        return "off"
    if tok in _TRUE_TOKENS:
        return "on"
    return "auto"


def min_ctx_columns() -> int:
    from vllm import envs

    try:
        return int(getattr(envs, "VLLM_GFX906_TILED_TOPK_MIN_CTX",
                           DEFAULT_MIN_CTX_COLUMNS))
    except (TypeError, ValueError):
        return DEFAULT_MIN_CTX_COLUMNS


def should_use_tiled_topk(
    n_cols: int,
    n_rows: int,
    use_fp4_cache: bool = False,
    capturing: bool = False,
) -> bool:
    """Whether this prefill chunk should use the tiled top-k.

    ``n_cols`` is the gathered index-K length for the chunk (MQA logits'
    second dimension), ``n_rows`` the chunk's query rows. FP4 cache and
    CUDA-graph capture always take the dense path: FP4 is not wired for the
    tiled route, and during capture the Python-side tiling does not run.
    """
    if use_fp4_cache or capturing:
        return False
    mode = tiled_topk_mode()
    if mode == "off":
        return False
    if mode == "on":
        return True
    return int(n_cols) > min_ctx_columns()


def describe_decision(n_cols: int, n_rows: int, tiled: bool) -> str:
    """One-line description of the decision, for served-path logging."""
    dense_mib = (int(n_rows) * int(n_cols) * 4) / (1024 * 1024)
    return (
        f"path={'tiled' if tiled else 'dense'} mode={tiled_topk_mode()} "
        f"rows={int(n_rows)} cols={int(n_cols)} "
        f"dense_buffer={dense_mib:.1f}MiB "
        f"min_ctx={min_ctx_columns()}"
    )
