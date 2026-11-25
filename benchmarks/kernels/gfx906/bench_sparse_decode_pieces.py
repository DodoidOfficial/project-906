#!/usr/bin/env python3
"""Where does a gfx906 SPARSE decode step actually go, piece by piece, vs context?

Motivation. Served TPOT at 32k is 147.91 ms/token with accept_len 1.447, i.e. ~214 ms per
decode step, while the pieces we can price offline add up to ~15 ms (indexer logits ~1.18
ms/layer x 11 sparse layers, sparse attention ~2 ms). A HIP-API census says the host is not
the problem (median launch 1.82 us, 31 syncs for 0.9 ms total) and that the scary launch
tail is lazy code-object loading, which is a once-per-process cost, not a per-step one. So
~200 ms/step is unattributed, and "the GPUs are busy with something" is not an answer.

This measures the decode-path pieces the way the production code calls them, swept over
context, at GLM-5.3-Flash scale rather than the correctness test's tiny scale:

  indexer top-k   torch.ops._C.top_k_per_row_prefill over [rows, ctx] fp32 logits
  index convert   triton_convert_req_index_to_global_index, topk=2048
  gather + cast   kv_rows.index_select(...).to(q.dtype)   (the compact pool build)
  whole forward   Gfx906MLASparseImpl.forward_mqa (convert + gather + decode attention)

Read it as: multiply the per-layer numbers by the 11 sparse layers (the other 34 layers are
KDA linear attention and run no indexer), then compare against the ~214 ms step. A piece
that scales with ctx is a candidate for the degradation you see from cold to 32k; a piece
that stays flat is not.

Assumed shapes are printed and labelled, because they change the linear terms: kv_lora
head dim D and head count H are not read from the checkpoint here. Cost is linear in both,
so a wrong D or H rescales the columns without changing which rows grow with context.

Run: .venv/bin/python benchmarks/kernels/gfx906/bench_sparse_decode_pieces.py
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

BLOCK = 128          # production block size for this backend
TOPK = 2048          # index_topk from the checkpoint config
LAYERS = 11          # deepseek_sparse_attention layers of 45


def timeit(fn, reps: int, warm: int) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    best = float("inf")
    for _ in range(max(1, reps // 3)):
        ev0.record()
        for _ in range(3):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        best = min(best, ev0.elapsed_time(ev1) / 3.0)
    return best * 1000.0  # us


def build(ctx: int, rows: int, D: int, H: int, device):
    pages = max(1, (ctx + BLOCK - 1) // BLOCK)
    kv = torch.randn(pages, BLOCK, D, dtype=torch.float16, device=device)
    q = torch.randn(rows, H, D, dtype=torch.float16, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)
    # Logical token ids in [0, ctx), padded to TOPK with -1 when ctx < TOPK.
    n_sel = min(ctx, TOPK)
    sel = torch.randperm(ctx, device=device)[:n_sel].to(torch.int32)
    topk_logical = torch.full((rows, TOPK), -1, dtype=torch.int32, device=device)
    topk_logical[:, :n_sel] = sel
    return kv, q, block_table, topk_logical


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 8192, 32768])
    ap.add_argument("--rows", type=int, default=3, help="decode rows/step (1 target + MTP)")
    ap.add_argument("--D", type=int, default=576, help="ASSUMED kv_lora_rank + rope")
    ap.add_argument("--H", type=int, default=64, help="ASSUMED attention head count")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--warm", type=int, default=4)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    print(f"rows={a.rows} TOPK={TOPK} BLOCK={BLOCK} D={a.D} (assumed) H={a.H} (assumed) "
          f"sparse layers={LAYERS}")
    print(f"{'ctx':>7} {'top-k':>10} {'convert':>10} {'gather+cast':>12} "
          f"{'fwd_mqa':>10} {'x11 layers':>11}")
    for ctx in a.ctx:
        kv, q, bt, tl = build(ctx, a.rows, a.D, a.H, dev)
        from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
            Gfx906MLASparseImpl,
        )
        from vllm.v1.attention.backends.mla.sparse_utils import (
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
        )

        kv_rows, stride_rows = flat_kv_row_view(kv, BLOCK)

        # --- piece 1: the indexer's top-k over the full-context logits -------------
        logits = torch.randn(a.rows, ctx, dtype=torch.float32, device=dev)
        ks = torch.zeros(a.rows, dtype=torch.int32, device=dev)
        ke = torch.full((a.rows,), ctx, dtype=torch.int32, device=dev)
        dst = torch.empty((a.rows, TOPK), dtype=torch.int32, device=dev)
        t_topk = timeit(lambda: torch.ops._C.top_k_per_row_prefill(
            logits, ks, ke, dst, a.rows, logits.stride(0), logits.stride(1), TOPK),
            a.reps, a.warm)

        # --- piece 2: logical -> physical row ids ---------------------------------
        import sys

        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                         "../../..")))
        from tests.gfx906_sparse_mla_decode import _metadata  # the real metadata builder

        md = _metadata(a.rows, TOPK, bt, dev)
        md.block_size = BLOCK
        t_conv = timeit(lambda: triton_convert_req_index_to_global_index(
            md.req_id_per_token[:a.rows], md.block_table, tl,
            BLOCK_SIZE=BLOCK, BLOCK_STRIDE_ROWS=stride_rows,
            NUM_TOPK_TOKENS=TOPK, return_valid_counts=True), a.reps, a.warm)

        # --- piece 3: the compact pool build (gather + dtype cast) ----------------
        idx = tl.long().clamp_(0, kv_rows.shape[0] - 1)

        def gather():
            return kv_rows.index_select(0, idx.reshape(-1)).to(q.dtype)

        t_gath = timeit(gather, a.reps, a.warm)

        # --- whole forward_mqa ----------------------------------------------------
        impl = object.__new__(Gfx906MLASparseImpl)
        impl.kv_lora_rank = a.D
        impl.scale = 1.0 / math.sqrt(a.D)
        impl.topk_indices_buffer = tl
        t_fwd = timeit(lambda: impl.forward_mqa(q, kv, md, None), a.reps, a.warm)

        print(f"{ctx:>7} {t_topk:>10.1f} {t_conv:>10.1f} {t_gath:>12.1f} "
              f"{t_fwd:>10.1f} {t_fwd * LAYERS:>9.1f}ms")
        del kv, q, logits, kv_rows
        torch.cuda.empty_cache()
    print(f"\ncompare against ~214 ms/step served at 32k (TPOT 147.91 ms x accept_len 1.447)."
          f"\nindexer logits (measured separately): 1.18 ms/layer at 32k -> "
          f"{1.18 * LAYERS:.1f} ms/step for all 11 layers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
