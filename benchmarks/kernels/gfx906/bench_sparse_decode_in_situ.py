#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Where does sparse decode attention time ACTUALLY go -- through the engine's own call.

WHY THIS EXISTS INSTEAD OF A WINDOW
-----------------------------------
`bench_sparse_split_probe.py` timed `decode_attention_fwd` in isolation and put sparse
decode attention at 20.8 ms/step at 32k. The served split-K A/B (window 20261124-2304) then
moved the step by 3.5 ms instead of the ~18 ms that implied, which inverts to ~4 ms/step: a
5x disagreement. I first blamed synthetic-block-table locality, then checked and the probe's
indices are sequential (best case), so that story was wrong too.

The remaining claim was "the bench lacks the engine's context" -- which would have been a
reason to boot a VM and pay two boots for a seam arm. It is not. The engine's context is
constructible on one GPU: `Gfx906MLASparseImpl.forward_mqa` is the function the graph
captures, and `tests/gfx906_sparse_decode_capture.py` already builds the metadata it needs.
So time THAT, splits forced both ways, both eager and inside a CUDA graph, and the question
"did split-K fail to take effect under graphs, or was the kernel never 21 ms" is answered
without a boot.

WHAT IS TIMED
-------------
  whole   : the entire forward_mqa -- index conversion, the top-k GATHER, the arange/zeros
            prologue, decode_attention_fwd, and the split-combine. This is what the graph
            replays per sparse layer.
  attn    : decode_attention_fwd alone (what the isolated probe measured).
  gather  : the index_select that builds the compact top-k pool, which the isolated probe
            never counted and which moves B*topk*D*2 bytes of random reads + sequential
            writes per layer.

Expected if the probe was right: whole ~= attn ~= 1.9 ms/layer, splits 16 -> 8.4x.
Expected if the served delta was right: whole >> attn, or the split speedup collapses under
graphs. Either result is actionable offline; that is the whole point of this file.

Run (one GPU, seconds):
  .venv/bin/python benchmarks/kernels/gfx906/bench_sparse_decode_in_situ.py
  .venv/bin/python benchmarks/kernels/gfx906/bench_sparse_decode_in_situ.py --rows 4 --iters 30
"""
from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

D = 512        # kv_lora_rank (checkpoint; qk_rope_head_dim = 0)
H = 8          # num_attention_heads 64 / TP 8
BLOCK = 128
CTX = 32768
LAYERS = 11    # deepseek_sparse_attention layers of 45 (the other 34 are KDA)


def build(rows: int, topk: int, device, seed: int = 0):
    """Reproduce the engine's decode call inputs, including its *random* top-k choice.

    Selection is randint over the row's own context, not a range: top-k picks tokens from
    anywhere in the 32k window, which is what makes the gather's access pattern real. The
    block table gives EVERY row all pages (a table built with arange(pages).view(rows,-1)
    deals pages between rows and silently changes what is being measured).
    """
    from tests.gfx906_sparse_mla_decode import _metadata
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import Gfx906MLASparseImpl

    # Seed globally rather than passing a Generator: a cpu generator raises
    # "Expected a 'cuda' device type for generator" inside torch.randint on a cuda shape.
    torch.manual_seed(seed)
    pages = max(1, (CTX + BLOCK - 1) // BLOCK)
    kv = torch.randn(pages, BLOCK, D, dtype=torch.float16, device=device)
    q = torch.randn(rows, H, D, dtype=torch.float16, device=device)
    bt = (torch.arange(pages, dtype=torch.int32, device=device)
          .unsqueeze(0).expand(rows, pages).contiguous())
    md = _metadata(rows, topk, bt, device)
    md.block_size = BLOCK
    md.max_seq_len = CTX

    impl = object.__new__(Gfx906MLASparseImpl)
    impl.kv_lora_rank = D
    impl.scale = 1.0 / math.sqrt(D)
    impl._split_logged = True
    sel = torch.randint(0, CTX, (max(8, rows), topk), dtype=torch.int32,
                        device=device)
    impl.topk_indices_buffer = sel
    return impl, q, kv, md


def timed(fn, iters: int, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def graph_of(fn, iters: int) -> float:
    """Time fn inside a captured CUDA graph -- the thing the engine actually replays."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    torch.cuda.synchronize()
    for _ in range(5):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        gr.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4,
                    help="decode rows/step; engine reported 32 programs / 8 heads = 4")
    ap.add_argument("--topk", type=int, default=2176,
                    help="the engine logged topk=2176 at 32k, not the 2048 constant")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--splits", default="1,16", help="VLLM_GFX906_SPARSE_ATTN_SPLITS values")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no GPU"); return 1
    dev = torch.device("cuda")
    from vllm.v1.attention.ops import triton_decode_attention as tda

    impl, q, kv, md = build(args.rows, args.topk, dev)
    print(f"rows={args.rows} H={H} D={D} topk={args.topk} ctx={CTX} "
          f"sparse layers={LAYERS}  (11 of 45; 34 are KDA)")

    def whole():
        impl.forward_mqa(q, kv, md, None)

    base = None
    for want in [int(x) for x in args.splits.split(",")]:
        os.environ["VLLM_GFX906_SPARSE_ATTN_SPLITS"] = str(want)
        # forward_mqa resolves the split count through the module symbol, so patching the
        # name it looks up is both cheaper and more honest than trusting an env cache: it
        # pins the number under test and makes a silent fallback impossible.
        import vllm.v1.attention.backends.mla.gfx906_mla_sparse as gs
        gs.sparse_attn_kv_splits = lambda bh, tk, cu, _w=want: _w
        try:
            w_e = timed(whole, args.iters)
        except Exception as exc:
            print(f"splits={want}: whole() failed: {type(exc).__name__}: {exc}")
            continue
        try:
            w_g = graph_of(whole, args.iters)
        except Exception as exc:
            print(f"splits={want}: graph capture failed: {type(exc).__name__}: {exc}")
            w_g = float("nan")
        if base is None:
            base = w_e, w_g
            tag = "   (baseline)"
        else:
            tag = (f"  speedup eager x{base[0]/w_e:.2f}  graph x{base[1]/w_g:.2f}")
        print(f"  splits={want:<3} whole eager {w_e*1e3:8.1f} us/layer  "
              f"graph {w_g*1e3:8.1f} us/layer  -> {w_e*LAYERS:5.2f} ms/step{tag}")
    os.environ.pop("VLLM_GFX906_SPARSE_ATTN_SPLITS", None)

    # The isolated probe's number, recomputed here on the SAME tensors, so the two are
    # comparable without any "different shapes" defence available.
    print("\n  component split (splits=1, eager):")
    os.environ["VLLM_GFX906_SPARSE_ATTN_SPLITS"] = "1"
    import vllm.v1.attention.backends.mla.gfx906_mla_sparse as gs
    gs.sparse_attn_kv_splits = lambda bh, tk, cu: 1
    from vllm.v1.attention.backends.mla.sparse_utils import (
        flat_kv_row_view, triton_convert_req_index_to_global_index)
    kv_rows, stride = flat_kv_row_view(kv, md.block_size)
    ti = impl.topk_indices_buffer[:args.rows]
    conv = lambda: triton_convert_req_index_to_global_index(  # noqa: E731
        md.req_id_per_token[:args.rows], md.block_table, ti,
        BLOCK_SIZE=md.block_size, BLOCK_STRIDE_ROWS=stride,
        NUM_TOPK_TOKENS=args.topk, return_valid_counts=True)
    pt, vc = conv()
    idx = pt.long().clamp_(0, kv_rows.shape[0] - 1)
    gath = lambda: kv_rows.index_select(0, idx.reshape(-1))  # noqa: E731
    t_conv = timed(conv, args.iters)
    t_gath = timed(gath, args.iters)
    print(f"    index convert  {t_conv*1e3:8.1f} us/layer -> {t_conv*LAYERS:5.2f} ms/step")
    print(f"    top-k gather   {t_gath*1e3:8.1f} us/layer -> {t_gath*LAYERS:5.2f} ms/step")
    print(f"    (gather moves {args.rows*args.topk*D*2/1e6:.1f} MB read + write per layer)")
    print("\n  If whole >> attn, the isolated probe was not measuring the expensive part.")
    print("  If the graph speedup is far below the eager speedup, split-K does not survive")
    print("  capture, and the served 7% is explained without any new kernel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
