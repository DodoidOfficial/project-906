#!/usr/bin/env python3
"""Does num_kv_splits buy back the sparse decode attention? (offline, one GPU)

`Gfx906MLASparseImpl.forward_mqa` hardcodes `num_kv_splits = 1`, so a decode step launches
decode_attention_fwd with B*H*num_splits = 1*H*1 programs. On a 60-CU MI50 that is one
program per CU and *nothing else*, each program serially looping over index_topk = 2048
gathered tokens. bench_sparse_decode_pieces.py measured that at 3.71 ms per layer at 1k
context and 7.07 ms at 32k -- 41 to 78 ms per step across the 11 sparse layers, on 2.4 MB
of reads, i.e. ~0.6 GB/s effective. That is a parallelism failure, not a bandwidth limit.

This probe calls the same kernel the same way with split counts of 1/2/4/8/16/32 and
reports (a) time and (b) the worst output difference against the split=1 result, because a
split-K attention that changes the answer is not an optimisation, it is a bug. The split
result is expected to differ in the last bits -- partials are reduced in a different order
-- so the gate is "agrees to fp32 accumulation tolerance", not bit-exactness.

Shapes are the bench's assumed GLM-5.3-Flash decode shapes (B=1, H=64, D=576, topk=2048,
3 decode rows for MTP). Cost is linear in H and in topk, so a wrong H rescales the columns
without changing which split wins.

Run: .venv/bin/python benchmarks/kernels/gfx906/bench_sparse_split_probe.py
"""
from __future__ import annotations

import argparse

import torch

TOPK = 2048


def run(splits: int, B: int, H: int, D: int, topk: int, rows: int, reps: int,
        q, compact, kv_c, block_table, seq_lens, ref=None):
    from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

    o = torch.zeros(B * rows, H, D, dtype=q.dtype, device=q.device)
    lse = torch.zeros(B * rows, H, dtype=q.dtype, device=q.device)
    attn_logits = torch.empty((B * rows, H, splits, D + 1), dtype=torch.float32,
                              device=q.device)
    bt = block_table.expand(B * rows, -1).contiguous() \
        if block_table.shape[0] != B * rows else block_table

    def call():
        decode_attention_fwd(q, compact, kv_c, o, lse, bt, seq_lens, attn_logits,
                             splits, 1.0 / (D ** 0.5), 1, k_scale=None, v_scale=None,
                             is_mla=True)

    for _ in range(3):
        call()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    best = float("inf")
    for _ in range(max(1, reps // 3)):
        e0.record()
        for _ in range(3):
            call()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / 3.0)
    diff = float("nan") if ref is None else (o.float() - ref.float()).abs().max().item()
    return best * 1000.0, o, diff


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--H", type=int, default=64, help="ASSUMED head count")
    ap.add_argument("--D", type=int, default=576, help="ASSUMED kv_lora + rope")
    ap.add_argument("--rows", type=int, default=3, help="decode rows/step (1 + MTP)")
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--reps", type=int, default=12)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    R = a.B * a.rows
    q = torch.randn(R, a.H, a.D, dtype=torch.float16, device=dev)
    compact = torch.randn(R * a.topk, 1, a.D, dtype=torch.float16, device=dev)
    kv_c = compact[..., :a.D]
    block_table = torch.arange(R * a.topk, dtype=torch.int32, device=dev).view(R, a.topk)
    seq_lens = torch.full((R,), a.topk, dtype=torch.int32, device=dev)

    print(f"B={a.B} rows={a.rows} H={a.H} D={a.D} topk={a.topk} "
          f"programs = B*H*splits = {a.B * a.H} x splits")
    print(f"{'splits':>7} {'programs':>9} {'us/call':>10} {'speedup':>8} "
          f"{'max|diff| vs s1':>16}   x11 layers ms/step")
    ref = None
    t1 = None
    for s in a.splits:
        us, o, diff = run(s, a.B, a.H, a.D, a.topk, a.rows, a.reps, q, compact, kv_c,
                          block_table, seq_lens, ref)
        if ref is None:
            ref, t1 = o.clone(), us
            diff = 0.0
        print(f"{s:>7} {a.B * a.H * s:>9} {us:>10.1f} {t1 / us:>7.2f}x {diff:>16.2e}"
              f"   {us * 11 / 1000.0:>10.2f}")
    print("\nmax|diff| is against the split=1 output on identical inputs: split-K reduces")
    print("partials in a different order, so small nonzero is expected; anything at or")
    print("near 1e-1 or larger means the combine step is not computing the same thing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
