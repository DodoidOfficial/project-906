#!/usr/bin/env python3
"""Indexer score scan: Triton paged kernel vs the torch reference it replaces.

Why this is a benchmark and not a window: the thing being compared is one kernel
launch against a Python loop, at fixed shapes, on one GPU. It answers "is the
capture-safe path also the fast path" in seconds, and a window would answer it in
five minutes of boot per data point while also measuring 45 layers of everything
else.

Read the numbers with the CDNA1 caveat from docs/gfx906/dvfs-mi50.md: clocks boost
under sustained load, so each shape is warmed before timing and only the *ratio*
is quotable, not the absolute ms. Standalone microbenchmarks also understate what
a graphed step pays -- use this to rank, not to budget.

    python3 benchmarks/kernels/gfx906/bench_paged_mqa_logits.py
    python3 benchmarks/kernels/gfx906/bench_paged_mqa_logits.py --ctx 131072
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

D = 128
H = 32
E4M3 = torch.float8_e4m3fn


def build(batch: int, next_n: int, ctx: int, block_size: int, device: str):
    pages_per_seq = (ctx + block_size - 1) // block_size
    nb = batch * pages_per_seq
    vals = (torch.randn(nb, block_size, D, device=device) * 0.4).to(torch.float32
                                                                     ).to(E4M3)
    scales = (torch.rand(nb, block_size, device=device) * 0.5 + 0.5)
    page = torch.empty(nb, block_size * (D + 4), dtype=torch.uint8, device=device)
    page[:, : block_size * D] = vals.reshape(nb, block_size * D).view(torch.uint8)
    page[:, block_size * D:] = scales.contiguous().view(torch.uint8).reshape(
        nb, block_size * 4)
    cache = page.reshape(nb, block_size, 1, D + 4)
    bt = torch.arange(nb, dtype=torch.int32, device=device).reshape(
        batch, pages_per_seq)
    ctx_t = torch.full((batch, next_n), ctx, dtype=torch.int32, device=device)
    q = (torch.randn(batch, next_n, H, D, device=device) * 0.3).to(torch.float32
                                                                   ).to(E4M3)
    w = torch.rand(batch * next_n, H, device=device)
    return q, cache, w, ctx_t, bt, pages_per_seq * block_size


def timeit(fn, warm: int, reps: int) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 32768])
    ap.add_argument("--shapes", type=str, default="1x1,2x2,8x1",
                    help="batch x next_n pairs, comma separated")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warm", type=int, default=5)
    a = ap.parse_args()

    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R
    from vllm.v1.worker.workspace import (init_workspace_manager,
                                          is_workspace_manager_initialized)
    dev = "cuda"
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device(dev))

    print(f"indexer logits scan: H={H} D={D} block={a.block_size} "
          f"reps={a.reps} (median ms, warmed {a.warm}x)\n")
    print(f"{'batch':>5} {'next_n':>6} {'ctx':>7} {'torch ref':>11} "
          f"{'tiled':>9} {'speedup':>8}  {'max|diff|':>10}")
    for shape in a.shapes.split(","):
        b, nn = (int(x) for x in shape.lower().replace("b", "x").split("x"))
        for ctx in a.ctx:
            q, cache, w, ctx_t, bt, max_len = build(b, nn, ctx, a.block_size, dev)
            ref = R.fp8_paged_mqa_logits_torch(q, cache, w, ctx_t, bt, max_len)
            got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx_t, bt, max_len)
            fin = torch.isfinite(ref)
            diff = ((got.double() - ref.double()).abs()[fin].max().item()
                    if fin.any() else float("nan"))
            t_ref = timeit(
                lambda: R.fp8_paged_mqa_logits_torch(q, cache, w, ctx_t, bt,
                                                     max_len), a.warm, a.reps)
            t_tiled = timeit(
                lambda: R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx_t, bt,
                                                     max_len), a.warm, a.reps)
            print(f"{b:>5} {nn:>6} {ctx:>7} {t_ref:>11.3f} {t_tiled:>9.3f} "
                  f"{t_ref / max(t_tiled, 1e-6):>7.1f}x  {diff:>10.2e}")
            del q, cache, w, ctx_t, bt, ref, got
            torch.cuda.empty_cache()
    print("\nmax|diff| reading, and this is the trap: for next_n == 1 a few e-2 against")
    print("this reference is expected bf16 rounding. For next_n > 1 the REFERENCE is the")
    print("wrong one, not a rounding difference -- fp8_paged_mqa_logits_torch is")
    print("numerically wrong for MTP rows, and the diff comes out at 1e3-5e3. That looks")
    print("like a broken kernel and is not: see")
    print("docs/gfx906/FINDINGS-indexer-logits-mtp-reference-wrong.md. The gated")
    print("comparison is against float64 in tests/gfx906_paged_mqa_tiled.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
