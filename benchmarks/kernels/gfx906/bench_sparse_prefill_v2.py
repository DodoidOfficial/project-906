"""Correctness + speed gate for the v2 (token-per-lane) sparse-MLA prefill kernel.

v2 is an OFFLINE EXPERIMENT: it is not wired into the serving path. This
compares it against the v1 native kernel and the Triton fallback at the REAL
shape (rows=2048, heads=16 per rank under TP4), because the offline bench's
old shape (rows=1152, heads=64) is not a shape the model runs.

Run:
    source tools/gfx906_debian/env.sh
    .venv/bin/python benchmarks/kernels/gfx906/bench_sparse_prefill_v2.py
"""
from __future__ import annotations

import argparse
import os

import torch

from vllm import _custom_ops  # noqa: F401
from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
    mla_sparse_paged_prefill,
)

DEV = "cuda"
HD = 512
FP16_EPS = 2.0 ** -11


def bench(fn, warm=1, reps=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(True)
    b = torch.cuda.Event(True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / reps


def ulp_error(got, ref):
    """Error in fp16 ULPs, normalised per head.

    The reference is [rows, heads, head_dim], so amax over the LAST dim
    reduces the 512 dims within one head and the scale is already per head.
    """
    head_max = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    return ((got.float() - ref.float()).abs() / (FP16_EPS * head_max)).amax()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2048")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--pages", type=int, default=512)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device required")

    g = torch.Generator(device=DEV).manual_seed(args.seed)
    for rows in [int(x) for x in args.rows.split(",")]:
        q = torch.randn((rows, args.heads, HD), generator=g, device=DEV,
                        dtype=torch.float16)
        kv = torch.randn((args.pages, args.page_size, HD), generator=g, device=DEV,
                         dtype=torch.float16)
        t2r = torch.zeros(rows, device=DEV, dtype=torch.int32)
        bt = torch.arange(args.pages, device=DEV, dtype=torch.int32).reshape(
            1, args.pages)
        idx = torch.randint(0, args.pages * args.page_size, (rows, args.topk),
                            generator=g, device=DEV, dtype=torch.int32)
        # Some invalid selections.
        inv = torch.rand((rows, args.topk), generator=g, device=DEV) < 0.1
        idx = torch.where(inv, torch.full_like(idx, -1), idx)

        os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = "0"
        tri = mla_sparse_paged_prefill(q, kv, idx, bt, t2r)
        os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = "1"
        v1 = torch.ops._rocm_C.mla_sparse_paged_prefill_gfx906(q, kv, idx, bt, t2r)
        v2 = torch.ops._rocm_C.mqa_sparse_prefill_v2_gfx906(q, kv, idx, bt, t2r, 0)

        # Each path must be TIMED under its own env setting. The Triton path
        # dispatches to the HIP kernel whenever the flag is "1", so timing it
        # with the flag left at "1" silently times the HIP kernel a second
        # time and makes the "x triton" column report 1.00x for everything.
        def time_triton():
            os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = "0"
            mla_sparse_paged_prefill(q, kv, idx, bt, t2r)

        def time_v1():
            os.environ["VLLM_GFX906_MLA_SPARSE_PREFILL_HIP"] = "1"
            torch.ops._rocm_C.mla_sparse_paged_prefill_gfx906(
                q, kv, idx, bt, t2r)

        t_tri = bench(time_triton)
        t_v1 = bench(time_v1)
        t_v2 = bench(lambda: torch.ops._rocm_C.mqa_sparse_prefill_v2_gfx906(
            q, kv, idx, bt, t2r, 0))

        e_v1 = ulp_error(v1, tri).max().item()
        e_v2 = ulp_error(v2, tri).max().item()
        print(f"### rows={rows} heads={args.heads} topk={args.topk}")
        print(f"  triton {t_tri:8.2f} ms")
        print(f"  v1     {t_v1:8.2f} ms  ({t_tri / t_v1:.2f}x triton)  "
              f"max_ulps={e_v1:.1f}  {'CORRECT' if e_v1 <= 8 else '*** WRONG ***'}")
        print(f"  v2     {t_v2:8.2f} ms  ({t_tri / t_v2:.2f}x triton, "
              f"{t_v1 / t_v2:.2f}x v1)  max_ulps={e_v2:.1f}  "
              f"{'CORRECT' if e_v2 <= 8 else '*** WRONG ***'}")
        del q, kv, idx
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
