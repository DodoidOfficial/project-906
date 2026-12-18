#!/usr/bin/env python3
"""Parity + benchmark: gfx906 W4A8 MoE prefill kernel vs shipped noksplit W4A16."""
import os
os.environ.setdefault("VLLM_GFX906_MOE_PREFILL_NOKSPLIT", "1")
os.environ.pop("VLLM_GFX906_MOE_DET", None)
import torch
import vllm._rocm_C  # noqa
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

dev = "cuda:0"
torch.manual_seed(11)
SHIFTS = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=dev)

def make_w3(E, K, N):
    q = torch.randint(0, 16, (E, K // 8, N, 8), dtype=torch.int32, device=dev)
    wq = (q << SHIFTS.view(1, 1, 1, 8)).sum(-1).to(torch.int32).contiguous()
    ws = (torch.rand(E, K // 128, N, device=dev, dtype=torch.float16) * 0.02 + 0.001).contiguous()
    wz = torch.empty((0,), dtype=torch.int32, device=dev)
    return wq, ws, wz

def make_w3_fast(E, K, N):
    wq = torch.randint(-2**31, 2**31 - 1, (E, K // 8, N), dtype=torch.int32, device=dev)
    ws = (torch.rand(E, K // 128, N, device=dev, dtype=torch.float16) * 0.02 + 0.001).contiguous()
    wz = torch.empty((0,), dtype=torch.int32, device=dev)
    return wq, ws, wz

def run_existing(a, c, wq, ws, wz, tw, stids, eids, ntp, top_k, bm, mul, out_topk):
    torch.ops._rocm_C.moe_gptq_gemm_gfx906(
        a, c, wq, ws, wz, tw, stids, eids, ntp,
        top_k, bm, mul, out_topk, 0, -1.0, 1.0, False)

def run_w4a8(a, c, wq, ws, wz, tw, stids, eids, ntp, top_k, bm, mul, out_topk):
    torch.ops._rocm_C.moe_gptq_gemm_w4a8_gfx906(
        a, c, wq, ws, wz, tw, stids, eids, ntp,
        top_k, bm, mul, out_topk, 0)

def route(topk_ids, E, bm=8):
    stids, eids, ntp = moe_align_block_size(topk_ids, bm, E, None)
    # moe_align_block_size returns padded (padded_blocks*bm) sorted ids
    return stids, eids, ntp

def parity():
    print("=== parity vs W4A16 noksplit (E=8, M=8, topk=4) ===")
    E, M, topk, K, N = 8, 8, 4, 4096, 1024
    w1, ws1, wz = make_w3(E, K, N)
    w2, ws2, _ = make_w3(E, 512, 4096)
    topk_ids = torch.stack([torch.randperm(E, device=dev, dtype=torch.int32)[:topk] for _ in range(M)])
    stids, eids, ntp = route(topk_ids, E)
    em = M * topk
    a1 = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.3).contiguous()
    tw1 = torch.empty((0,), dtype=torch.float32, device=dev)
    c_ref = torch.zeros((em, N), dtype=torch.float16, device=dev)
    c_new = torch.zeros_like(c_ref)
    run_existing(a1, c_ref, w1, ws1, wz, tw1, stids, eids, ntp, topk, 8, False, 0)
    run_w4a8(a1, c_new, w1, ws1, wz, tw1, stids, eids, ntp, topk, 8, False, 0)
    rel1 = ((c_new.float() - c_ref.float()).abs().max() / c_ref.float().abs().max().clamp(min=1e-6)).item()
    print(f"  gemm1: max_rel={rel1:.3e}")
    assert rel1 < 5e-2, f"gemm1 parity fail {rel1}"

    # gemm2 on random activation rows [em, 512]
    a2 = (torch.randn(em, 512, device=dev, dtype=torch.float16) * 0.3).contiguous()
    tw2 = torch.rand(em, device=dev, dtype=torch.float32).contiguous()
    o_ref = torch.zeros((M, 4096), dtype=torch.float16, device=dev)
    o_new = torch.zeros_like(o_ref)
    run_existing(a2, o_ref, w2, ws2, wz, tw2, stids, eids, ntp, 1, 8, True, topk)
    run_w4a8(a2, o_new, w2, ws2, wz, tw2, stids, eids, ntp, 1, 8, True, topk)
    rel2 = ((o_new.float() - o_ref.float()).abs().max() / o_ref.float().abs().max().clamp(min=1e-6)).item()
    print(f"  gemm2: max_rel={rel2:.3e}")
    assert rel2 < 5e-2, f"gemm2 parity fail {rel2}"

def bench(fn, reps=10):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps

def benchmark():
    print("\n=== benchmark GLM prefill shape (E=288, M=2048, topk=8) ===")
    E, M, topk = 288, 2048, 8
    K, N = 4096, 1024
    K2, N2 = 512, 4096
    w1, ws1, wz = make_w3_fast(E, K, N)
    w2, ws2, _ = make_w3_fast(E, K2, N2)
    # deterministic balanced-ish routing: each token picks pseudo-random experts
    topk_ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=dev)
    stids, eids, ntp = route(topk_ids, E)
    em = M * topk
    a1 = torch.randn(M, K, device=dev, dtype=torch.float16).contiguous()
    tw1 = torch.empty((0,), dtype=torch.float32, device=dev)
    c1 = torch.zeros((em, N), dtype=torch.float16, device=dev)
    t1_ref = bench(lambda: run_existing(a1, c1, w1, ws1, wz, tw1, stids, eids, ntp, topk, 8, False, 0))
    t1_new = bench(lambda: run_w4a8(a1, c1, w1, ws1, wz, tw1, stids, eids, ntp, topk, 8, False, 0))
    print(f"  gemm1 M={M} K={K} N={N}: existing={t1_ref*1000:.2f} us  w4a8={t1_new*1000:.2f} us  speedup={t1_ref/t1_new:.2f}x")

    a2 = torch.randn(em, K2, device=dev, dtype=torch.float16).contiguous()
    tw2 = torch.rand(em, device=dev, dtype=torch.float32).contiguous()
    o2 = torch.zeros((M, N2), dtype=torch.float16, device=dev)
    t2_ref = bench(lambda: run_existing(a2, o2, w2, ws2, wz, tw2, stids, eids, ntp, 1, 8, True, topk))
    t2_new = bench(lambda: run_w4a8(a2, o2, w2, ws2, wz, tw2, stids, eids, ntp, 1, 8, True, topk))
    print(f"  gemm2 M={M} K={K2} N={N2}: existing={t2_ref*1000:.2f} us  w4a8={t2_new*1000:.2f} us  speedup={t2_ref/t2_new:.2f}x")
    print(f"  total MoE GEMM: existing={(t1_ref+t2_ref)*1000:.1f} us  w4a8={(t1_new+t2_new)*1000:.1f} us  speedup={(t1_ref+t2_ref)/(t1_new+t2_new):.2f}x")

if __name__ == "__main__":
    parity()
    benchmark()
