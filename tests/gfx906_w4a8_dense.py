#!/usr/bin/env python3
"""Gate + benchmark: gfx906 W4A8 dense kernel vs Exllama gptq_gemm (gs=128)."""
import os, sys, time
import torch
import vllm._rocm_C  # noqa
from vllm import _custom_ops as ops

dev = "cuda:0"
torch.manual_seed(7)

def make_weights(K, N, gs=128):
    groups = K // gs
    q = torch.randint(0, 16, (K // 8, N, 8), dtype=torch.int32, device=dev)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=dev)
    wq = (q << shifts.view(1, 1, 8)).sum(-1).to(torch.int32).contiguous()
    ws = (torch.rand(groups, N, device=dev, dtype=torch.float16) * 0.02 + 0.001).contiguous()
    wz = torch.full((groups, N // 8), 0x88888888 - (1 << 32), dtype=torch.int32, device=dev)
    return wq, ws, wz

def check(M, K, N, ksplit=8):
    wq, ws, wz = make_weights(K, N)
    x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5).contiguous()
    ref = ops.gptq_gemm(x, wq, wz, ws, True, True, 4)
    out = torch.ops._rocm_C.w4a8_dense_gfx906(x, wq, ws, wz, 128, ksplit)
    d = (out.float() - ref.float()).abs()
    rel = d.max().item() / max(ref.float().abs().max().item(), 1e-6)
    mean_rel = d.mean().item() / max(ref.float().abs().mean().item(), 1e-6)
    print(f"  check M={M} K={K} N={N} ks={ksplit}: max_rel={rel:.3e} mean_rel={mean_rel:.3e}")
    assert rel < 2e-2, f"parity failed rel={rel}"
    return rel

def bench(fn, reps=100):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / reps

print("=== parity vs Exllama gptq_gemm (gs=128) ===")
for M in (1, 2, 3, 4):
    check(M, 4096, 2048, 8)
check(3, 2048, 4096, 4)
check(3, 4096, 1536, 8)

print("\n=== benchmark (ms/call, eager) ===")
shapes = [(4096, 2048), (2048, 4096), (4096, 1536), (4096, 4096),
          (4096, 6144), (4096, 38720)]
for K, N in shapes:
    wq, ws, wz = make_weights(K, N)
    groups = K // 128
    print(f"\n-- K={K} N={N}")
    for M in (1, 2, 3, 4):
        x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5).contiguous()
        t_ref = bench(lambda: ops.gptq_gemm(x, wq, wz, ws, True, True, 4), 50)
        best = (1e9, 1)
        for ks in (1, 2, 4, 8, 16, 32):
            if groups % ks: continue
            if (groups // ks) % 4 != 0: continue
            t = bench(lambda ks=ks: torch.ops._rocm_C.w4a8_dense_gfx906(x, wq, ws, wz, 128, ks), 50)
            if t < best[0]: best = (t, ks)
        print(f"  M={M}: exllama={t_ref*1000:7.1f} us  w4a8={best[0]*1000:7.1f} us (ks={best[1]})  speedup={t_ref/best[0]:.2f}x")
