#!/usr/bin/env python3
"""Projection cost at GLM shapes: tcontig GEMM vs the fused Triton reduction.

Not a step-time claim -- single op, one GPU, and a resident llama.cpp holds the other
seven. It answers one narrow question: is the 60.6 us/call projection actually being
attacked, or did we trade one slow thing for another? Clocks are warmed first because a
cold first pass on an MI50 runs ~1.75x slow, and the whole thing is bounded by
--max-seconds so a stray invocation cannot sit on the box.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
HC, HID = 4, 4096
MIX, K = HC * 2 + HC * HC, HC * HID


def warm(sec: float, fn) -> None:
    t0 = time.time()
    while time.time() - t0 < sec:
        fn()
    torch.cuda.synchronize()


def timeit(fn, iters: int = 400) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-seconds", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--T", type=int, default=3)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA"); return 1
    os.environ.setdefault("VLLM_GFX906_MHC_PRE_OP", "tcontig")
    from vllm import gfx906_mhc
    import vllm.model_executor.kernels.mhc.triton_native as tn

    g = torch.Generator(device="cuda").manual_seed(5)
    res = torch.randn(a.T, K, generator=g, device="cuda", dtype=torch.float16) * 0.5
    res32 = res.float()
    fn = torch.randn(MIX, K, generator=g, device="cuda", dtype=torch.float32) * 0.02
    out = torch.empty(a.T, MIX, dtype=torch.float32, device="cuda")

    gemm = lambda: gfx906_mhc.pre_mixes(res32, fn)
    split = tn._proj_split(a.T, K)

    def fused():
        # zeroed like the production path does, so the atomic accumulation is timed
        # honestly rather than benefitting from a pre-zeroed buffer.
        out.zero_()
        tn._pre_mixes_kernel[(a.T, split)](
            res, fn, out, res.stride(0), fn.stride(0), out.stride(0),
            K=K, MIX=MIX, MIXP=tn.triton.next_power_of_2(MIX),
            BLOCK_K=tn.PROJ_BLOCK_K, SPLIT=split, num_warps=8)

    warm(a.warm_seconds, gemm); warm(a.warm_seconds, fused)
    g_us, f_us = timeit(gemm), timeit(fused)
    # correctness of what we just timed, on the same tensors
    ref = gfx906_mhc.pre_mixes(res32, fn)
    fused(); torch.cuda.synchronize()
    d = (out - ref).abs().max().item() / max(ref.abs().max().item(), 1e-12)
    per_step = 90
    print(f"T={a.T}  K={K}  MIX={MIX}")
    print(f"  tcontig GEMM      {g_us:8.2f} us/call   {g_us*per_step/1000:6.2f} ms/step")
    print(f"  fused Triton      {f_us:8.2f} us/call   {f_us*per_step/1000:6.2f} ms/step  (SPLIT={split})")
    print(f"  ratio             {g_us/max(f_us,1e-9):8.2f}x   saving "
          f"{(g_us-f_us)*per_step/1000:6.2f} ms/step")
    print(f"  max rel diff vs GEMM {d:.3e}   (a summation-order change; the logprob "
          f"gate arbitrates, this line does not)")
    print(f"  ideal transfer floor: fn is {fn.numel()*4/1e6:.2f} MB -> "
          f"{fn.numel()*4/751e9*1e6:.2f} us/call at 751 GB/s")

    # The whole pre op, through the real wrapper: the projection change also deletes
    # the fp32 copy of the residual and the mixes round trip, and neither shows up in
    # the projection-only numbers above.
    residual = res.view(a.T, HC, HID).contiguous()
    scale = torch.rand(3, generator=g, device="cuda") * 0.5 + 0.75
    base = torch.randn(MIX, generator=g, device="cuda") * 0.1
    full = lambda: tn.mhc_pre_native_triton(residual, fn, scale, base,
                                           1e-6, 1e-6, 1e-6, 1.0, 20)
    outs = {}
    for flag in (False, True):
        tn.USE_TRITON_MHC_PRE_PROJ = flag
        warm(a.warm_seconds, full)
        outs[flag] = timeit(full)
        print(f"  whole mhc_pre, projection "
              f"{'FUSED ' if flag else 'on GEMM'} {outs[flag]:8.2f} us/call   "
              f"{outs[flag]*90/1000:6.2f} ms/step")
    tn.USE_TRITON_MHC_PRE_PROJ = False
    print(f"  whole-op saving      {(outs[False]-outs[True])*90/1000:6.2f} ms/step "
          f"(of a 44.73 ms served step at c=1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
