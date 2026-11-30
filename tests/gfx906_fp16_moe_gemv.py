#!/usr/bin/env python3
"""Offline CPU+GPU gate for VLLM_GFX906_FP16_MOE_GEMV (default ON)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    os.environ.pop("VLLM_GFX906_FP16_MOE_GEMV", None)
    sys.path.insert(0, str(REPO))

    from vllm.model_executor.layers.fused_moe.gfx906_fp16_moe_gemv import (
        fp16_moe_gemv_enabled,
        run_fp16_moe_gemv,
    )

    check(fp16_moe_gemv_enabled() is True, "VLLM_GFX906_FP16_MOE_GEMV defaults ON")

    os.environ["VLLM_GFX906_FP16_MOE_GEMV"] = "0"
    check(fp16_moe_gemv_enabled() is False, "VLLM_GFX906_FP16_MOE_GEMV=0 disables")
    os.environ.pop("VLLM_GFX906_FP16_MOE_GEMV", None)

    import torch
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    if not torch.cuda.is_available():
        check(False, "CUDA device required for numerical verification")
        return 1

    torch.cuda.set_device(0)
    E, N_half, K, topk = 32, 256, 4096, 8
    w1 = torch.randn(E, 2 * N_half, K, device="cuda", dtype=torch.float16) * 0.02
    w2 = torch.randn(E, K, N_half, device="cuda", dtype=torch.float16) * 0.02
    for M in (1, 3):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        tw = torch.ones(M, topk, device="cuda", dtype=torch.float32) / topk
        ti = torch.randint(0, E, (M, topk), device="cuda", dtype=torch.int32)
        ref = fused_experts(x, w1, w2, tw, ti)
        out = torch.empty_like(x)
        run_fp16_moe_gemv(out, x, w1, w2, tw, ti)
        err = (ref - out).abs().max().item()
        check(err < 1e-2, f"M={M} numerical match vs fused_experts (max_err={err:.4e} < 1e-2)")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - FP16 MoE GEMV defaults ON, supports =0 escape, and matches fused_experts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
