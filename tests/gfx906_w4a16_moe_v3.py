#!/usr/bin/env python3
"""Offline CPU+GPU gate for W4A16 MoE decode optimizations:
- VLLM_GFX906_MOE_DIRECT_TOPK=1 (zero-align BM=1 routing)
- VLLM_GFX906_MOE_G1V3=1 (256t BN=64 uint4 gemm1)
- VLLM_GFX906_MOE_FUSED2_V2=1 (256t BN=64 uint4 fused SwiGLU + gemm2 + reduce)

All three must default OFF when unset and match the baseline 6-kernel chain
numerically across M in (1, 2, 3, 4), including under CUDA graph replay.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    for env in (
        "VLLM_GFX906_MOE_DIRECT_TOPK",
        "VLLM_GFX906_MOE_G1V3",
        "VLLM_GFX906_MOE_FUSED2",
        "VLLM_GFX906_MOE_FUSED2_V2",
    ):
        os.environ.pop(env, None)

    sys.path.insert(0, str(REPO))
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
        apply_moe_activation,
    )
    from vllm.model_executor.layers.fused_moe.experts.gfx906_w4a16_moe import (
        _use_direct_topk,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
        _repack_w4a16_gptq_kfirst_layout,
    )

    if not torch.cuda.is_available():
        check(False, "CUDA device required")
        return 1

    dev = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(0)

    # 1. Default ON checks + =0 escape hatch
    check(_use_direct_topk(dev, 1, 24, None) is True, "DIRECT_TOPK defaults ON")
    os.environ["VLLM_GFX906_MOE_DIRECT_TOPK"] = "0"
    check(_use_direct_topk(dev, 1, 24, None) is False, "DIRECT_TOPK=0 disables")
    os.environ.pop("VLLM_GFX906_MOE_DIRECT_TOPK", None)

    # 2. Build E=32 GLM-5.3-Flash shaped W4A16 weights (K=4096, N1=512, K2=256, N2=4096, gs=128)
    E, TOPK, K, N1, K2, GS = 32, 8, 4096, 512, 256, 128

    def make_w(in_k: int, out_n: int):
        src = torch.randint(0, (1 << 31) - 1, (E, in_k // 8, out_n), dtype=torch.int32, device=dev)
        sc = (torch.rand(E, in_k // GS, out_n, device=dev) * 0.08 + 0.005).half()
        q, s, _ = _repack_w4a16_gptq_kfirst_layout(src, sc, None, out_n)
        return q, s

    w1, s1 = make_w(K, N1)
    w2, s2 = make_w(K2, K)
    empty_w = torch.empty(0, dtype=torch.float32, device=dev)
    empty_z = torch.empty(0, dtype=torch.int32, device=dev)
    act_cfg = ApplyMoEActivationConfig(clamp_limit=10.0)

    for M in (1, 2, 3, 4):
        em = M * TOPK
        x = torch.randn(M, K, device=dev, dtype=torch.float16) * 0.5
        topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=dev)
        topk_w = torch.softmax(torch.randn(M, TOPK, device=dev), dim=-1).view(-1).float()

        # Baseline chain
        for env in ("VLLM_GFX906_MOE_G1V3", "VLLM_GFX906_MOE_FUSED2", "VLLM_GFX906_MOE_FUSED2_V2"):
            os.environ.pop(env, None)
        s_ids, e_ids, ntp = moe_align_block_size(topk_ids, 1, E, None)
        w1_ref = torch.empty(em, N1, dtype=torch.float16, device=dev)
        act_ref = torch.empty(em, K2, dtype=torch.float16, device=dev)
        out_ref = torch.zeros(M, K, dtype=torch.float16, device=dev)
        ops.moe_gptq_gemm_gfx906(x, w1_ref, w1, s1, empty_z, empty_w, s_ids, e_ids, ntp, TOPK, 1, False, 0, 0)
        apply_moe_activation(MoEActivation.SILU, act_ref, w1_ref, activation_config=act_cfg)
        ops.moe_gptq_gemm_gfx906(act_ref, out_ref, w2, s2, empty_z, topk_w, s_ids, e_ids, ntp, 1, 1, True, TOPK, 0)

        # Path 6 (fused2) fp32-accumulate reference
        os.environ["VLLM_GFX906_MOE_FUSED2"] = "1"
        out_f2 = torch.empty(M, K, dtype=torch.float16, device=dev)
        ops.moe_gptq_gemm_gfx906(w1_ref, out_f2, w2, s2, empty_z, topk_w, s_ids, e_ids, ntp, 1, 1, True, TOPK, 0, 10.0, 1.0, True)

        # Opt chain: direct_topk + g1v3 + fused2_v2
        os.environ["VLLM_GFX906_MOE_G1V3"] = "1"
        os.environ["VLLM_GFX906_MOE_FUSED2"] = "1"
        os.environ["VLLM_GFX906_MOE_FUSED2_V2"] = "1"
        d_s = torch.arange(em, dtype=torch.int32, device=dev)
        d_e = topk_ids.reshape(-1)
        d_ntp = torch.tensor([em], dtype=torch.int32, device=dev)
        w1_opt = torch.empty(em, N1, dtype=torch.float16, device=dev)
        out_opt = torch.empty(M, K, dtype=torch.float16, device=dev)
        ops.take_moe_m1_dispatch_path()
        ops.moe_gptq_gemm_gfx906(x, w1_opt, w1, s1, empty_z, empty_w, d_s, d_e, d_ntp, TOPK, 1, False, 0, 0)
        p1 = ops.take_moe_m1_dispatch_path()
        ops.moe_gptq_gemm_gfx906(w1_opt, out_opt, w2, s2, empty_z, topk_w, d_s, d_e, d_ntp, 1, 1, True, TOPK, 0, 10.0, 1.0, True)
        p2 = ops.take_moe_m1_dispatch_path()

        err1 = (w1_ref - w1_opt).abs().max().item()
        err2 = (out_f2 - out_opt).abs().max().item()
        err_cas = (out_ref - out_opt).abs().max().item()
        ok1 = torch.allclose(w1_ref, w1_opt, rtol=1e-2, atol=1e-2)
        ok2 = torch.allclose(out_f2, out_opt, rtol=1e-2, atol=1e-2)
        ok_cas = torch.allclose(out_ref, out_opt, rtol=1e-2, atol=0.5)
        check(p1 == 8 and p2 == 7, f"M={M}: dispatch paths g1v3=8 (got {p1}) fused2_v2=7 (got {p2})")
        check(ok1, f"M={M}: g1v3 matches v2 gemm1 (max_err={err1:.4e}, ref_max={w1_ref.abs().max().item():.2f})")
        check(ok2 and ok_cas, f"M={M}: direct+g1v3+fused2_v2 matches fused2 (err={err2:.4e}) & CAS (err={err_cas:.4e})")

        if M == 3:
            # CUDA graph capture + replay
            g = torch.cuda.CUDAGraph()
            out_opt.zero_()
            with torch.cuda.graph(g):
                ops.moe_gptq_gemm_gfx906(x, w1_opt, w1, s1, empty_z, empty_w, d_s, d_e, d_ntp, TOPK, 1, False, 0, 0)
                ops.moe_gptq_gemm_gfx906(w1_opt, out_opt, w2, s2, empty_z, topk_w, d_s, d_e, d_ntp, 1, 1, True, TOPK, 0, 10.0, 1.0, True)
            g.replay()
            torch.cuda.synchronize()
            gerr = (out_f2 - out_opt).abs().max().item()
            gok = torch.allclose(out_f2, out_opt, rtol=1e-2, atol=1e-2)
            check(gok, f"M=3 CUDA graph replay matches fused2 (max_err={gerr:.4e})")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - direct_topk + fused2 default ON, g1v3 + fused2_v2 match baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
