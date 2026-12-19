# SPDX-License-Identifier: Apache-2.0
"""Offline GPU correctness, HIP-graph capture, and microbenchmark tests for
Stage-2 gfx906 MXFP4 MoE HIP kernels (`mxfp4_moe_decode_gfx906` and
`mxfp4_moe_prefill_w4a8_gfx906`).
"""

import os
import time
import types

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.gfx906_mxfp4 import (
    Gfx906Mxfp4MoEMethod,
)


def make_inputs(E: int, K: int, N: int, M: int, top_k: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(M, K, generator=g, device="cuda") * 0.5).to(torch.float16)
    w1 = torch.randint(0, 256, (E, N, K // 2), generator=g, device="cuda", dtype=torch.uint8)
    w1_s = torch.randint(115, 128, (E, N, K // 32), generator=g, device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=g, device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(115, 128, (E, K, N // 32), generator=g, device="cuda", dtype=torch.uint8)
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, device="cuda", dtype=torch.int32)
    raw_w = torch.rand(M, top_k, generator=g, device="cuda", dtype=torch.float32) + 0.1
    topk_w = raw_w / raw_w.sum(dim=-1, keepdim=True) * 3.16
    layer = types.SimpleNamespace(
        w13_weight=w1, w13_weight_scale=w1_s, w2_weight=w2, w2_weight_scale=w2_s
    )
    return layer, x, topk_w, topk_ids


def metrics(ref: torch.Tensor, got: torch.Tensor):
    r = ref.float().reshape(-1)
    g = got.float().reshape(-1)
    max_abs = (r - g).abs().max().item()
    rel_l2 = ((r - g).norm() / (r.norm() + 1e-12)).item()
    cos = torch.nn.functional.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0)).item()
    return cos, rel_l2, max_abs


def test_parity():
    method = Gfx906Mxfp4MoEMethod(clamp_scale=16.0)
    shapes = [
        (64, 768, 512),   # TP=8
        (64, 768, 1024),  # TP=4
        (64, 768, 2048),  # TP=2
    ]
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    print("=== PARITY TESTS ===")
    for E, K, N in shapes:
        for M in batch_sizes:
            layer, x, topk_w, topk_ids = make_inputs(E, K, N, M, 10, seed=E + N + M)
            os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = "ref"
            ref = method.apply(layer, x, topk_w, topk_ids)

            os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = "w4a16"
            got16 = method.apply(layer, x, topk_w, topk_ids)
            cos16, l2_16, max16 = metrics(ref, got16)

            os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = "w4a8"
            got8 = method.apply(layer, x, topk_w, topk_ids)
            cos8, l2_8, max8 = metrics(ref, got8)

            print(
                f"  E={E} K={K} N={N:4d} M={M:3d} | "
                f"W4A16 cos={cos16:.6f} relL2={l2_16:.5f} max={max16:.4f} | "
                f"W4A8 cos={cos8:.6f} relL2={l2_8:.5f} max={max8:.4f}"
            )
            assert cos16 > 0.9999, f"W4A16 cos failed: {cos16}"
            assert l2_16 < 0.01, f"W4A16 relL2 failed: {l2_16}"
            assert cos8 > 0.997, f"W4A8 cos failed: {cos8}"
            assert l2_8 < 0.05, f"W4A8 relL2 failed: {l2_8}"

    # Edge cases: -1 padding rows and zero E8M0 scales.
    layer, x, topk_w, topk_ids = make_inputs(64, 768, 1024, 8, 10, seed=999)
    topk_ids[0, :3] = -1
    topk_ids[3, :] = -1
    layer.w13_weight_scale[0, 0, :] = 0
    layer.w2_weight_scale[1, 0, :] = 0
    os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = "ref"
    ref = method.apply(layer, x, topk_w, topk_ids)
    for mode in ("w4a16", "w4a8"):
        os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = mode
        got = method.apply(layer, x, topk_w, topk_ids)
        assert torch.isfinite(got).all(), f"Non-finite output in edge case ({mode})"
        assert got[3].abs().max().item() == 0.0, f"All -1 row not zero in {mode}"
        cos, l2, mx = metrics(ref, got)
        print(f"  EDGE({mode}): cos={cos:.6f} relL2={l2:.5f} max={mx:.4f}")
        if mode == "w4a16":
            assert cos > 0.9999 and l2 < 0.01
        else:
            assert cos > 0.997 and l2 < 0.05

    print("PARITY_OK")


def test_hip_graph():
    print("=== HIP GRAPH CAPTURE/REPLAY TESTS ===")
    for M in (1, 4, 8):
        layer, x, topk_w, topk_ids = make_inputs(64, 768, 1024, M, 10, seed=700 + M)
        # Warmup
        eager = torch.ops._rocm_C.mxfp4_moe_decode_gfx906(
            x, layer.w13_weight, layer.w13_weight_scale,
            layer.w2_weight, layer.w2_weight_scale,
            topk_ids, topk_w, 16.0,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = torch.ops._rocm_C.mxfp4_moe_decode_gfx906(
                x, layer.w13_weight, layer.w13_weight_scale,
                layer.w2_weight, layer.w2_weight_scale,
                topk_ids, topk_w, 16.0,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager), f"HIP graph mismatch at M={M}"
        print(f"  HIP_GRAPH M={M}: EXACT MATCH")
    print("HIP_GRAPH_OK")


def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_benchmark():
    print("=== MICROBENCHMARK (E=512, K=768, N=1024, top_k=10, TP=4) ===")
    E, K, N, top_k = 512, 768, 1024, 10
    method = Gfx906Mxfp4MoEMethod(clamp_scale=16.0)
    for M in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048):
        layer, x, topk_w, topk_ids = make_inputs(E, K, N, M, top_k, seed=100 + M)
        iters = 30 if M <= 128 else 10
        t16 = bench_us(
            lambda: torch.ops._rocm_C.mxfp4_moe_decode_gfx906(
                x, layer.w13_weight, layer.w13_weight_scale,
                layer.w2_weight, layer.w2_weight_scale,
                topk_ids, topk_w, 16.0,
            ),
            warmup=5,
            iters=iters,
        )
        t8 = bench_us(
            lambda: (
                lambda s: torch.ops._rocm_C.mxfp4_moe_prefill_w4a8_gfx906(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale,
                    topk_w, s[0], s[1], s[2], top_k, 8, 16.0,
                )
            )(moe_align_block_size(topk_ids, 8, E)),
            warmup=5,
            iters=iters,
        )
        extra = ""
        if M == 1:
            os.environ["VLLM_GFX906_MXFP4_MOE_MODE"] = "ref"
            tref = bench_us(lambda: method.apply(layer, x, topk_w, topk_ids), warmup=2, iters=5)
            extra = f" | ref={tref:.1f} us ({tref/t16:.1f}x speedup)"
        winner = "w4a16" if t16 < t8 else "w4a8"
        print(f"  M={M:4d}: w4a16={t16:9.1f} us | w4a8={t8:9.1f} us | winner={winner}{extra}")


if __name__ == "__main__":
    assert hasattr(torch.ops._rocm_C, "mxfp4_moe_decode_gfx906"), (
        "mxfp4_moe_decode_gfx906 not found in torch.ops._rocm_C"
    )
    assert hasattr(torch.ops._rocm_C, "mxfp4_moe_prefill_w4a8_gfx906"), (
        "mxfp4_moe_prefill_w4a8_gfx906 not found in torch.ops._rocm_C"
    )
    test_parity()
    test_hip_graph()
    run_benchmark()
    print("ALL_MXFP4_KERNEL_TESTS_OK")
