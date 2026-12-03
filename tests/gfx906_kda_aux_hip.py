#!/usr/bin/env python3
"""Offline gate + HIP-graph benchmark for kda_fg_b_proj_gfx906 and rms_norm_gated_gfx906."""

import sys
import torch
import torch.nn.functional as F
import vllm._rocm_C  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated


def check_correctness():
    failures = 0
    gen = torch.Generator(device="cuda").manual_seed(42)

    # 1) kda_fg_b_proj_gfx906 on strided f_a / g_a slices (stride(0)=3336)
    N, K = 1024, 128
    w_f = torch.randn((N, K), dtype=torch.float16, device="cuda", generator=gen) * 0.1
    w_g = torch.randn((N, K), dtype=torch.float16, device="cuda", generator=gen) * 0.1
    for M in (1, 2, 3, 4):
        projected = torch.randn((M, 3336), dtype=torch.float16, device="cuda", generator=gen) * 0.25
        f_a = projected[:, 3080 : 3080 + 128]
        g_a = projected[:, 3208 : 3208 + 128]
        assert f_a.stride(0) == 3336 and (M == 1 or not f_a.is_contiguous())

        out_f_hip, out_g_hip = torch.ops._rocm_C.kda_fg_b_proj_gfx906(f_a, w_f, g_a, w_g)
        out_f_ref = F.linear(f_a, w_f)
        out_g_ref = F.linear(g_a, w_g)
        df = (out_f_hip.float() - out_f_ref.float()).abs().max().item()
        dg = (out_g_hip.float() - out_g_ref.float()).abs().max().item()
        ok = df < 2e-3 and dg < 2e-3
        if not ok:
            failures += 1
        print(f"[fg_proj] M={M} stride0={f_a.stride(0)}: df={df:.6f} dg={dg:.6f} -> {'PASS' if ok else 'FAIL'}")

    # 2) rms_norm_gated_gfx906
    for act in ("sigmoid", "swish"):
        for with_w in (True, False):
            with set_current_vllm_config(VllmConfig()):
                mod = FusedRMSNormGated(128, elementwise_affine=with_w, eps=1e-6, activation=act).to(
                    "cuda", dtype=torch.float16
                )
            if with_w:
                mod.weight.data.copy_(
                    torch.randn((128,), dtype=torch.float16, device="cuda", generator=gen) * 0.3 + 1.0
                )
            for M in (1, 2, 3, 4, 16):
                x = torch.randn((1, M, 8, 128), dtype=torch.float16, device="cuda", generator=gen) * 0.25
                g = torch.randn((M, 8, 128), dtype=torch.float16, device="cuda", generator=gen) * 0.25
                out_ref = mod.forward_native(x, g)
                out_hip = torch.ops._rocm_C.rms_norm_gated_gfx906(
                    x, g, mod.weight if with_w else None, 1e-6, act == "sigmoid"
                )
                d = (out_hip.float() - out_ref.float()).abs().max().item()
                ok = d < 2e-3
                if not ok:
                    failures += 1
                print(
                    f"[onorm  ] act={act:7s} w={str(with_w):5s} M={M:2d}: max_abs={d:.6f} -> {'PASS' if ok else 'FAIL'}"
                )
    return failures


def check_hip_graph_and_bench():
    failures = 0
    gen = torch.Generator(device="cuda").manual_seed(123)
    N, K, H, D = 1024, 128, 8, 128
    w_f = torch.randn((N, K), dtype=torch.float16, device="cuda", generator=gen) * 0.1
    w_g = torch.randn((N, K), dtype=torch.float16, device="cuda", generator=gen) * 0.1
    with set_current_vllm_config(VllmConfig()):
        o_norm = FusedRMSNormGated(D, elementwise_affine=True, eps=1e-6, activation="sigmoid").to(
            "cuda", dtype=torch.float16
        )
    o_norm.weight.data.copy_(torch.randn((D,), dtype=torch.float16, device="cuda", generator=gen) * 0.3 + 1.0)

    times_hip = {}
    times_ref = {}

    for M in (1, 3):
        projected = torch.randn((M, 3336), dtype=torch.float16, device="cuda", generator=gen) * 0.25
        f_a = projected[:, 3080 : 3080 + 128]
        g_a = projected[:, 3208 : 3208 + 128]
        x = torch.randn((1, M, H, D), dtype=torch.float16, device="cuda", generator=gen) * 0.25
        g = torch.randn((M, H, D), dtype=torch.float16, device="cuda", generator=gen) * 0.25

        # Capture HIP graph for both HIP ops
        of_e, og_e = torch.ops._rocm_C.kda_fg_b_proj_gfx906(f_a, w_f, g_a, w_g)
        on_e = torch.ops._rocm_C.rms_norm_gated_gfx906(x, g, o_norm.weight, 1e-6, True)

        g_hip = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_hip):
            of_g, og_g = torch.ops._rocm_C.kda_fg_b_proj_gfx906(f_a, w_f, g_a, w_g)
            on_g = torch.ops._rocm_C.rms_norm_gated_gfx906(x, g, o_norm.weight, 1e-6, True)

        # Mutate inputs after capture and verify replay matches eager
        projected.add_(0.125)
        x.mul_(0.9)
        g.add_(0.05)
        of_e2, og_e2 = torch.ops._rocm_C.kda_fg_b_proj_gfx906(f_a, w_f, g_a, w_g)
        on_e2 = torch.ops._rocm_C.rms_norm_gated_gfx906(x, g, o_norm.weight, 1e-6, True)
        g_hip.replay()
        torch.cuda.synchronize()
        diff = max(
            (of_g.float() - of_e2.float()).abs().max().item(),
            (og_g.float() - og_e2.float()).abs().max().item(),
            (on_g.float() - on_e2.float()).abs().max().item(),
        )
        if diff > 1e-5:
            print(f"[graph] M={M} HIP graph replay mismatch: {diff}")
            failures += 1
        else:
            print(f"[graph] M={M} HIP graph capture+replay PASS (diff={diff:.6f})")

        # Baseline graph: F.linear(f_a, w_f) + F.linear(g_a, w_g) + o_norm(x, g)
        def run_baseline():
            _ = F.linear(f_a, w_f)
            _ = F.linear(g_a, w_g)
            _ = o_norm(x, g)

        run_baseline()
        g_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref):
            run_baseline()
        g_ref.replay()
        torch.cuda.synchronize()

        iters = 300
        for _ in range(30):
            g_hip.replay()
            g_ref.replay()
        torch.cuda.synchronize()

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)

        s.record()
        for _ in range(iters):
            g_hip.replay()
        e.record()
        torch.cuda.synchronize()
        t_hip = s.elapsed_time(e) * 1000.0 / iters

        s.record()
        for _ in range(iters):
            g_ref.replay()
        e.record()
        torch.cuda.synchronize()
        t_ref = s.elapsed_time(e) * 1000.0 / iters

        times_hip[M] = t_hip
        times_ref[M] = t_ref
        print(
            f"[bench] M={M}: baseline={t_ref:.1f} us/layer, hip={t_hip:.1f} us/layer, "
            f"speedup={t_ref / t_hip:.2f}x"
        )

    cycle_ref_ms = 34 * times_ref[3] / 1000.0
    cycle_hip_ms = 34 * times_hip[3] / 1000.0
    print(
        f"[cycle] 34xM3: baseline={cycle_ref_ms:.3f} ms, hip={cycle_hip_ms:.3f} ms, "
        f"saved={cycle_ref_ms - cycle_hip_ms:.3f} ms/cycle"
    )
    if times_hip[3] >= times_ref[3]:
        print("[bench] FAIL: HIP kernels did not beat baseline at M=3")
        failures += 1
    return failures


def main():
    failures = 0
    failures += check_correctness()
    failures += check_hip_graph_and_bench()
    if failures == 0:
        print("GATE: PASS")
        return 0
    print(f"GATE: FAIL ({failures})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
