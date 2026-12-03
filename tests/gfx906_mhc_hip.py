#!/usr/bin/env python3
"""Offline gate + HIP-graph benchmark for native HIP mHC kernels."""

import sys
import torch
import vllm._rocm_C  # noqa: F401
from vllm import ir
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.kernels.mhc.triton_native import mhc_pre_native_triton


def make_inputs(T, H=4096, with_norm=False, seed=42):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((T, H), dtype=torch.float16, device="cuda", generator=gen) * 0.25
    residual = torch.randn((T, 4, H), dtype=torch.float16, device="cuda", generator=gen) * 0.25
    post_in = torch.rand((T, 4, 1), dtype=torch.float32, device="cuda", generator=gen) * 2.0
    comb_in = torch.softmax(
        torch.randn((T, 4, 4), dtype=torch.float32, device="cuda", generator=gen),
        dim=-1,
    )
    fn = torch.randn((24, 4 * H), dtype=torch.float32, device="cuda", generator=gen) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device="cuda")
    hc_base = torch.randn((24,), dtype=torch.float32, device="cuda", generator=gen) * 0.05
    norm_weight = (
        torch.randn((H,), dtype=torch.float16, device="cuda", generator=gen) * 0.5 + 1.0
        if with_norm
        else None
    )
    return x, residual, post_in, comb_in, fn, hc_scale, hc_base, norm_weight


def check_correctness():
    failures = 0
    rms_eps = 1e-6
    hc_pre_eps = 1e-4
    hc_sink_eps = 1e-4
    post_mult = 2.0
    sink_iters = 20
    norm_eps = 1e-6
    H = 4096

    for T in (1, 2, 3, 4, 16, 128):
        for with_norm in (False, True):
            x, residual, post_in, comb_in, fn, hc_scale, hc_base, norm_w = make_inputs(
                T, H=H, with_norm=with_norm, seed=100 + T + (1000 if with_norm else 0)
            )

            # 1) mhc_post_gfx906
            if not with_norm:
                post_ref = mhc_post_torch(x, residual, post_in, comb_in)
                post_hip = torch.ops._rocm_C.mhc_post_gfx906(x, residual, post_in, comb_in)
                d_post = (post_hip.float() - post_ref.float()).abs().max().item()
                ok_post = d_post < 2e-3
                if not ok_post:
                    failures += 1
                print(f"[post] T={T:3d}: max_abs={d_post:.6f} -> {'PASS' if ok_post else 'FAIL'}")

            # 2) mhc_pre_gfx906
            pm_ref, cm_ref, li_ref = mhc_pre_torch(
                residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters
            )
            if norm_w is not None:
                li_ref = ir.ops.rms_norm(li_ref, norm_w, norm_eps)
            pm_hip, cm_hip, li_hip = torch.ops._rocm_C.mhc_pre_gfx906(
                residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters, norm_w, norm_eps
            )
            d_pm = (pm_hip - pm_ref).abs().max().item()
            d_cm = (cm_hip - cm_ref).abs().max().item()
            d_li = (li_hip.float() - li_ref.float()).abs().max().item()
            ok_pre = d_pm < 5e-5 and d_cm < 5e-5 and d_li < 2e-3
            if not ok_pre:
                failures += 1
            print(
                f"[pre ] T={T:3d} norm={str(with_norm):5s}: post_mix={d_pm:.7f} comb_mix={d_cm:.7f} "
                f"layer_in={d_li:.6f} -> {'PASS' if ok_pre else 'FAIL'}"
            )

            # 3) mhc_fused_post_pre_gfx906
            rc_ref = mhc_post_torch(x, residual, post_in, comb_in)
            fpm_ref, fcm_ref, fli_ref = mhc_pre_torch(
                rc_ref, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters
            )
            if norm_w is not None:
                fli_ref = ir.ops.rms_norm(fli_ref, norm_w, norm_eps)
            rc_hip, fpm_hip, fcm_hip, fli_hip = torch.ops._rocm_C.mhc_fused_post_pre_gfx906(
                x, residual, post_in, comb_in, fn, hc_scale, hc_base,
                rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters, norm_w, norm_eps
            )
            d_rc = (rc_hip.float() - rc_ref.float()).abs().max().item()
            d_fpm = (fpm_hip - fpm_ref).abs().max().item()
            d_fcm = (fcm_hip - fcm_ref).abs().max().item()
            d_fli = (fli_hip.float() - fli_ref.float()).abs().max().item()
            rel_fli = (fli_hip.float() - fli_ref.float()).norm().item() / max(
                fli_ref.float().norm().item(), 1e-6
            )
            li_tol = 5e-3 if with_norm else 2e-3
            ok_f = (
                d_rc < 2e-3
                and d_fpm < 5e-5
                and d_fcm < 5e-5
                and d_fli < li_tol
                and (not with_norm or rel_fli < 1e-3)
            )
            if not ok_f:
                failures += 1
            print(
                f"[fuse] T={T:3d} norm={str(with_norm):5s}: res={d_rc:.6f} post_mix={d_fpm:.7f} "
                f"comb_mix={d_fcm:.7f} layer_in={d_fli:.6f} rel_l2={rel_fli:.6f} -> {'PASS' if ok_f else 'FAIL'}"
            )
    return failures


def check_hip_graph_and_bench():
    failures = 0
    rms_eps = 1e-6
    hc_pre_eps = 1e-4
    hc_sink_eps = 1e-4
    post_mult = 2.0
    sink_iters = 20
    norm_eps = 1e-6
    H = 4096

    times_hip = {}
    times_ref = {}

    for T in (1, 3):
        x, residual, post_in, comb_in, fn, hc_scale, hc_base, norm_w = make_inputs(
            T, H=H, with_norm=True, seed=500 + T
        )

        # Warmup eager
        rc_e, pm_e, cm_e, li_e = torch.ops._rocm_C.mhc_fused_post_pre_gfx906(
            x, residual, post_in, comb_in, fn, hc_scale, hc_base,
            rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters, norm_w, norm_eps
        )
        g_hip = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_hip):
            rc_g, pm_g, cm_g, li_g = torch.ops._rocm_C.mhc_fused_post_pre_gfx906(
                x, residual, post_in, comb_in, fn, hc_scale, hc_base,
                rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters, norm_w, norm_eps
            )
        # Mutate inputs after capture, replay, and compare with eager on mutated inputs
        x.add_(0.125)
        residual.mul_(0.9)
        rc_e2, pm_e2, cm_e2, li_e2 = torch.ops._rocm_C.mhc_fused_post_pre_gfx906(
            x, residual, post_in, comb_in, fn, hc_scale, hc_base,
            rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters, norm_w, norm_eps
        )
        g_hip.replay()
        torch.cuda.synchronize()
        diff = max(
            (rc_g.float() - rc_e2.float()).abs().max().item(),
            (pm_g - pm_e2).abs().max().item(),
            (cm_g - cm_e2).abs().max().item(),
            (li_g.float() - li_e2.float()).abs().max().item(),
        )
        if diff > 1e-5:
            print(f"[graph] T={T} HIP graph replay mismatch: {diff}")
            failures += 1
        else:
            print(f"[graph] T={T} HIP graph capture+replay PASS (diff={diff:.6f})")

        # Baseline: mhc_post_torch + mhc_pre_native_triton + rms_norm
        def run_baseline():
            rc = mhc_post_torch(x, residual, post_in, comb_in)
            pm, cm, li = mhc_pre_native_triton(
                rc, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sink_eps, post_mult, sink_iters
            )
            li_n = ir.ops.rms_norm(li, norm_w, norm_eps)
            return rc, pm, cm, li_n

        run_baseline()
        g_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref):
            _ = run_baseline()
        g_ref.replay()
        torch.cuda.synchronize()

        iters = 300
        for _ in range(30):
            g_hip.replay()
            g_ref.replay()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(iters):
            g_hip.replay()
        end.record()
        torch.cuda.synchronize()
        t_hip_us = start.elapsed_time(end) * 1000.0 / iters

        start.record()
        for _ in range(iters):
            g_ref.replay()
        end.record()
        torch.cuda.synchronize()
        t_ref_us = start.elapsed_time(end) * 1000.0 / iters

        times_hip[T] = t_hip_us
        times_ref[T] = t_ref_us
        print(
            f"[bench] T={T} H={H} sinkhorn={sink_iters}: "
            f"baseline={t_ref_us:.1f} us, hip={t_hip_us:.1f} us, speedup={t_ref_us / t_hip_us:.2f}x"
        )

    cycle_ref_ms = 90 * times_ref[3] / 1000.0
    cycle_hip_ms = 90 * times_hip[3] / 1000.0
    print(
        f"[cycle] 90xM3: baseline={cycle_ref_ms:.3f} ms, hip={cycle_hip_ms:.3f} ms, "
        f"saved={cycle_ref_ms - cycle_hip_ms:.3f} ms/cycle"
    )
    if times_hip[3] >= times_ref[3]:
        print("[bench] FAIL: HIP kernel did not beat baseline at T=3, H=4096")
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
