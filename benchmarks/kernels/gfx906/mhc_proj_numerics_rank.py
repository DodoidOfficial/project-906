#!/usr/bin/env python3
"""Rank the mHC projection numerics risk against two SERVED calibration points.

Why this is not just "another rel-err check". Two mHC pre variants have already been
measured in a served window against the same reference, with the same logprob witness
and the same same-boot floor (window 20261128-0337, c=1, 2k, logprob floor 0.0528 nats):

    tcontig  max|d logp| = 0.0338 nats   -> BELOW floor, promoted
    reduce   max|d logp| = 0.0696 nats   -> ABOVE floor, rejected

Both differ from the reference in exactly one way: the summation order of
`mixes = x @ fn.T` over K=16384. So the offline relative error of those same two variants
can CALIBRATE the proxy, and a third variant's error can then be read as a prediction
against a floor we measured rather than against a feeling. `reduce` is the falsification
arm: if the proxy ranks it below tcontig, the proxy is wrong and says nothing.

What this proves: that the fused split-K projection's arithmetic difference from
`tcontig` is no larger, through the sinkhorn tail, than the difference of a variant whose
served logprob delta is known to sit below the floor.

What this does NOT prove: the served delta itself. It is a monotone proxy -- logits are
downstream of 45 layers of recurrent residual mixing, and nothing here measures that
chain. The prediction it produces is an ordering with a scale, not a measurement, and it
is labelled as such below.

Run: .venv/bin/python benchmarks/kernels/gfx906/mhc_proj_numerics_rank.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

HC, HID = 4, 4096
K = HC * HID                     # 16384
MIX = HC * 2 + HC * HC           # 24

# Served max|d logp| against the reference path, window 20261128-0337.
SERVED = {"tcontig": 0.03375, "reduce": 0.06959}
FLOOR = 0.05281                  # same-boot drift floor, same window


def relerr(a: torch.Tensor, ref: torch.Tensor) -> float:
    """max |a-ref| / max|ref| -- same normalisation the Triton gate uses."""
    a = a.double()
    ref = ref.double()
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


def tail(mixes: torch.Tensor, x: torch.Tensor, hc_base, hc_scale):
    """Push mixes through the sinkhorn tail and return comb_mix.

    The raw projection error is not what propagates: comb_mix is what multiplies the
    residual stream 45 times, and softmax/Sinkhorn can damp or amplify. Measuring the
    error AFTER the tail is the whole reason this script exists.
    """
    import triton
    import vllm.model_executor.kernels.mhc.triton_native as tn
    T = mixes.shape[0]
    dev = mixes.device
    pre = torch.empty(T, HC, dtype=torch.float32, device=dev)
    post = torch.empty(T, HC, dtype=torch.float32, device=dev)
    comb = torch.empty(T, HC * HC, dtype=torch.float32, device=dev)
    # The REAL activation as the rmsnorm input: zeros would make rstd a constant 1000 and
    # saturate every sigmoid, which turns the tail into a step function and reports zero
    # error for any input difference. That would be a gate that passes by being blind.
    res = x
    tn._mix_sink_kernel[(T,)](
        res, mixes.contiguous(), hc_scale, hc_base, pre, post, comb,
        res.stride(0), mixes.stride(0),
        HC=HC, HC2=4, HC3=MIX, HC_HIDDEN=K, ITERS=20, BLOCK=1024,
        rms_eps=1e-6, hc_pre_eps=1e-6, sink_eps=1e-6, post_mult=1.0, num_warps=8)
    return comb, pre, post


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=3, help="rows/step (decode is 1-3)")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--max-seconds", type=float, default=240.0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1

    import time
    t0 = time.time()
    os.environ["VLLM_GFX906_MHC_PRE_OP"] = "tcontig"
    from vllm import gfx906_mhc
    import triton
    import vllm.model_executor.kernels.mhc.triton_native as tn

    # Accumulate the worst case across seeds; a single seed is one draw of the
    # conditioning, and 45-layer recurrence punishes bad conditioning.
    agg: dict[str, list[float]] = {k: [] for k in
                                   ("ref", "tcontig", "reduce", "fused",
                                    "fz_vs_tc_mix", "fz_vs_tc_comb",
                                    "tc_vs_ref_comb", "rd_vs_ref_comb")}
    for seed in range(a.seeds):
        g = torch.Generator(device="cuda").manual_seed(100 + seed)
        res = torch.randn(a.T, K, generator=g, device="cuda",
                          dtype=torch.float16) * 0.5
        x = res.float()
        fn = torch.randn(MIX, K, generator=g, device="cuda",
                         dtype=torch.float32) * 0.02
        hc_scale = (torch.rand(3, generator=g, device="cuda") * 0.5 + 0.75)
        hc_base = torch.randn(MIX, generator=g, device="cuda") * 0.1

        exact = (x.double() @ fn.double().t())                  # ground truth
        ref = x @ fn.t()                                         # reference: B transposed
        tc = gfx906_mhc.pre_mixes(x, fn)                         # (K,M) contiguous GEMM
        # reduce: the eager (T,M,K) broadcast-and-sum. Capped at decode T on purpose.
        rd = (gfx906_mhc.fn_kmajor(fn) * x.unsqueeze(-1)).sum(1)
        fused = torch.zeros(a.T, MIX, dtype=torch.float32, device="cuda")
        split = tn._proj_split(a.T, K)
        tn._pre_mixes_kernel[(a.T, split)](
            res, fn, fused, res.stride(0), fn.stride(0), fused.stride(0),
            K=K, MIX=MIX, MIXP=triton.next_power_of_2(MIX),
            BLOCK_K=tn.PROJ_BLOCK_K, SPLIT=split, num_warps=8)

        agg["ref"].append(relerr(ref, exact))
        agg["tcontig"].append(relerr(tc, exact))
        agg["reduce"].append(relerr(rd, exact))
        agg["fused"].append(relerr(fused, exact))
        agg["fz_vs_tc_mix"].append(relerr(fused, tc))

        # ---- through the sinkhorn tail -------------------------------------
        c_ref, p_ref, o_ref = tail(ref, x, hc_base, hc_scale)
        c_tc, p_tc, o_tc = tail(tc, x, hc_base, hc_scale)
        c_rd, _, _ = tail(rd, x, hc_base, hc_scale)
        c_fz, p_fz, o_fz = tail(fused, x, hc_base, hc_scale)
        agg["tc_vs_ref_comb"].append(relerr(c_tc, c_ref))
        agg["rd_vs_ref_comb"].append(relerr(c_rd, c_ref))
        agg["fz_vs_tc_comb"].append(relerr(c_fz, c_tc))
        if time.time() - t0 > a.max_seconds:
            print(f"  (stopped after {a.max_seconds}s wall, {seed + 1} seeds)")
            break

    w = {k: max(v) for k, v in agg.items()}      # worst case over seeds
    n = len(agg["fused"])
    print(f"mHC projection numerics ranking -- T={a.T}, K={K}, MIX={MIX}, "
          f"{n} seeds, worst case (sinkhorn tail included)")
    print(f"  ground truth: fp64. errors are max|a-b| / max|ref|.\n")
    print("  vs fp64 exact (the projection itself):")
    for k, lbl in (("ref", "reference transposed-view GEMM"),
                   ("tcontig", "tcontig (K,M) contiguous"),
                   ("reduce", "reduce  (T,M,K) broadcast"),
                   ("fused", "fused   split-K Triton")):
        print(f"    {lbl:32} {w[k]:.3e}")
    print("\n  after the sinkhorn tail, comb_mix (what the 45 layers multiply):")
    print(f"    tcontig vs reference          {w['tc_vs_ref_comb']:.3e}")
    print(f"    reduce  vs reference          {w['rd_vs_ref_comb']:.3e}")
    print(f"    fused   vs tcontig            {w['fz_vs_tc_comb']:.3e}")

    # ---- calibrate the proxy on the two served measurements ----------------
    def predict(variant: str) -> float:
        comb = {"tcontig": w["tc_vs_ref_comb"], "reduce": w["rd_vs_ref_comb"]}[variant]
        return SERVED[variant] / comb if comb > 0 else float("nan")

    k_tc, k_rd = predict("tcontig"), predict("reduce")
    pred = w["fz_vs_tc_comb"] * k_tc
    pred_rd = w["rd_vs_ref_comb"] * k_rd
    print("\n  calibration (nats per unit of comb relative error):")
    print(f"    from tcontig  k = {k_tc:.4e}   (served 0.0338 nats)")
    print(f"    from reduce   k = {k_rd:.4e}   (served 0.0696 nats)")
    # `reduce` is self-consistent by construction here, so the informative agreement is
    # whether the two calibration constants agree with each other: if a linear proxy
    # maps both measured variants correctly with the same k, it is worth using.
    agree = max(k_tc, k_rd) / max(min(k_tc, k_rd), 1e-30)
    agree_txt = ("proxy is at least self-consistent" if agree < 4
                 else "PROXY NOT LINEAR -- the prediction below is unsupported")
    print(f"    agreement between the two constants: {agree:.2f}x  ({agree_txt})")
    print(f"\n  PREDICTION (proxy, not measurement): fused vs tcontig served "
          f"max|d logp| ~= {pred:.4f} nats")
    print(f"    same-boot floor {FLOOR:.4f} nats -> "
          f"{'BELOW floor' if pred < FLOOR else 'ABOVE floor'}"
          f"   (tcontig's measured value was {SERVED['tcontig']:.4f})")
    print("\n  provenance: GLM-shape, offline, single-op + tail. The served logprob delta")
    print("  is NOT measured here; this ranks risk against two variants whose served")
    print("  deltas are known, which is a prediction with a calibration, not a verdict.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
