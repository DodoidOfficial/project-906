#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Per-launch attribution of ONE GLM-5.3-Flash MoE layer-call at decode shapes.

Why this exists: the decode megakernel plan (docs/gfx906/plan-moe-megakernel.md)
hinges on a number nobody has measured directly — how many microseconds does
each launch in the per-layer chain actually cost at the GLM shapes, in the
regime serving runs in (graph replay, no host overhead). STATUS R5's "2.33 ms
per moe_experts call" was taken in ENFORCE_EAGER with the phase plugin, where
the bucket contains the Python dispatch of the whole modular-kernel call
(align wrapper, three torch.empty, two zeros, two GEMMs). Serving is FULL-graph
(FULL_DECODE_ONLY), where none of that host cost exists. Those two numbers
imply very different megakernel designs:

  * if gemm1+gemm2 dominate in ISOLATION -> the kernels' inner loop is the
    target (queue depth / ILP / bytes per launch), and fusing launches is
    decoration;
  * if the isolated chain is a small fraction of the serving-implied budget ->
    the time is NOT in these kernels and the launch count is not the lever.

The roofline is not in dispute: one layer-call at em=M*topk slots reads
em * (K*N1/2 + K2*N2/2) bytes of weights (gemm1 + gemm2), i.e. 36 MB for
M=3, so 44 calls/step ~ 1.6 GB/step ~ 1.6 ms at 1 TB/s. RETRACTED, was: "Measured MoE is ~76 % of a 122 ms step" -- that number is
the serving-implied BUDGET divided out of a step, not a measurement of MoE, and
reading it as a measurement sends you chasing a ghost. Measured here: the whole
chain graph-replayed is 110 us/call at M=3 (34.6 MB of weights, ~315 GB/s), so
~4.8 ms/step over 44 layer-calls -- about 19x BELOW the per-call budget implied by
a 122 ms step. MoE is not where the step goes. `x vs serv` > 5 says exactly this.

Shapes are the TP=8 per-rank GLM shapes (NOT the bench_moe_gemm_gfx906.py
Qwen3.5 defaults): E=288, topk=8, K(hidden)=4096, N1(gemm1 out)=512,
K2=N2_in=256, N2(gemm2 out)=4096, group-128 symmetric (no zp tensor).

Reports, per M in {1,2,3,4} (em=M*8; block_size_m=1 for em<=32):
  align / gemm1 / act / zero / gemm2 launch us + the graph-replayed whole chain
  + achieved GB/s per GEMM + the ratio to the serving-implied per-call budget.

VRAM: builds the expert tables in expert-chunks so the peak stays ~1 GB
(~470 MB of weights), which is what makes it runnable next to a loaded
llama-server. Timing next to a busy GPU is still a LIE for absolute numbers —
read it as a ratio between the rows, or run it on idle cards.

Usage (fork venv, env sourced, ONE gpu):
  source ~/vllm-native-env.sh
  CUDA_VISIBLE_DEVICES=0 python benchmarks/kernels/gfx906/bench_moe_glm_m1.py
  ... bench_moe_glm_m1.py --ms 1,3 --iters 50 --graph
  ... bench_moe_glm_m1.py --arms baseline,g2v3        # env-flip the dispatch
Flags:
  --ms 1,2,3,4        token counts to sweep (em = M*topk)
  --iters N           timed calls per phase (default 30)
  --graph             ALSO time under CUDA-graph replay (the serving regime)
  --arms a,b,c        repeat the sweep under these MoE dispatch env sets
  --quick             iters=10, ms=1,3 (for running alongside other work)
"""

import argparse
import os
import statistics
import sys

import torch

# ---- GLM-5.3-Flash, TP=8, per rank ------------------------------------------------
E = 288
TOPK = 8
HIDDEN = 4096            # gemm1 contraction K == gemm2 output N
N1 = 512                 # gemm1 output N  (2 * moe_intermediate / TP = 2*2048/8)
K2 = 256                 # gemm2 contraction K (moe_intermediate / TP)
GS = 128                 # quantization group size
MOE_CALLS_PER_STEP = 44  # 42 target MoE layers + 2 MTP draft passes
SERVING_STEP_MS = 122.0  # baseline, MTP N=2 (STATUS R10/R11)
SERVING_MOE_SHARE = 0.76  # STATUS R5 bucket share

DEV = "cuda"

# Dispatch env per arm (see csrc/rocm/moe_q_gemm_gfx906.cu::dispatch_moe_gemm_q4).
# An arm is an env set plus an optional "fuse the act into gemm2" switch
# (the bench mirrors what apply() does under VLLM_GFX906_MOE_FUSED2: no act
# launch, no output.zero_(), gemm1's buffer must not alias the output).
ARMS = {
    "baseline": {},                                   # current defaults
    "baseline_direct": {
        "VLLM_GFX906_MOE_DIRECT_TOPK": "1",
        "direct_topk": True,
    },
    "g1v2_off": {"VLLM_GFX906_MOE_G1V2": "0"},        # legacy gemm1 + zero
    "g2v3": {"VLLM_GFX906_MOE_G2V3": "1"},            # v3 single-CTA gemm2
    "m1_off": {"VLLM_GFX906_MOE_M1": "0"},            # legacy gemm2 <1,4>
    "fused2": {"VLLM_GFX906_MOE_FUSED2": "1", "fused2": True},
    "fused2_direct": {
        "VLLM_GFX906_MOE_FUSED2": "1",
        "VLLM_GFX906_MOE_DIRECT_TOPK": "1",
        "fused2": True,
        "direct_topk": True,
    },
    "g1v3_256": {"VLLM_GFX906_MOE_G1V3": "1"},
    "g1v3_512": {"VLLM_GFX906_MOE_G1V3": "2"},
    "f2v2_512": {
        "VLLM_GFX906_MOE_FUSED2": "1",
        "VLLM_GFX906_MOE_FUSED2_V2": "1",
        "fused2": True,
    },
    "f2v2_256": {
        "VLLM_GFX906_MOE_FUSED2": "1",
        "VLLM_GFX906_MOE_FUSED2_V2": "2",
        "fused2": True,
    },
    "g1v3_f2v2_direct": {
        "VLLM_GFX906_MOE_G1V3": "1",
        "VLLM_GFX906_MOE_FUSED2": "1",
        "VLLM_GFX906_MOE_FUSED2_V2": "1",
        "VLLM_GFX906_MOE_DIRECT_TOPK": "1",
        "fused2": True,
        "direct_topk": True,
    },
}

_PATH_NAMES = {
    0: "legacy <1,4> gemm1",
    1: "v2 gemm2 (512t lane-col)",
    2: "legacy <1,4> gemm2",
    3: "<1,2> gemm1",
    4: "v2 gemm1 (SLICE=512, direct-store)",
    5: "v3 gemm2 (single CTA / token)",
    6: "fused act+gemm2+topk reduce (path 6)",
    7: "fused2 NPT=1 (BN=64)",
    8: "g1v2 NPT=1 (BN=64)",
}


def _repack_chunked(K: int, N: int, chunk: int = 24) -> tuple[torch.Tensor,
                                                              torch.Tensor]:
    """Random symmetric (zp=8) W4 weights in the kernel's repacked layout.

    Builds the source GPTQ K-first int32 [E, K/8, N] `chunk` experts at a time
    (a full-E int32 source plus the repack temporaries is what would blow the
    VRAM budget) and repacks with the production helper so the layout is
    byte-for-byte what the model loads.
    """
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
        _repack_w4a16_gptq_kfirst_layout,
    )

    K8 = K // 8
    groups = K // GS
    wq = torch.empty(E, K8, N, dtype=torch.int32, device=DEV)
    sc = torch.empty(E, groups, N, dtype=torch.float16, device=DEV)
    for e0 in range(0, E, chunk):
        n = min(chunk, E - e0)
        src = torch.randint(0, (1 << 31) - 1, (n, K8, N), dtype=torch.int32,
                            device=DEV)
        scales = (torch.rand(n, groups, N, device=DEV) * 0.08 + 0.005).half()
        q, s, zp = _repack_w4a16_gptq_kfirst_layout(src, scales, None, N)
        assert zp is None, "symmetric path expected"
        wq[e0:e0 + n] = q
        sc[e0:e0 + n] = s
        del src, scales, q, s
    torch.cuda.empty_cache()
    return wq, sc


def _time(fn, iters: int) -> float:
    """us/call, eager stream, CUDA events around the whole batch (min-biased:
    median of per-iteration events is pointless when a call is ~30 us)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(starts, stops)) * 1000.0 / iters


def _time_graph(fn, iters: int, per_graph: int = 8) -> float:
    """us/call with the launch sequence captured into a CUDA graph and
    replayed — the regime serving runs in (no host dispatch between launches).
    """
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per_graph):
            fn()
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    reps = max(1, iters // per_graph)
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        t0.record()
        for _ in range(reps):
            g.replay()
        t1.record()
        torch.cuda.synchronize()
        samples.append(t0.elapsed_time(t1) * 1000.0 / (reps * per_graph))
    return min(samples), statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,2,3,4")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--arms", default="baseline")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--act-limit", type=float, default=10.0,
                    help="swiglu clamp limit (GLM-5.3 config = 10.0; "
                         "0 = plain silu_and_mul)")
    args = ap.parse_args()
    if args.quick:
        args.ms, args.iters = "1,3", 10

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
        apply_moe_activation,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    props = torch.cuda.get_device_properties(0)
    print(f"# gpu0 = {props.name}, gpus visible = {torch.cuda.device_count()}")
    print(f"# shapes: E={E} topk={TOPK} K={HIDDEN} N1={N1} K2={K2} N2={HIDDEN} "
          f"group={GS} (symmetric, no zp)")
    print(f"# serving reference: {SERVING_STEP_MS:.0f} ms/step x "
          f"{SERVING_MOE_SHARE:.0%} MoE / {MOE_CALLS_PER_STEP} calls = "
          f"{SERVING_STEP_MS * 1000 * SERVING_MOE_SHARE / MOE_CALLS_PER_STEP:.0f}"
          f" us per layer-call implied\n")

    print("building expert tables (chunked) ...", flush=True)
    w1, s1 = _repack_chunked(HIDDEN, N1)
    w2, s2 = _repack_chunked(K2, HIDDEN)
    empty_w = torch.empty(0, dtype=torch.float32, device=DEV)
    empty_z = torch.empty(0, dtype=torch.int32, device=DEV)
    # GLM-5.3 config.swiglu_limit = 10.0 -> the production activation is
    # silu_and_mul_with_clamp(out, in, 10.0, 1.0, 0.0), NOT plain silu_and_mul.
    # Bench the one that runs (a fused act that drops the clamp is a silent
    # numerics change -- see docs/gfx906/plan-moe-megakernel.md §3.1).
    act_cfg = ApplyMoEActivationConfig(
        clamp_limit=None if args.act_limit == 0 else args.act_limit)
    print(f"# activation: silu, clamp_limit={act_cfg.clamp_limit} "
          f"alpha={act_cfg.alpha} beta={act_cfg.beta}\n")

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm not in ARMS:
            print(f"unknown arm {arm!r}; have {sorted(ARMS)}", file=sys.stderr)
            return 2
        for k, v in ARMS[arm].items():
            if k in ("fused2", "direct_topk"):
                continue   # bench-side switch, not an env knob
            os.environ[k] = v
        for k in ("VLLM_GFX906_MOE_G1V2", "VLLM_GFX906_MOE_G2V3",
                  "VLLM_GFX906_MOE_M1", "VLLM_GFX906_MOE_FUSED2",
                  "VLLM_GFX906_MOE_G1V3", "VLLM_GFX906_MOE_FUSED2_V2",
                  "VLLM_GFX906_MOE_DIRECT_TOPK"):
            if k not in ARMS[arm]:
                os.environ.pop(k, None)

        f2 = bool(ARMS[arm].get("fused2"))
        direct = bool(ARMS[arm].get("direct_topk"))
        print(f"== arm {arm}: "
              f"{({k: v for k, v in ARMS[arm].items() if k not in ('fused2', 'direct_topk')} or 'defaults (G1V2 on, G2V3 off, M1 on)')}"
              f"{'  [act fused into gemm2: no act launch, no zero]' if f2 else ''}"
              f"{'  [direct_topk: no align]' if direct else ''}")
        hdr = (f"{'M':>2} {'em':>3} {'bm':>3} | {'align':>7} {'gemm1':>8} "
               f"{'act':>7} {'gzero':>7} {'gemm2':>8} | {'chain':>8} "
               f"{'g1 GB/s':>8} {'g2 GB/s':>8} | {'x vs serv':>9}")
        print(hdr)
        for M in [int(m) for m in args.ms.split(",")]:
            em = M * TOPK
            bm = 1 if em <= 32 else (8 if em > 512 else 4)
            x = torch.randn(M, HIDDEN, device=DEV, dtype=torch.float16)
            topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32,
                                    device=DEV)
            topk_w = torch.rand(em, device=DEV, dtype=torch.float32)
            w1_out = torch.empty(em, N1, dtype=torch.float16, device=DEV)
            act_out = torch.empty(em, K2, dtype=torch.float16, device=DEV)
            out = torch.empty(M, HIDDEN, dtype=torch.float16, device=DEV)

            direct_arange = torch.arange(em, dtype=torch.int32, device=DEV)
            direct_ntp = torch.tensor([em], dtype=torch.int32, device=DEV)

            def align():
                if direct and bm == 1 and em <= 32:
                    return direct_arange, topk_ids.reshape(-1), direct_ntp
                return moe_align_block_size(topk_ids, bm, E, None)

            sorted_ids, expert_ids, ntp = align()
            ids = (sorted_ids, expert_ids, ntp)

            def g1():
                ops.moe_gptq_gemm_gfx906(
                    x, w1_out, w1, s1, empty_z, empty_w, *ids, TOPK, bm, False,
                    0, 0)

            def act():
                apply_moe_activation(MoEActivation.SILU, act_out, w1_out,
                                     activation_config=act_cfg)

            def zero2():
                out.zero_()

            def g2():
                if f2:
                    ops.moe_gptq_gemm_gfx906(
                        w1_out, out, w2, s2, empty_z, topk_w, *ids, 1, bm, True,
                        TOPK, 0, act_cfg.clamp_limit or -1.0, act_cfg.alpha,
                        True)
                else:
                    ops.moe_gptq_gemm_gfx906(
                        act_out, out, w2, s2, empty_z, topk_w, *ids, 1, bm, True,
                        TOPK, 0)

            def chain():
                s, e, p = align()
                i = (s, e, p)
                ops.moe_gptq_gemm_gfx906(x, w1_out, w1, s1, empty_z, empty_w,
                                         *i, TOPK, bm, False, 0, 0)
                if f2:
                    ops.moe_gptq_gemm_gfx906(
                        w1_out, out, w2, s2, empty_z, topk_w, *i, 1, bm, True,
                        TOPK, 0, act_cfg.clamp_limit or -1.0, act_cfg.alpha,
                        True)
                    return
                apply_moe_activation(MoEActivation.SILU, act_out, w1_out,
                                     activation_config=act_cfg)
                out.zero_()
                ops.moe_gptq_gemm_gfx906(act_out, out, w2, s2, empty_z, topk_w,
                                         *i, 1, bm, True, TOPK, 0)

            # Which tiles did the dispatcher actually take? (marker is
            # read-and-reset; kernels use CAS atomics so outputs are not
            # bit-reproducible -- the marker is the only deterministic check.)
            ops.take_moe_m1_dispatch_path()
            g1()
            p1 = ops.take_moe_m1_dispatch_path()
            g2()
            p2 = ops.take_moe_m1_dispatch_path()

            t_align = 0.0 if (direct and bm == 1 and em <= 32) else _time(align, args.iters)
            t_g1 = _time(g1, args.iters)
            t_act = 0.0 if f2 else _time(act, args.iters)
            t_zero = 0.0 if f2 else _time(zero2, args.iters)
            t_g2 = _time(g2, args.iters)
            chain_us = t_align + t_g1 + t_act + t_zero + t_g2

            uniq1 = len(torch.unique(expert_ids))
            b1 = uniq1 * HIDDEN * N1 / 2.0
            b2 = uniq1 * K2 * HIDDEN / 2.0
            gbs1 = b1 / (t_g1 * 1e-6) / 1e9
            gbs2 = b2 / (t_g2 * 1e-6) / 1e9
            implied = SERVING_STEP_MS * 1000 * SERVING_MOE_SHARE / MOE_CALLS_PER_STEP

            row = (f"{M:>2} {em:>3} {bm:>3} | {t_align:7.1f} {t_g1:8.1f} "
                   f"{t_act:7.1f} {t_zero:7.1f} {t_g2:8.1f} | {chain_us:8.1f} "
                   f"{gbs1:8.0f} {gbs2:8.0f} | {implied / chain_us:8.1f}x")
            print(row)
            print(f"     gemm1 path={p1} ({_PATH_NAMES.get(p1, '?')}), "
                  f"gemm2 path={p2} ({_PATH_NAMES.get(p2, '?')}), "
                  f"{uniq1}/{em} distinct experts, "
                  f"{(b1 + b2) / 1e6:.1f} MB of weights per call")
            if args.graph:
                _, med = _time_graph(chain, args.iters)
                print(f"     graph-replayed whole chain: {med:.1f} us/call "
                      f"({implied / med:.1f}x below the serving-implied "
                      f"{implied:.0f} us)")
        print()

    print("# read: 'x vs serv' > 5 means the serving MoE time is NOT this")
    print("# chain's GPU work (host dispatch / collectives / other buckets),")
    print("# and launch fusion cannot recover it. ~1-2x means it IS this chain.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
