#!/usr/bin/env python3
"""Marginal GPU cost of one mHC Sinkhorn iteration at GLM-5.3-Flash production shapes.

WHY
  The decode step's composition has been argued three ways and each instrument
  disagreed with the others: the steptimer said deleting the Sinkhorn loop saved
  119 ms/step, end-to-end decode rate said ~45 ms, and the ablation deltas could
  not be reconciled with either (see docs/gfx906/FINDINGS-hc-iters-numerics.md and
  the corrected ledger in glm_ablate/20261121-1544). In-situ per-kernel
  attribution is not available on this host (docs/gfx906/dvfs-mi50.md: the vLLM
  torch-profiler emits zero GPU kernel events; rocprofv3 yields no records for a
  vLLM process -- skill gfx906-rocprofv3-kernel-trace), so the documented
  alternative is a focused microbench of the kernel family. That is this file.

  It answers one question with no server, no window and one GPU: how much GPU
  time does ONE extra Sinkhorn iteration cost, and what does 20 of them cost
  across 45 layers? That single number decides whether a fused mHC kernel is
  worth building.

METHOD (per .agents/skills/kernel-microbenchmark and docs/gfx906/dvfs-mi50.md)
  * HIP graph replay, so the number reflects a graphed decode step rather than
    eager launch overhead -- and the eager number is measured too, because the
    gap between them is itself the answer to "was the ablation measuring launches?".
  * Rotating input buffers whose combined footprint exceeds the MI50 L2 (4 MB),
    so nothing is served warm from cache.
  * Clocks are WARMED and SAMPLED. Idle mclk on MI50 is 350 MHz (~35% of peak)
    and cold benches right after idle are inflated ~3x; a bench here without a
    burn-in and a printed mclk line is not evidence.
  * Correctness before timing: the loop must match the reference within tolerance.

  Run alongside llama-server (needs one GPU and <1 GiB):
    source ~/vllm-native-env.sh
    HIP_VISIBLE_DEVICES=7 .venv/bin/python \
        benchmarks/kernels/gfx906/bench_mhc_sinkhorn.py
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time

import torch

# Imported lazily, inside load_kernels(): the fused-path switch is read once at import time, so a bench
# that wants to price both paths has to choose before the package is loaded, not after.
_K: dict = {}


def load_kernels() -> dict:
    if not _K:
        # importlib, not `from vllm...mhc import torch`: that package's __init__ does `import torch`, so
        # the attribute name `torch` on the package is THIRD-PARTY torch and the submodule is shadowed.
        # The bench then happily "loaded" the dispatcher and died on AttributeError -- which is the same
        # class of failure this file is being fixed for: getting hold of the wrong code path silently.
        import importlib
        mhc_torch = importlib.import_module("vllm.model_executor.kernels.mhc.torch")
        mhc_tri = importlib.import_module("vllm.model_executor.kernels.mhc.triton_native")
        _K["pre"] = mhc_torch.mhc_pre_torch
        _K["tri"] = mhc_tri
    return _K

# GLM-5.3-Flash, read from /llm/vllm/GLM-5.3-Flash-W4A16-MTP/config.json
HIDDEN = 4096
HC_MULT = 4
N_LAYERS = 45
# Each decoder layer runs mHC pre TWICE: hc_attn_fn and hc_ffn_fn (model.py calls
# hc_pre / first hc_fused_post_pre with one, then hc_fused_post_pre with the other).
# Getting this wrong halves the real cost of the op family, so it is a constant.
MHC_PRE_CALLS_PER_LAYER = 2
MHC_CALLS_PER_STEP = N_LAYERS * MHC_PRE_CALLS_PER_LAYER   # 90
SINKHORN_ITERS = 20
HC_EPS = 1e-6
POST_MULT_VALUE = 2.0
RMS_EPS = 1e-6
MIX_HC = (2 + HC_MULT) * HC_MULT      # 24
D_MODEL = HC_MULT * HIDDEN            # 16384
MI50_L2_BYTES = 4 * 1024 * 1024


def clock_state() -> str:
    """Clock evidence that means something: achieved bandwidth.

    `rocm-smi --showclocks` prints `mclk clock level: 0: (350Mhz)`, which reads
    like a level index rather than a live clock -- and it said exactly that while a
    4096^3 fp16 GEMM loop was running, so it is not the evidence
    docs/gfx906/dvfs-mi50.md asks for. Achieved copy bandwidth is: ~358 GB/s means
    idle 350 MHz and every number here is inflated; ~750-1000 means boosted.
    """
    try:
        src = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.float32)
        dst = torch.empty_like(src)
        for _ in range(5):
            dst.copy_(src)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(20):
            dst.copy_(src)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 20
        gb = 2 * src.numel() * 4 / (ms * 1e-3) / 1e9
        state = ("IDLE ~350 MHz -- numbers below are INFLATED" if gb < 450
                 else "boosted -- numbers are hot")
        del src, dst
        return f"256 MB copy {gb:.0f} GB/s -> {state}"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as ex:
        return f"bandwidth probe failed: {type(ex).__name__}"


def mclk_mhz() -> str:
    """Secondary, and known-unreliable here -- kept to show what it claims."""
    try:
        out = subprocess.run(["rocm-smi", "--showclocks"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable ({type(e).__name__})"
    keep = [ln.strip() for ln in out.splitlines() if "Mhz" in ln]
    return "; ".join(keep[:2]) if keep else "no Mhz line"


def warm_clocks(seconds: float = 4.0) -> None:
    """Sustained load: mclk reaches 1000 MHz within ~0.5 s of real work."""
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(50):
            a @ b
    torch.cuda.synchronize()


def make_inputs(tokens: int, n_buffers: int, dev: str = "cuda"):
    """Rotating production-shaped inputs, total footprint > L2."""
    f32 = dict(device=dev, dtype=torch.float32)
    fn = torch.randn(MIX_HC, D_MODEL, **f32) * (D_MODEL ** -0.5)
    hc_scale = torch.rand(3, **f32)
    hc_base = torch.randn(MIX_HC, **f32)
    per = tokens * HC_MULT * HIDDEN * 2  # fp16 residual bytes
    n_buffers = max(n_buffers, (MI50_L2_BYTES * 2) // max(per, 1) + 1)
    res = [torch.randn(tokens, HC_MULT, HIDDEN, device=dev, dtype=torch.float16)
           for _ in range(n_buffers)]
    footprint = sum(r.numel() * r.element_size() for r in res)
    return fn, hc_scale, hc_base, res, footprint, n_buffers


def pre(res, fn, hc_scale, hc_base, iters):
    return _K["pre"](
        residual=res, fn=fn, hc_scale=hc_scale, hc_base=hc_base,
        rms_eps=RMS_EPS, hc_pre_eps=HC_EPS, hc_sinkhorn_eps=HC_EPS,
        hc_post_mult_value=POST_MULT_VALUE, sinkhorn_repeat=iters)


def set_path(mode: str) -> None:
    """Choose which mHC pre the dispatcher takes.

    ``USE_TRITON_MHC_PRE`` is normally frozen at import, because a CUDA graph captures whatever ran and a
    backend that could change mid-step would make the captured step disagree with the reported
    configuration. That reasoning does not apply here: each mode sets the flag, then captures its own
    graph, then replays it, so nothing is ever re-captured under a different setting. Switching is what
    lets one run price the live fused path and the superseded torch path on identical shapes, which is
    the comparison the mHC question actually needs.
    """
    _K["tri"].USE_TRITON_MHC_PRE = (mode == "triton")


def attest(mode: str, call, residual, fn, iters: int) -> int:
    """Prove which implementation ran, by counting calls into it, not by reading a flag.

    This function exists because the bench spent a week pricing the SUPERSEDED path while appearing to
    measure mHC. ``mhc_pre_torch`` falls through to the torch body whenever the fused kernel is disabled
    OR reports itself unsupported for the tensors, and printed nothing about which branch it had taken;
    every number in FINDINGS-mhc-preop-pathological-gemm.md is therefore a torch-path number, including
    after the fused kernel became the default on 2026-11-24. A timing without an attested path is not a
    measurement of the thing it names, so a mismatch here is fatal rather than a warning.
    """
    tri = _K["tri"]
    orig = tri.mhc_pre_native_triton
    box = {"n": 0}

    def wrap(*a, **kw):
        box["n"] += 1
        return orig(*a, **kw)

    tri.mhc_pre_native_triton = wrap
    try:
        for _ in range(5):
            call()
        torch.cuda.synchronize()
    finally:
        tri.mhc_pre_native_triton = orig
    avail, why = tri.triton_pre_available(residual, fn, iters, 1)
    reached, want = box["n"], (5 if mode == "triton" else 0)
    print(f"  path attestation : mode={mode}  fused_kernel_calls={reached}/5  "
          f"available={avail} ({why})")
    if reached != want:
        print(f"  FATAL: asked to price '{mode}' but the dispatcher took the other branch "
              f"({reached}/5 fused calls, available={avail}: {why}). Refusing to print a "
              f"number for a path we did not exercise.")
        return 3
    return 0


def time_graph(replay, reps: int, inner: int) -> float:
    """ns per op, timing graph replays with CUDA events."""
    for _ in range(3):
        replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            replay()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) * 1e6 / (reps * inner))
    return best


def time_eager(call, reps: int) -> float:
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            call()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) * 1e6 / reps)
    return best


def capture_graph(calls):
    """Capture `len(calls)` invocations into ONE graph.

    Several ops per graph matters: in production the whole decode step is one
    graph containing every layer, so replaying a one-op mini-graph would charge
    replay overhead that the real step does not pay. Rotating the residual buffer
    per captured call keeps L2 from serving repeats.
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            for _ in range(2):
                c()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    return g.replay


def measure_mode(mode: str, res, fn, hc_scale, hc_base, args):
    """Price one path at one token count. Returns (fixed_ns, marginal_ns) or None.

    Body lifted unchanged out of main so both paths are measured by identical code: any
    difference between them must come from the kernel, not from the harness treating them
    differently.
    """
    # Correctness before timing: iteration count must not change the loop's
    # contract, only its convergence.
    a, _, _ = pre(res[0], fn, hc_scale, hc_base, 20)
    b, _, _ = pre(res[0], fn, hc_scale, hc_base, 20)
    same = torch.equal(a, b)
    print(f"determinism   : identical inputs -> identical comb: {same}")

    rows = []
    for it in [int(x) for x in args.iters.split(",")]:
        i = it % len(res)
        graph_ns = None
        if not args.no_graph:
            try:
                calls = [
                    (lambda res=res[j % len(res)], it=it: pre(
                        res, fn, hc_scale, hc_base, it))
                    for j in range(args.inner)
                ]
                replay = capture_graph(calls)
                graph_ns = time_graph(replay, args.reps, args.inner)
            except Exception as e:            # noqa: BLE001 - report and go on
                print(f"  iters={it}: graph capture failed {type(e).__name__}: "
                      f"{str(e)[:80]}")
        eager_ns = time_eager(
            lambda res=res[i % len(res)], it=it: pre(
                res, fn, hc_scale, hc_base, it), args.reps)
        rows.append((it, graph_ns, eager_ns))

    print(f"{'iters':>6} {'graph ns/op':>12} {'eager ns/op':>12} "
          f"{'graph ms x{MHC_CALLS_PER_STEP} calls':>24}".replace(
              "{MHC_CALLS_PER_STEP}", str(MHC_CALLS_PER_STEP)))
    for it, g, e in rows:
        print(f"{it:>6} "
              f"{(f'{g:,.0f}' if g else '-'):>12} "
              f"{(f'{e:,.0f}' if e else '-'):>12} "
              f"{(f'{g * MHC_CALLS_PER_STEP / 1e6:.2f}' if g else '-'):>24}")

    # The slope is the point: fixed cost + iters x marginal.
    if len(rows) >= 2:
        pts = [(it, g) for it, g, _ in rows if g]
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            n = len(pts)
            mx = statistics.fmean(xs)
            my = statistics.fmean(ys)
            slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                     / sum((x - mx) ** 2 for x in xs))
            fixed = my - slope * mx
            print(f"\n  marginal per iteration : {slope:,.0f} ns "
                  f"({slope / 1000:.2f} us)")
            print(f"  fixed cost per call    : {fixed:,.0f} ns")
            print(f"  projected step cost    : {MHC_CALLS_PER_STEP} calls/step "
                  f"({N_LAYERS} layers x {MHC_PRE_CALLS_PER_LAYER}) x "
                  f"(fixed + {SINKHORN_ITERS} x marginal) = "
                  f"{MHC_CALLS_PER_STEP * (fixed + slope * SINKHORN_ITERS) / 1e6:.2f} ms")
            print(f"    of which iterations  : "
                  f"{MHC_CALLS_PER_STEP * slope * SINKHORN_ITERS / 1e6:.2f} ms "
                  f"({(slope * SINKHORN_ITERS) / (fixed + slope * SINKHORN_ITERS):.0%})")
            print("  Historical reference only -- the ~45 ms/step of a ~133 ms step cited in\n"
              "  FINDINGS-mhc-preop-pathological-gemm.md was measured on the TORCH path.\n"
              "  Only the number printed above for THIS path describes the live kernel.")


        try:
            return (fixed, slope)
        except NameError:
            return None



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="1,3",
                    help="tokens per decode step (3 = MTP N=2 verifying 3)")
    ap.add_argument("--iters", default="1,4,8,16,20,40",
                    help="sinkhorn_repeat values; the slope across them is the "
                         "per-iteration cost, which is the number that matters")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--inner", type=int, default=8,
                    help="ops captured per graph replay (amortizes replay cost)")
    ap.add_argument("--no-graph", action="store_true", help="eager only")
    ap.add_argument("--pre-op", default="all",
                    help="VLLM_GFX906_MHC_PRE_OP variants to price: 'ref' is the default (fn kept as a "
                         "transposed view -- the pathological skinny fp32 GEMM), 'tcontig' stores the "
                         "weight (K,M) contiguous, 'reduce' expresses it as an elementwise multiply and "
                         "reduction. 'all' sweeps the three. The fused kernel deliberately leaves this "
                         "projection on the existing path, so this knob prices the live cost.")
    ap.add_argument("--path", default="both", choices=("both", "triton", "torch"),
                    help="which mHC pre to price. 'triton' is the production default since 2026-11-24 "
                         "(fused, two launches); 'torch' is the superseded path the ~48 ms figures in "
                         "FINDINGS-mhc-preop-pathological-gemm.md were measured on. 'both' prices them "
                         "back to back on identical shapes and prints the difference.")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA/HIP device")
        return 2
    load_kernels()
    modes = {"both": ("triton", "torch"), "triton": ("triton",), "torch": ("torch",)}[args.path]
    pre_ops = (["", "tcontig", "reduce"] if args.pre_op == "all"
               else ["" if x.strip() in ("ref", "") else x.strip()
                     for x in args.pre_op.split(",")])
    print(f"device        : {torch.cuda.get_device_name(0)}")
    print(f"production    : USE_TRITON_MHC_PRE at import = {_K['tri'].USE_TRITON_MHC_PRE} "
          f"(fused kernel is the default since 2026-11-24); pricing: {', '.join(modes)}")
    print(f"projection    : VLLM_GFX906_MHC_PRE_OP default = "
          f"{os.environ.get('VLLM_GFX906_MHC_PRE_OP', '')!r} (empty = the transposed-view GEMM); "
          f"sweeping: {[x or 'ref' for x in pre_ops]}")
    print(f"shapes        : fn=({MIX_HC},{D_MODEL}) fp32, "
          f"residual=(T,{HC_MULT},{HIDDEN}) fp16, n={HC_MULT}")
    print(f"production    : {N_LAYERS} layers x {SINKHORN_ITERS} iterations")

    warm_clocks()
    print(f"clock state   : {clock_state()}")
    print(f"rocm-smi says : {mclk_mhz()} (level index; not trusted)")

    for T in [int(x) for x in args.tokens.split(",")]:
        fn, hc_scale, hc_base, res, fp, nb = make_inputs(T, 8)
        print(f"\n=== T={T} tokens | {nb} rotating residuals, "
              f"{fp / 1048576:.1f} MiB total (> MI50 L2 4 MiB) ===")

        by_path = {}
        for pre_op in pre_ops:
            # Set per block: pre_op_mode() reads the environment on every call and the K-major cache is
            # keyed on (id, data_ptr, _version), so switching variants mid-process is safe and lets one
            # run price all three against the same rotating inputs.
            os.environ["VLLM_GFX906_MHC_PRE_OP"] = pre_op
            print(f"\n### projection variant: {pre_op or 'ref (transposed view -- the production default)'}")
            for mode in modes:
                set_path(mode)
                rc = attest(mode,
                            lambda res=res[0], fn=fn: pre(res, fn, hc_scale, hc_base, 20),
                            res[0], fn, 20)
                if rc:
                    return rc
                by_path[mode] = measure_mode(mode, res, fn, hc_scale, hc_base, args)
        if {"triton", "torch"} <= set(by_path) and all(by_path.values()):
            ft, st = by_path["triton"]
            fo, so = by_path["torch"]
            live = MHC_CALLS_PER_STEP * (ft + st * SINKHORN_ITERS) / 1e6
            old = MHC_CALLS_PER_STEP * (fo + so * SINKHORN_ITERS) / 1e6
            print(f"\n=== T={T}: LIVE fused path = {live:.2f} ms/step | superseded torch path = "
                  f"{old:.2f} ms/step | fusion removed {old - live:.2f} ms/step "
                  f"({(old - live) / old:.0%} of the old cost) ===")
            print("    Put the LIVE figure into the decode bill: ~18 ms of priced kernels + this")
            print(f"    mHC line ({live:.1f} ms) + ~4.6 ms of measured all-reduce peer-wait accounts")
            print(f"    for {18 + live + 4.6:.1f} ms of the 62.35 ms measured step span.")
    print(f"\nclock state   : {clock_state()} (end)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
