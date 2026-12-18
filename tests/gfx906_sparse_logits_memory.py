#!/usr/bin/env python3
"""Device-memory and cost gate for the sparse indexer's PREFILL logits path.

Why this exists: the sparse arms of window 20261124-0042 completed 0/4 requests at 32k
and died allocating, and the recorded cause was the torch fallback building an
[H, M, N] fp32 score tensor. `fp8_mqa_logits_tiled` was committed nine hours AFTER that
window and has never been re-tested in a boot. Its numerical gates
(tests/gfx906_mqa_logits_tiled.py, 30 tests) prove it computes the right numbers; nothing
here or anywhere else has measured what it COSTS at the shapes that killed the window.
That is the gap this closes, because a boot spent discovering an OOM is a boot wasted.

Three claims are gated, in the order they would have failed the window:

  1. MEMORY. Peak device bytes must be linear in M*N with a slope of ~4 B/element (the
     fp32 [M, N] result the caller's top-k reads) plus the dequantised q/k. A hidden
     H*M*N term -- the exact defect -- must not reappear. The fallback's peak is computed
     analytically and compared; running the fallback at these shapes would be the OOM.
  2. CORRECTNESS AT SCALE. Masked regions must still read -inf, and sampled rows must
     match a float64 reference. Correct-at-M-64 is not correct-at-M-2048 for free: block
     scheduling changes, and the grid is what changes first.
  3. COST. ms per call, per chunk. The indexer's own cost has been ABSENT from every
     step table this project has, because every one of them ran the dense scaffold with
     "indexer built, never run". A number here is what the served gate can be checked
     against, and what tells us whether sparse is worth its indexer at all.

Exit codes are the verdict: 0 pass, 1 failed, 3 refused because the box had too little
free memory to measure honestly (llama.cpp holds a share of all eight cards). Absolute
milliseconds are co-tenant contaminated and are reported as such; bytes are not.
"""
import json
import os
import sys
import time

import torch

CFG = os.path.join(os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP"), "config.json")
N_LONG = 32768          # the context that OOMed
M_PRODUCTION = 4096     # max_num_batched_tokens: the biggest chunked-prefill row count
HEADROOM = 1 << 30      # never probe closer than 1 GiB to the edge


def prod_heads():
    """Indexer shape from the checkpoint, not from a constant in this file."""
    try:
        c = json.load(open(CFG))
        d = c.get("text_config", c)
        return int(d["index_n_heads"]), int(d["index_head_dim"])
    except Exception as exc:  # noqa: BLE001
        print(f"  note: {exc.__class__.__name__} reading {CFG}; using 32/128")
        return 32, 128


def make(M, H, D, N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(M, H, D, generator=g, device="cuda", dtype=torch.float32).to(
        torch.float8_e4m3fn)
    k = torch.randn(N, D, generator=g, device="cuda", dtype=torch.float32).to(
        torch.float8_e4m3fn)
    scale = torch.rand(N, 1, generator=g, device="cuda", dtype=torch.float32) + 0.25
    w = torch.randn(M, H, generator=g, device="cuda", dtype=torch.float32)
    ks = torch.zeros(M, dtype=torch.int32, device="cuda")
    ke = torch.linspace(1, N, M).round().to(torch.int32).to("cuda")
    return q, (k, scale), w, ks, ke


def peak_bytes(fn, iters=3):
    """Peak device bytes attributed to fn, measured not estimated."""
    fn()                      # warm: triton compile + allocator pools
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del _
    torch.cuda.empty_cache()
    return peak


def timed(fn, iters=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def ref_rows(q, kv, w, ks, ke, rows):
    """float64 reference for selected rows only -- full [M,N] in f64 is the thing
    this whole exercise is about not allocating."""
    k_fp8, scale = kv
    kk = k_fp8.to(torch.float64)
    qq = q.to(torch.float64)
    sc = scale.to(torch.float64).reshape(-1)
    out = {}
    for i in rows:
        lo, hi = int(ks[i]), int(ke[i])
        s = (qq[i] @ kk[lo:hi].T) * sc[lo:hi]
        out[i] = (s.relu() * w[i].to(torch.float64)[:, None]).sum(0)
    return out


def main() -> int:
    if not torch.cuda.is_available():
        print("REFUSED: no GPU")
        return 3
    H, D = prod_heads()
    dev_free, _total = torch.cuda.mem_get_info()
    print(f"device free={dev_free/2**30:.2f} GiB  indexer H={H} D={D}")
    print(f"{'M':>6} {'N':>7} {'tiled peak':>12} {'B/elem':>8} "
          f"{'fallback peak':>14} {'ratio':>6} {'ms':>9}")

    fails = 0
    measured = []
    for M in (512, 1024, 2048, M_PRODUCTION):
        args = make(M, H, D, N_LONG, seed=M)
        q, kv, w, ks, ke = args
        # out[M,N] fp32 + dequantised q[M,H,D] fp16 + k[N,D] fp16. This is the floor
        # the kernel is allowed to cost; anything with an H in front of M*N is the bug.
        expect = M * N_LONG * 4 + M * H * D * 2 + N_LONG * D * 2
        need = expect + HEADROOM
        free_now = torch.cuda.mem_get_info()[0]
        if free_now < need:
            print(f"{M:>6} {N_LONG:>7} {'-- skipped --':>12}  free "
                  f"{free_now/2**30:.2f} GiB < needed {need/2**30:.2f} GiB")
            del q, kv, w, ks, ke, args
            continue
        peak = peak_bytes(lambda: R_fp8_mqa_logits_tiled(*args))
        ms = timed(lambda: R_fp8_mqa_logits_tiled(*args))
        per_elem = peak / (M * N_LONG)
        # The fallback, analytically: einsum builds [H,M,N] in bf16 then .float()
        # makes an fp32 of the same, both live at once, plus two bool [M,N] masks and
        # the fp32 result. Deliberately generous to the fallback (no allocator
        # overhead, no mask temporaries beyond the two named).
        fb = H * M * N_LONG * 2 + H * M * N_LONG * 4 + M * N_LONG * 1 * 2 + M * N_LONG * 4
        print(f"{M:>6} {N_LONG:>7} {peak/2**20:>10.1f}MB {per_elem:>8.2f} "
              f"{fb/2**20:>12.1f}MB {fb/max(peak,1):>6.1f}x {ms:>9.2f}")
        measured.append((M, peak, per_elem, ms))

        # 2. correctness at scale
        out = R_fp8_mqa_logits_tiled(*args)
        rows = sorted(set(torch.linspace(0, M - 1, 32).round().int().tolist()
                          + [0, M - 1, M // 2]))
        bad_inf = 0
        for i in rows:
            lo, hi = int(ks[i]), int(ke[i])
            if hi < N_LONG and not torch.all(out[i, hi:] == float("-inf")):
                bad_inf += 1
        # Compare only inside each row's valid K range: outside it the reference has
        # nothing to say and the kernel's answer is -inf, checked separately above.
        got = out[rows].to(torch.float64)
        rf = ref_rows(*args, rows)
        worst_rel = 0.0
        for j, i in enumerate(rows):
            lo, hi = int(ks[i]), int(ke[i])
            seg, rr = got[j][lo:hi], rf[i]
            if seg.numel() != rr.numel():
                print(f"       FAIL row {i}: valid-range length {seg.numel()} "
                      f"vs reference {rr.numel()}")
                fails += 1
                continue
            if seg.numel():
                d = (seg - rr).abs() / rr.abs().clamp(min=1.0)
                worst_rel = max(worst_rel, d.max().item())
        if bad_inf:
            print(f"       FAIL {bad_inf}/{len(rows)} rows leak values outside "
                  f"the valid K range")
            fails += 1
        print(f"       numerics: worst rel {worst_rel:.2e} over {len(rows)} rows"
              + ("" if worst_rel <= 1e-3 else "  <- FAIL"))
        if worst_rel > 1e-3:
            print(f"       FAIL float64 agreement at M={M}: rel={worst_rel:.2e}")
            fails += 1
        del out, args, q, kv, w, ks, ke
        torch.cuda.empty_cache()

    if len(measured) < 2:
        print("REFUSED: too little free device memory to test scaling; "
              "run this when nothing is serving")
        return 3

    print("\n== scaling ==")
    (m0, p0, e0, _), (m1, p1, e1, _) = measured[0], measured[-1]
    slope = (p1 - p0) / ((m1 - m0) * N_LONG)
    print(f"  marginal bytes per [M,N] element between M={m0} and M={m1}: {slope:.2f} B")
    if not 3.0 <= slope <= 5.5:
        print(f"  FAIL slope {slope:.2f} B/element: expected ~4 (fp32 result). "
              "A slope near 4*(1+H) means the [H,M,N] intermediate is back.")
        fails += 1
    if measured and measured[-1][1] > 1.25 * (measured[-1][0] * N_LONG * 4
                                             + measured[-1][0] * H * D * 2
                                             + N_LONG * D * 2):
        print("  FAIL peak exceeds result+dequant by >25% -- unexplained scratch")
        fails += 1
    prod_mb = None
    if measured:
        # Extrapolate to the production chunk size from the measured linear fit.
        b = p0 - slope * m0 * N_LONG
        prod_mb = (slope * M_PRODUCTION * N_LONG + b) / 2**20
        last = measured[-1]
        ms_per_row = last[3] / last[0]
        print(f"  measured largest M={last[0]}: {last[1]/2**20:.0f} MB, {last[3]:.2f} ms"
              f"  ({last[3]/last[0]*1e3:.1f} us per query row)")
        print(f"  extrapolated at M={M_PRODUCTION}, N={N_LONG}: {prod_mb:.0f} MB, "
              f"~{ms_per_row*M_PRODUCTION:.2f} ms per indexer prefill chunk")
        print(f"  (fallback would need ~{H}x the score memory at the same shape)")
        budget = 8192  # MB; MI50 is 32 GiB with weights resident. Generous on purpose.
        if prod_mb > budget:
            print(f"  FAIL extrapolation {prod_mb:.0f} MB exceeds {budget} MB budget")
            fails += 1
    print(f"\n  note: ms values include llama.cpp co-tenancy on all eight cards;"
          f" bytes do not.")
    if fails:
        print(f"SPARSE-LOGITS GATE: FAIL ({fails})")
        return 1
    print("SPARSE-LOGITS GATE: PASS")
    return 0


from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (  # noqa: E402
    fp8_mqa_logits_tiled as R_fp8_mqa_logits_tiled,
)

if __name__ == "__main__":
    sys.exit(main())
