#!/usr/bin/env python3
"""Price GLM-5.3-Flash's KDA decode step at GLM's own shapes.

Why this bench exists rather than reusing a number: **34 of the model's 45 layers are
`linear_attention` (KDA)**, and `layer_types`/`full_attn_layers` says the sparse-attention layers are only
indices 3,7,...,43. So the largest single class of work in a GLM decode step is KDA, yet the only
recurrent-vs-chunk costs written down in this tree (`DEVLOG-gdn-mixed-decode.md`, ~415 us/layer chunk vs
~20-32 us/layer recurrent) were measured **at 27B GDN shapes, on the upstream fork's Qwen work**. Those
numbers are not GLM's and are not usable as a price. This file produces the GLM number.

What is priced: `fused_recurrent_kda` on the path GLM actually takes for a speculative verify row -- the
same call `GLM5NextKDA.forward` makes, with the gate computed inside the kernel (`compute_gate=True`),
`num_accepted_tokens`, and `cu_seqlens` giving one sequence of `T` query tokens. `T = 1 + n_spec`.

What is NOT priced, and is named so the bill does not silently overstate its coverage: the
`causal_conv1d_update` short conv that feeds it, the input/output projections, and the per-layer
normals. Those are separate line items.

Shapes are TP shards: GLM has linear_num_heads=64, so at TP8 a rank sees 8 heads of 128.
"""
from __future__ import annotations

import argparse
import time

import torch

from vllm.third_party.flash_linear_attention.ops.kda import fused_recurrent_kda


def bench(T: int, heads: int, dim: int, iters: int, use_graph: bool) -> tuple[float, str]:
    dev = "cuda"
    H, D = heads, dim
    q = torch.randn(1, T, H, D, device=dev, dtype=torch.float16)
    k = torch.randn(1, T, H, D, device=dev, dtype=torch.float16)
    v = torch.randn(1, T, H, D, device=dev, dtype=torch.float16)
    g1 = torch.randn(1, T, H, D, device=dev, dtype=torch.float16)
    beta = torch.randn(1, T, H, device=dev, dtype=torch.float16)
    a_log = torch.randn(H, device=dev, dtype=torch.float32)
    dt_bias = torch.randn(H, D, device=dev, dtype=torch.float32)
    state = torch.zeros(4, H, D, D, device=dev, dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.long, device=dev)
    n_acc = torch.full((1,), T, dtype=torch.int32, device=dev)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    out = torch.zeros(1, T, H, D, device=dev, dtype=torch.float16)

    def call():
        return fused_recurrent_kda(
            q=q, k=k, v=v, g=g1, beta=beta,
            initial_state=state, inplace_final_state=True,
            use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
            ssm_state_indices=idx, num_accepted_tokens=n_acc, out=out,
            sigmoid_beta=True, a_log=a_log, g_bias=dt_bias,
            compute_gate=True, lower_bound=-5.0,
        )

    note = "ok"
    try:
        call()
    except Exception as e:  # a wrong-shape probe must say so, not silently report a different kernel
        return float("nan"), f"CALL FAILED: {type(e).__name__}: {e}"
    torch.cuda.synchronize()

    if use_graph:
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                for _ in range(10):
                    call()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                g.replay()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / iters / 10 * 1e6, "graph"
        except Exception as e:
            note = f"capture failed ({type(e).__name__}), eager timed instead"

    for _ in range(10):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--heads", type=int, default=8, help="heads per rank (linear_num_heads 64 / TP8)")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--layers", type=int, default=34, help="KDA layers in GLM-5.3-Flash")
    ap.add_argument("--graph", action="store_true")
    a = ap.parse_args()

    print(f"GLM KDA decode (fused_recurrent_kda, spec path): H/rank={a.heads} D={a.dim} "
          f"layers={a.layers} mode={'graph' if a.graph else 'eager'}")
    print(f"  {'rows':>5} {'us/layer-call':>14} {'ms/step (34 layers)':>20} {'mode':>10}")
    prev = None
    for T in a.rows:
        us, note = bench(T, a.heads, a.dim, a.iters, a.graph)
        step = us * a.layers / 1000.0
        print(f"  {T:>5} {us:>14.1f} {step:>20.2f} {note:>10}")
        if prev is not None:
            print(f"        marginal vs rows={prev[0]}: {(us - prev[1]) * a.layers / 1000.0:+.2f} ms/step "
                  f"({(us - prev[1]) / (T - prev[0]):.1f} us per extra row per layer)")
        prev = (T, us)
    print("\nNot included in this line item: causal_conv1d_update (short conv), projections, norms.")
    print("If the numbers above are far from the ~20-32 us/layer quoted in DEVLOG-gdn-mixed-decode.md,")
    print("that quote is a Qwen/27B number and must not be carried into the GLM bill.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
