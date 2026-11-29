#!/usr/bin/env python3
"""What do the UNBILLED elementwise/cast nodes actually cost, at real GLM widths and rows=3?

Why this exists. The bill has ~2,900-9,000 per-node graph nodes per step that no row prices (elementwise,
casts, reductions, the `hc_mult=4` scalar mixing). Whether that population absorbs the 12.85 ms in-span
residue or leaves ~8 ms of it depends on ONE number: the cost of a real node, not an empty one. The empty
floor is 1.410 us/node and a single real `add_` measured 1.27-1.36 us, both far from the 4.41 us/node that
would be needed to close the residue on the small-count branch. This measures the actual op shapes.

Method is the dispatch bench's method, so the numbers are comparable: capture N nodes into one graph, replay,
take the SLOPE against node count (the slope cancels the fixed replay cost) after warming clocks.

Two variants per op, because their difference is the hypothesis:

  indep      every node touches its own buffers -> nothing serialises them
  dep        each node consumes the previous node's output -> a dependency chain

If `dep` costs several times `indep` for the same op, then a layer's elementwise chains stall on each other
and the per-node cost inside a real layer is NOT the flat 1.4 us floor. That would be the first mechanism
offered for any part of the residue, and it is testable here rather than in a boot.

Honesty about node counts: a row's "kernels/call" is 1 for the single-op rows, which is what the per-node
figures mean. Composite rows state an assumed count and the flag to override it (`--kernels`), because
classic per-kernel tracing is dead on this box. To replace an assumption with a measurement, run this under
the interposer and read the node counts out of the trace:

  LD_PRELOAD=<build>/hip_trace.so VLLM_GFX906_HIP_TRACE=/tmp/nb/trace.txt \\
      python benchmarks/kernels/gfx906/bench_unbilled_node_cost.py --ops all
  python tools/gfx906_fence/symbolize_trace.py /tmp/nb/trace.txt --layers 1 --top 0

That prints `kernel_nodes=` per captured graph, which is `kernels/call x N` for this bench's graphs.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch

# Rows and widths are the served decode condition: rows=3 is MTP k=2 (2 draft + 1 target row), hidden 4096
# is the checkpoint's hidden_size. Provenance is printed with every row so an inherited shape is visible.
OPS: dict[str, dict] = {
    "empty":        dict(desc="1-element add_ (control: dispatch floor)", kernels=1),
    "add_f16":      dict(desc="fp16 add_ on [3,4096]", kernels=1),
    "mul_scalar":   dict(desc="fp16 mul_ by scalar on [3,4096]", kernels=1),
    "cast_up":      dict(desc="fp16 -> fp32 promote on [3,4096]", kernels=1, kernels_dep=2),
    "cast_down":    dict(desc="fp32 -> fp16 demote on [3,4096]", kernels=1, kernels_dep=2),
    # The chained form of pow2 needs a clamp_ to keep fp16 finite, so it is TWO kernels: dividing its
    # chained slope by 1 would have reported 3.5 us/node for a ~1.8 us node.
    "pow2":         dict(desc="pow(2) on [3,4096] fp16", kernels=1, kernels_dep=2),
    # pow(2) + mean + copy = 3 kernels per call in the independent form (the square is recomputed every
    # node, exactly as a layer recomputes it), and 4 in the chained form, which also copies the result back.
    "mean_row":     dict(desc="mean over last dim -> [3,1] (RMSNorm variance)", kernels=3,
                         kernels_dep=4),
    "rsqrt_small":  dict(desc="rsqrt on [3,1] fp32 (RMSNorm denominator)", kernels=1),
    "silu":         dict(desc="silu on [3,512] fp16 (shared-expert width)", kernels=1),
    "clamp":        dict(desc="clamp on [3,4096] fp16 (swiglu gate bound)", kernels=1),
    # zero_() scaffolding: the trace's own name census makes FillFunctor the fourth most common unbilled
    # kernel (332 launches across 32 graphs), and it was the one row this bench could not price.
    "fill_f16":     dict(desc="zero_ on [3,4096] fp16 (FillFunctor<Half> scaffolding)", kernels=1),
    "fill_f32":     dict(desc="zero_ on [3,4,4096] fp32 (FillFunctor<float> accumulators)", kernels=1),
    "fill_i64":     dict(desc="fill on [3] int64 (FillFunctor<long> index scaffolding)", kernels=1),
    "sigmoid_hc":   dict(desc="sigmoid on [3,4,4096] fp32 (mHC gate, hc_mult=4)", kernels=1),
    # The two composites are dependency-chained only. An "independent" form has to clone its inputs, which
    # adds kernels, and then the dep/indep ratio would be measuring the clones instead of the stalls.
    "hc_mix":       dict(desc="a*s + b*(1-s) on [3,4,4096] fp32 (mHC mixing)", kernels_dep=4,
                         chain_only=True),
    "rms_triad":    dict(desc="pow(2)/mean/add/rsqrt/to-f16/mul/mul/copy RMSNorm chain on [3,4096]",
                         kernels_dep=8, chain_only=True),
}


def _make(kind: str, rows: int, hidden: int, hc: int, inter: int, dev, chain: str):
    """Return a callable doing ONE op-call, either independent or dependency-chained."""
    h = torch.Size([rows, hidden])
    f16 = dict(device=dev, dtype=torch.float16)
    f32 = dict(device=dev, dtype=torch.float32)

    if kind == "empty":
        x = torch.zeros(1, device=dev)
        return lambda: x.add_(1.0)

    if chain == "dep":
        # One buffer, read and written by every node: the (i+1)-th node cannot start until the i-th has
        # published. This is what a chain of elementwise ops inside a layer actually looks like.
        if kind == "add_f16":
            x = torch.randn(h, **f16); return lambda: x.add_(1.0)
        if kind == "mul_scalar":
            x = torch.randn(h, **f16); return lambda: x.mul_(1.0001)
        if kind == "cast_up":
            # exactly two kernels per call, so the chained and independent columns differ only in the
            # dependency -- an allocating `.to()` here would add a third kernel and confound the ratio
            x = torch.randn(h, **f16); out = torch.empty(h, **f32)
            return lambda: (out.copy_(x), x.copy_(out))
        if kind == "cast_down":
            x = torch.randn(h, **f32); out = torch.empty(h, **f16)
            return lambda: (out.copy_(x), x.copy_(out))
        if kind == "pow2":
            x = torch.randn(h, **f16); return lambda: x.pow_(2).clamp_(max=1e4)
        if kind == "mean_row":
            x = torch.randn(h, **f16); s = torch.zeros(rows, **f32)
            return lambda: (s.copy_(x.pow(2).mean(-1, dtype=torch.float32)),
                            x.copy_(s.unsqueeze(-1).to(torch.float16)))
        if kind == "rsqrt_small":
            s = torch.rand(rows, 1, **f32) + 1e-6
            return lambda: s.rsqrt_()
        if kind == "silu":
            x = torch.randn(rows, inter, **f16); return lambda: torch.nn.functional.silu(x, inplace=True)
        if kind == "clamp":
            x = torch.randn(h, **f16); return lambda: x.clamp_(-65504.0, 65504.0)
        if kind == "fill_f16":
            x = torch.randn(h, **f16); return lambda: x.zero_()
        if kind == "fill_f32":
            x = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32); return lambda: x.zero_()
        if kind == "fill_i64":
            s = torch.zeros(rows, dtype=torch.int64, device=dev); return lambda: s.fill_(7)
        if kind == "sigmoid_hc":
            g = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32)
            return lambda: g.sigmoid_()
        if kind == "hc_mix":
            a = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32)
            b = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32)
            s = torch.rand(rows, hc, hidden, device=dev, dtype=torch.float32)
            return lambda: a.mul_(s).add_(b.mul_(1.0 - s))       # 3 kernels, chained
        if kind == "rms_triad":
            x = torch.randn(h, **f16)
            w = torch.ones(hidden, **f16)

            def one() -> None:
                v = x.pow(2).mean(-1, keepdim=True, dtype=torch.float32).add_(1e-5).rsqrt_()
                x.copy_((x * v.to(torch.float16)) * w)
            return one
        raise SystemExit(f"no dependency-chained form for {kind}")

    # independent: a pool of buffers, so consecutive nodes touch different memory and nothing chains them.
    if kind == "add_f16":
        xs = [torch.randn(h, **f16) for _ in range(8)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].add_(1.0)
    if kind == "mul_scalar":
        xs = [torch.randn(h, **f16) for _ in range(8)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].mul_(1.0001)
    if kind == "cast_up":
        src = torch.randn(h, **f16); dst = [torch.empty(h, **f32) for _ in range(8)]; i = [0]
        return lambda: dst[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].copy_(src)
    if kind == "cast_down":
        src = torch.randn(h, **f32); dst = [torch.empty(h, **f16) for _ in range(8)]; i = [0]
        return lambda: dst[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].copy_(src)
    if kind == "pow2":
        xs = [torch.randn(h, **f16) for _ in range(8)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].pow_(2)
    if kind == "mean_row":
        x = torch.randn(h, **f16)
        outs = [torch.zeros(rows, **f32) for _ in range(8)]; i = [0]
        return lambda: outs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].copy_(
            x.pow(2).mean(-1, dtype=torch.float32))
    if kind == "rsqrt_small":
        ss = [torch.rand(rows, 1, **f32) + 1e-6 for _ in range(8)]; i = [0]
        return lambda: ss[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].rsqrt_()
    if kind == "silu":
        xs = [torch.randn(rows, inter, **f16) for _ in range(8)]; i = [0]
        return lambda: torch.nn.functional.silu(
            xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]], inplace=True)
    if kind == "clamp":
        xs = [torch.randn(h, **f16) for _ in range(8)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].clamp_(-65504.0, 65504.0)
    if kind == "fill_f16":
        xs = [torch.randn(h, **f16) for _ in range(8)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].zero_()
    if kind == "fill_f32":
        xs = [torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32) for _ in range(4)]; i = [0]
        return lambda: xs[i.__setitem__(0, (i[0] + 1) % 4) or i[0]].zero_()
    if kind == "fill_i64":
        ss = [torch.zeros(rows, dtype=torch.int64, device=dev) for _ in range(8)]; i = [0]
        return lambda: ss[i.__setitem__(0, (i[0] + 1) % 8) or i[0]].fill_(7)
    if kind == "sigmoid_hc":
        gs = [torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32) for _ in range(4)]; i = [0]
        return lambda: gs[i.__setitem__(0, (i[0] + 1) % 4) or i[0]].sigmoid_()
    if kind == "hc_mix":
        a = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32)
        b = torch.randn(rows, hc, hidden, device=dev, dtype=torch.float32)
        s = torch.rand(rows, hc, hidden, device=dev, dtype=torch.float32)
        return lambda: a.clone().mul_(s).add_(b.clone().mul_(1.0 - s))
    if kind == "rms_triad":
        xs = [torch.randn(h, **f16) for _ in range(4)]
        w = torch.ones(hidden, **f16)
        i = [0]

        def many() -> None:
            x = xs[i.__setitem__(0, (i[0] + 1) % 4) or i[0]]
            v = x.pow(2).mean(-1, keepdim=True, dtype=torch.float32).add_(1e-5).rsqrt_()
            x.copy_((x * v.to(torch.float16)) * w)
        return many
    raise SystemExit(f"unknown op {kind}")


def _time_replay(graph, iters: int) -> float:
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    for i in range(iters):
        starts[i].record()
        graph.replay()
        stops[i].record()
    torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(starts, stops)])


def _slope(counts_ms: list[tuple[int, float]]) -> tuple[float, float]:
    """Least-squares slope (us per op-call) and intercept (us per replay)."""
    pts = [(float(n), ms * 1000.0) for n, ms in counts_ms]
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts); sxy = sum(p[0] * p[1] for p in pts)
    if n < 2 or (sxx * n - sx * sx) == 0:
        return float("nan"), float("nan")
    slope = (sxy * n - sx * sy) / (sxx * n - sx * sx)
    return slope, (sy - slope * sx) / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rows", type=int, default=3, help="3 = served MTP k=2 decode rows")
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--hc-mult", type=int, default=4)
    ap.add_argument("--moe-inter", type=int, default=512)
    ap.add_argument("--ops", default="all", help="comma list of op names, or 'all'")
    ap.add_argument("--counts", default="32,64,128", help="op-calls per captured graph")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm-seconds", type=float, default=4.0)
    ap.add_argument("--max-seconds", type=float, default=420.0)
    ap.add_argument("--kernels", default="",
                    help="override assumed kernels/call, e.g. 'rms_triad=6,hc_mix=3' from a hip-trace run")
    args = ap.parse_args()

    if args.warm_seconds < 1.0:
        # mclk idles at 350 MHz here and a cold pass reads up to 1.75x slow, which is larger than the
        # difference between the two hypotheses this bench exists to separate.
        print("NOT MEASURED: --warm-seconds < 1 will not bring clocks up on this box. "
              "A cold-clock per-node figure is worse than none, because it gets quoted.")
        return 2

    over = {}
    for pair in args.kernels.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            over[k.strip()] = int(v)

    t0 = time.monotonic()
    torch.cuda.set_device(args.device)
    torch.cuda.init()
    dev = torch.device(f"cuda:{args.device}")
    counts = [int(c) for c in args.counts.split(",") if c.strip()]
    names = list(OPS) if args.ops == "all" else [o.strip() for o in args.ops.split(",") if o.strip()]
    bad = [o for o in names if o not in OPS]
    if bad:
        raise SystemExit(f"unknown --ops {bad}; known: {sorted(OPS)}")

    print("=== unbilled per-node cost at served decode shapes ===")
    print(f"  device {torch.cuda.get_device_name(args.device)}  rows={args.rows} hidden={args.hidden} "
          f"hc_mult={args.hc_mult} moe_inter={args.moe_inter}")
    print(f"  graphs of {counts} op-calls, median of {args.iters} replays, slope vs count")
    print(f"  provenance: rows=3 is served MTP k=2; hidden 4096 and hc_mult 4 are the checkpoint's;")
    print(f"              moe_inter={args.moe_inter} is INHERITED from the shared-expert width in the bill -- "
          f"re-check if that row moves")

    # Warm on a representative op so clocks are up before the first capture and the first timing.
    warm = _make("add_f16", args.rows, args.hidden, args.hc_mult, args.moe_inter, dev, "dep")
    torch.cuda.synchronize()
    tw = time.monotonic()
    while time.monotonic() - tw < args.warm_seconds:
        for _ in range(200):
            warm()
        torch.cuda.synchronize()
    print(f"  warmed {time.monotonic() - tw:.1f}s")

    results: dict[str, dict] = {}
    for kind in names:
        results[kind] = {}
        for chain in ("indep", "dep"):
            if chain == "indep" and OPS[kind].get("chain_only"):
                continue          # an independent form would need extra copies; see OPS
            if time.monotonic() - t0 > args.max_seconds:
                print(f"  {kind}/{chain}: SKIPPED (max-seconds)")
                break
            try:
                fn = _make(kind, args.rows, args.hidden, args.hc_mult, args.moe_inter, dev, chain)
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(counts[0]):
                        fn()
                pts = []
                for n in counts:
                    if n != counts[0]:
                        g2 = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g2):
                            for _ in range(n):
                                fn()
                        g = g2
                    pts.append((n, _time_replay(g, args.iters)))
                slope, fixed = _slope(pts)
                results[kind][chain] = (slope, fixed)
            except Exception as exc:                                # noqa: BLE001
                print(f"  {kind}/{chain}: NOT MEASURED ({type(exc).__name__}: {exc})")
                results[kind][chain] = (float("nan"), float("nan"))

    print("  kernels/call is ASSUMED unless overridden with --kernels (a/b = indep/dep forms, which differ")
    print("  when the chained form needs an extra kernel); confirm with the hip-trace recipe in the docstring.")
    print(f"  {'op':13s} {'kern/call':>9s} {'indep us/node':>14s} {'dep us/node':>12s} "
          f"{'dep/indep':>10s}   what it is")
    floors = []
    for kind in names:
        r = results.get(kind, {})
        if "dep" not in r:
            continue          # chain-only ops have no independent form; they still report their chained cost
        (si, _fi) = r.get("indep", (float("nan"), float("nan")))
        (sd, _fd) = r.get("dep", (float("nan"), float("nan")))
        ki = over.get(kind, OPS[kind].get("kernels", OPS[kind].get("kernels_dep", 1)))
        kd = over.get(kind, OPS[kind].get("kernels_dep", OPS[kind].get("kernels", 1)))
        ni, nd = si / ki, sd / kd
        k = kd if ki == kd else f"{ki}/{kd}"
        # The ratio must compare PER NODE. Comparing per-call slopes would report ~2.0 for any op whose
        # chained form simply has twice the kernels, which is a kernel count, not a stall -- and stalls are
        # the only thing this column is here to detect.
        ratio = (nd / ni) if (ni == ni and ni and ni > 0 and nd == nd) else float("nan")
        if kind == "empty" and nd == nd:
            floors.append(nd)
        if si != si:
            ni = float("nan")
        print(f"  {kind:13s} {str(k):>9s} {ni:14.3f} {nd:12.3f} {ratio:10.2f}   {OPS[kind]['desc']}"
              + ("   [composite: kernels/call assumed, confirm with hip-trace]"
                 if OPS[kind].get("chain_only") and kind not in over else ""))

    real = [results[k]["dep"][0] / over.get(k, OPS[k].get("kernels_dep", OPS[k].get("kernels", 1)))
            for k in names
            if k not in ("empty",) and k in results and "dep" in results[k]
            and results[k]["dep"][0] == results[k]["dep"][0]]
    if real and floors:
        med = statistics.median(real)
        print(f"\n  dispatch floor (empty node, dep): {statistics.median(floors):.3f} us/node")
        print(f"  median REAL unbilled node (dep):   {med:.3f} us/node")
        for label, nodes in (("small-count branch (2,917/step)", 2917),
                             ("large-count branch (9,045/step)", 9045)):
            tot = med * nodes / 1000.0
            print(f"    {label:32s} -> {tot:5.2f} ms/step  "
                  f"({'absorbs' if tot >= 12.85 else 'leaves %.2f ms' % (12.85 - tot)} of the 12.85 ms residue)")
        print(f"  verdict rule: the residue closes on the SMALL branch only if real nodes cost >= 4.41 us;")
        print(f"                at {med:.2f} us measured, the small branch "
              f"{'CAN' if med >= 4.41 else 'CANNOT'} absorb it.")
    print(f"\n  wall {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
