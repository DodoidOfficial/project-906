#!/usr/bin/env python3
"""Per-node dispatch floor of a captured CUDA graph on gfx906, measured.

Why this exists. The decode step is roughly 1,000 graph nodes. The bill has never had a per-node
figure that was not inferred: the node census counts nodes, and 2-5 us/node was an assumption pasted
onto that count. That assumption spans 2-5 ms of a 41 ms step, and on a device with no hardware
launch queuing the true figure could plausibly be 6-8 us, i.e. the whole residue. This measures it.

Method: capture graphs of N identical, near-zero-work kernels, replay them back-to-back, and take the
SLOPE of wall time against node count. The slope is the marginal cost of one more node, which cancels
the fixed cost of a replay; the intercept is the fixed replay cost. Both are reported, because the
brief's arithmetic used a marginal figure where a fixed one was meant, and vice versa.

Two shapes are measured, because the real graph is neither:
  empty  - a 1-element in-place add: no memory traffic worth naming, so it prices dispatch alone.
  copy   - a 64 KB copy: dispatch plus a small, real memory op, which is the closest stand-in for the
           many small nodes in a decode graph.

Eager (un-captured) launches are timed too, so the graph's saving is visible rather than assumed.
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch


def _work(kind: str, dev: torch.device) -> tuple[callable, str]:
    if kind == "empty":
        x = torch.zeros(1, device=dev)

        def f() -> None:
            x.add_(1.0)
        return f, "1-element add_"
    if kind == "copy":
        src = torch.zeros(16384, dtype=torch.float16, device=dev)
        dst = torch.empty_like(src)

        def f() -> None:
            dst.copy_(src, non_blocking=True)
        return f, "64 KB copy_"
    raise SystemExit(f"unknown --kind {kind}")


def _time_events(fn, iters: int) -> float:
    """Median per-replay milliseconds, timed with events around each replay."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    for i in range(iters):
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(starts, stops)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--counts", default="200,600,1800",
                    help="node counts to capture and replay, comma separated")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--kind", choices=("empty", "copy"), default="empty")
    ap.add_argument("--max-seconds", type=float, default=180.0,
                    help="stop after this much wall time and report what was measured")
    ap.add_argument("--warm-seconds", type=float, default=4.0,
                    help="busy the device this long first. Not optional: mclk idles at 350 MHz on this "
                         "box and a cold first pass reads up to 1.75x slow, which is a larger error "
                         "than the whole quantity being measured")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(args.device)
    # Same regime serving runs in, as far as allocator behaviour goes.
    torch.cuda.init()
    fn, label = _work(args.kind, dev)

    print(f"=== graph node dispatch floor, kind={args.kind} ({label}), cuda:{args.device} ===")
    print(f"  device        {torch.cuda.get_device_name(args.device)}")
    print(f"  counts={args.counts} iters={args.iters} (median per replay, CUDA events)")

    torch.cuda.synchronize()
    tw = time.monotonic()
    while time.monotonic() - tw < args.warm_seconds:
        for _ in range(200):
            fn()
        torch.cuda.synchronize()
    print(f"  warmed {time.monotonic() - tw:.1f}s")

    rows = []
    counts = [int(c) for c in args.counts.split(",") if c.strip()]
    for n in counts:
        if time.monotonic() - t0 > args.max_seconds:
            print(f"  node count {n}: SKIPPED (max-seconds reached)")
            continue
        # Warm the kernel outside the capture, then capture N launches into one graph.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
        ms = _time_events(g.replay, args.iters)
        rows.append((n, ms))
        print(f"  nodes={n:5d}  replay={ms * 1000:9.1f} us   per-node={ms * 1000 / n:7.3f} us")

    if len(rows) >= 2:
        (n0, m0), (n1, m1) = rows[0], rows[-1]
        slope_us = (m1 - m0) * 1000.0 / (n1 - n0)
        fixed_us = m0 * 1000.0 - slope_us * n0
        print(f"\n  marginal cost per node : {slope_us:.3f} us   "
              f"-> at 1000 nodes/step: {slope_us * 1000 / 1000:.2f} ms")
        print(f"  fixed cost per replay  : {fixed_us:.1f} us (intercept; independent of node count)")
        print(f"  A bill that charges per node should use the marginal figure; the fixed cost is paid "
              f"once per graph, and our step is one graph.")

    # Eager reference: what the same launches cost without a graph.
    n_ref = min(600, counts[0])
    for _ in range(3):
        for _ in range(n_ref):
            fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(args.iters):
        for _ in range(n_ref):
            fn()
    torch.cuda.synchronize()
    eager_us = (time.perf_counter() - t) * 1e6 / args.iters
    print(f"\n  eager, {n_ref} launches in a python loop: {eager_us:.1f} us total, "
          f"{eager_us / n_ref:.3f} us/node")
    if rows:
        g_us = rows[0][1] * 1000.0
        print(f"  graph, same node count                    : {g_us:.1f} us total, "
              f"{g_us / rows[0][0]:.3f} us/node")
    print(f"\n  wall {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
