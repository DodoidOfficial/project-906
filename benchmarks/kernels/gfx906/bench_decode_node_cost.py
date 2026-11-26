#!/usr/bin/env python3
"""Price a CHAIN of tiny kernels inside a captured graph -- what node count is worth in ms.

Why. The capture probe (tools/gfx906_fence/capture_probe.py) showed a decode graph that is mostly
NOT big kernels: of the smallest captured graph's 88 kernel nodes, 21 are torch elementwise, 4 are
torch reduce, ~16 are fp16<->fp32 dtype copies, against 10 GEMM nodes. Every per-kernel price this
project has ever quoted came from benching the big kernels, which is why ~42 ms of a 62 ms device
span stayed unattributed: the missing time was not in a kernel anyone had priced.

Node count is not duration, so this converts one into the other the only honest way available --
put the same shape of work into a captured graph and time its replay. Two things fall out that a
per-kernel microbenchmark structurally cannot show:

  * inter-kernel cost inside a graph (dispatch is cheap in a graph, but each node still occupies
    the device and there is a gap between dependent kernels), and
  * serialization: a chain of dependent tiny kernels cannot overlap, so its floor is
    n_kernels x (kernel time + gap), not the sum of throughputs.

Reported per chain and per node, plus the FUSED alternative for the same math, because the useful
quantity is the prize for deleting the chain, not the chain's price alone.

Single GPU, no boot, no window, seconds. Beside the resident llama-server the ABSOLUTE numbers
move around; the fused/unfused RATIO is what to read.
"""
from __future__ import annotations

import argparse
import time

import torch


def _rmsnorm_unfused(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The eager fp32-upcast shape: cast, pow, mean, rsqrt, mul, cast back, add.

    Not a strawman invented here -- pow_tensor_scalar_kernel, MeanOps reduce_kernel,
    rsqrt_kernel_cuda, CUDAFunctorOnSelf_add<float> and float16tofloat32_copy_kernel_cuda are each
    named in the captured graph inventory, which is how we know this chain is real.
    """
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    inv = torch.rsqrt(var + eps)
    y = xf * inv
    y = y * w
    return y.to(x.dtype) + x


import triton
import triton.language as tl


@triton.jit
def _rms_fused_kernel(X, W, Y, stride, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    """One-kernel RMSNorm, the shape we would replace the chain with.

    Defined at module scope deliberately. The first version defined this INSIDE the helper, so
    every call constructed a new JITFunction: the "fused" timing measured Triton compilation
    (9.6 ms per call), and the discarded CompiledKernel's __del__ ran driver.active.utils.
    unload_module() while a stream was capturing, which invalidated the capture and looked like
    "these kernels cannot go in a graph". A slow reference implementation is a wrong benchmark; a
    reference implementation that breaks the instrument is worse.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(0, N, BLOCK):
        v = tl.load(X + row * stride + i + offs, mask=i + offs < N, other=0.0).to(tl.float32)
        acc += v * v
    ms = tl.sum(acc) / N
    inv = 1.0 / tl.sqrt(ms + eps)
    for i in tl.static_range(0, N, BLOCK):
        v = tl.load(X + row * stride + i + offs, mask=i + offs < N, other=0.0).to(tl.float32)
        wt = tl.load(W + i + offs, mask=i + offs < N, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + i + offs, (v * inv * wt).to(Y.dtype.element_ty),
                 mask=i + offs < N)


def _rmsnorm_fused(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    y = torch.empty_like(x)
    n = x.shape[-1]
    block = triton.next_power_of_2(n)
    _rms_fused_kernel[(x.shape[0],)](x, w, y, x.stride(0), eps, N=n, BLOCK=block, num_warps=8)
    return y + x


def time_graph(fn, iters: int, warmup: int = 10) -> tuple[float, float]:
    """(eager µs/call, captured-graph replay µs/call) for the same callable."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    eager = (time.perf_counter() - t0) / iters * 1e6

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    # thread_local, not the default "global": aiter leaves a SharedSignalPool thread polling in
    # this process, and under global capture error mode a HIP call from ANY thread invalidates the
    # capture -- which surfaces as "operation failed due to a previous error during capture" and
    # reads like the kernel being uncapturable when the workload is fine.
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            for _ in range(10):    # 10 copies per replay: amortize replay overhead off the
                fn()               # measurement so per-NODE cost is what remains
    except RuntimeError as exc:    # torch.AcceleratorError derives from it
        # Degrade to eager numbers and SAY so. A bench that dies on capture leaves no data at all,
        # and "capture refused, eager only" is a result; a crash is not.
        print(f"  [warn] graph capture refused ({str(exc).splitlines()[0][:90]}); "
              "reporting eager only", flush=True)
        return eager, float("nan")
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    graph = (time.perf_counter() - t0) / iters / 10 * 1e6
    return eager, graph


def per_op_table(hidden: int, rows_list, iters: int) -> None:
    """Price each op of the chain separately, in a graph, per row count.

    Why this mode exists: the chain measurement said ~5.3 us/node at rows=1 but ~2.3 us/node at
    rows=4, reproducibly -- the DECODE case is the slow one, which is the opposite of every
    intuition and cannot be explained by a chain total. Only a per-op table can say which node
    regresses at rows=1, and "which node" is the only form of this answer that leads to code.
    """
    dev = "cuda"
    x = torch.randn(max(rows_list), hidden, device=dev, dtype=torch.float16)
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    w = torch.randn(hidden, device=dev, dtype=torch.float16)
    ops = {
        "cast fp16->fp32": lambda t: t.float(),
        "pow(2)": lambda t: t.float().pow(2),
        "mean(-1)": lambda t: t.float().pow(2).mean(-1, keepdim=True),
        "rsqrt(var+eps)": lambda t: torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-5),
        "x*inv": lambda t: t.float() * torch.rsqrt(
            t.float().pow(2).mean(-1, keepdim=True) + 1e-5),
        "*w then cast back": lambda t: (t.float() * 1.0 * w).to(t.dtype),
        "+ residual": lambda t: t.float().to(t.dtype) + t,
    }
    print(f"\nper-op in-graph cost (us/op, graph replay, hidden={hidden}):")
    print(f"{'op':>18} " + " ".join(f"rows={r:<2}".rjust(10) for r in rows_list))
    for name, fn in ops.items():
        cells = []
        for r in rows_list:
            t = x[:r]
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    for _ in range(20):
                        fn(t)
            except RuntimeError:
                cells.append("capture-fail".rjust(10))
                continue
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                g.replay()
            torch.cuda.synchronize()
            cells.append(f"{(time.perf_counter() - t0) / iters / 20 * 1e6:>10.2f}")
        print(f"{name:>18} " + " ".join(cells))
    print("(each cell already contains the ops named earlier in its row, so rows are cumulative "
          "by construction; the DELTA between adjacent rows is the cost of the added op)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--rows", default="1,4,8", help="decode rows (MTP makes this next_n+1)")
    ap.add_argument("--depth", type=int, default=8,
                    help="chain repetitions per 'layer', to expose per-node cost")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--per-op", action="store_true", help="per-node cost table instead of chains")
    ap.add_argument("--layers", type=int, default=45,
                    help="extrapolated to per-step at this layer count")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no cuda/hip device")
        return 1
    dev = "cuda"
    eps = 1e-5
    rows_list = [int(v) for v in a.rows.split(",")]
    print(f"device={torch.cuda.get_device_name(0)} hidden={a.hidden} depth={a.depth} "
          f"iters={a.iters} layers={a.layers}")
    if a.per_op:
        per_op_table(a.hidden, rows_list, a.iters)
        return 0
    print("chain = cast fp16->fp32, pow, mean, rsqrt, mul, mul, cast back, add  "
          "(8 ops, matches the inventory's named kernels)\n")
    print(f"{'rows':>5} {'unfused eager':>14} {'unfused graph':>14} {'fused eager':>12} "
          f"{'fused graph':>12} {'us/node unfused':>16} {'step est ms':>12}")
    for rows in [int(v) for v in a.rows.split(",")]:
        x = torch.randn(rows, a.hidden, device=dev, dtype=torch.float16)
        w = torch.randn(a.hidden, device=dev, dtype=torch.float16)

        def unfused() -> None:
            for _ in range(a.depth):
                _rmsnorm_unfused(x, w, eps)

        def fused() -> None:
            for _ in range(a.depth):
                _rmsnorm_fused(x, w, eps)

        ue, ug = time_graph(unfused, a.iters)
        fe, fg = time_graph(fused, a.iters)
        nodes_per_rep = 8
        per_node = ug / (a.depth * nodes_per_rep)
        # Per-step estimate for ONE such chain per layer. The captured graph had ~4 cheap nodes per
        # layer per unit of this shape, so this is a lower bound on the chain's contribution.
        step_ms = ug / 1000.0 * a.layers
        print(f"{rows:>5} {ue:>14.1f} {ug:>14.1f} {fe:>12.1f} {fg:>12.1f} "
              f"{per_node:>16.2f} {step_ms:>12.2f}")
    print("\n'step est ms' prices ONE chain-of-8 per layer at 45 layers -- a floor, not a total. "
          "The captured graph carried ~4 cheap nodes PER LAYER beyond this shape.")
    print("Absolute numbers beside a serving model are inflated by contention; the unfused/fused "
          "ratio is the portable number and it is the one that sizes the prize.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
