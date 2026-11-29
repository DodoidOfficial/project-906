#!/usr/bin/env python3
"""Price the UNBILLED node population by name composition, not by one average node cost.

The bill has ~3,000 nodes per step that no row prices -- casts, fills, pow/mean/rsqrt, residual adds. The
question they have to answer is how many milliseconds those are, because that decides how much of the 12.85 ms
in-span residue is left for the "billed kernels are slower in situ" hypothesis.

Two measured inputs, both offline, no boot:

  1. COUNTS per kernel name, per layer-pass, from a capture probe run on a ONE-layer model of a chosen layer
     class (`~/vllm-native/run_class_probe.sh kda_moe`). One layer, so the count per graph IS the count per
     layer: the divisor comes from mHC pairs (2 per layer) and is cross-checked by the KDA and MoE markers.
     A mixed multi-layer graph cannot do this -- a captured graph's node list is not in execution order (all
     8 `_mix_sink` nodes precede all 3 KDA nodes in the real-hidden 4-layer graph), so it cannot be cut into
     layers.
  2. MICROPRICE per kernel name, from `bench_unbilled_node_cost.py` at served shapes (rows=3, hidden 4096).

A node name with no bench counterpart is priced at the measured elementwise median and COUNTED in the
`fallback` share printed at the end -- the estimate never silently borrows a price it did not measure.
Kernels that a §5 row already prices (gemm, attention, mhc, moe, kda, all-reduce) are excluded, so nothing is
priced twice.

Usage:
  python tools/gfx906_fence/unbilled_bill.py --trace-dir ~/vllm-native/capture_probe/cls_kda_moe/traces \
      --config ~/vllm-native/capture_probe/cls_kda_moe/tiny/config.json --layers-target 45
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]      # this file lives in tools/gfx906_fence/
BENCH = REPO / "benchmarks" / "kernels" / "gfx906" / "bench_unbilled_node_cost.py"
TOOL = REPO / "tools" / "gfx906_fence" / "symbolize_trace.py"

# name fragment -> bench op that prices it. Ordered: first match wins, so put specific before general.
PRICE_BY = [
    ("float16tofloat32_copy", "cast_up"),
    ("float16_copy", "cast_down"),
    ("float32_copy", "cast_down"),
    ("FillFunctor", "fill"),
    ("pow_tensor_scalar", "pow2"),
    ("MeanOps", "mean_row"),
    ("rsqrt_kernel", "rsqrt_small"),
    ("CUDAFunctorOnSelf_add", "add_f16"),
    ("CUDAFunctor_add", "add_f16"),
    ("launch_clamp_scalar", "clamp"),
    ("sigmoid_kernel", "sigmoid_hc"),
    ("MulFunctor", "mul_scalar"),
]
# Already priced by a §5 row, or not a kernel we may touch: never add these to the unbilled bill.
BILLED = ("gemm", "Cijk", "cublas", "triton_matmul", "attention", "mla", "gqa", "mqa_logits", "concat_and_cache",
          "moe", "topk", "sort", "act_and_mul", "sinkhorn", "_mix_sink", "_layer_in", "_pre_mixes",
          "fused_recurrent", "causal_conv1d", "nccl", "rccl", "all_reduce", "memcpy", "Memset",
          "indexer", "qsa")


def load_symbolizer():
    spec = importlib.util.spec_from_file_location("symbolize_trace", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bench_prices(py: str) -> tuple[dict[str, float], float]:
    """{op: us/node (chained)}, plus the median over real (non-empty) ops used as the named fallback."""
    r = subprocess.run([py, str(BENCH), "--iters", "25", "--warm-seconds", "4", "--max-seconds", "400"],
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    prices: dict[str, float] = {}
    for ln in out.splitlines():
        m = re.match(r"^\s{2}(\S+)\s+\d+(/\d+)?\s+([\d.]+|nan)\s+([\d.]+|nan)", ln)
        if m and m.group(4) != "nan":
            per = float(m.group(4))
            prices[m.group(1)] = per
    if "empty" not in prices:
        raise SystemExit("the bench did not print its empty-node floor; refusing to price nodes without it:\n"
                         + out[-800:])
    real = [v for k, v in prices.items() if k != "empty"]
    fill = statistics.mean([prices[k] for k in ("fill_f16", "fill_f32", "fill_i64") if k in prices]
                           or [prices["empty"]])
    prices["fill"] = fill
    med = statistics.median(real) if real else float("nan")
    return prices, med


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default=str(Path.home() / "vllm-native/capture_probe/cls_kda_moe/traces"))
    ap.add_argument("--config", default=str(Path.home() / "vllm-native/capture_probe/cls_kda_moe/tiny/config.json"))
    ap.add_argument("--phase", default="target_capture",
                    help="which capture phase to read the layer from (target_capture or spec_decode)")
    ap.add_argument("--layers-target", type=int, default=45, help="layers in the served target model")
    ap.add_argument("--drafter-passes", type=int, default=2, help="MTP draft passes per step (k=2 -> 2)")
    ap.add_argument("--ar-per-step", type=int, default=96, help="collectives per step, launched OUTSIDE the "
                    "captured graphs (the real-hidden run shows no AR node inside any target graph)")
    ap.add_argument("--python", default=str(REPO / ".venv" / "bin" / "python"))
    args = ap.parse_args()

    st = load_symbolizer()

    # Read the traces FIRST. The bench costs ~40 s of GPU time and this tool's most likely failure is being
    # aimed at a trace that cannot answer it, so that case must be discovered before anything is warmed.
    libs: dict = {}
    symt: dict = {}
    graphs: list = []
    for f in sorted(Path(args.trace_dir).glob("trace_*.txt")):
        l, _k, gs, _m, s = st.parse_trace(f.read_text(errors="replace"))
        libs.update(l)
        symt.update(s)
        graphs += gs
    cfg = st.model_shape(args.config)
    tables: dict = {}

    def name_of(key: str) -> str:
        if key.startswith("module:"):
            return symt.get(key[7:], key)
        m = re.match(r"lib:([^+]+)\+0x([0-9a-f]+)$", key)
        if not m:
            return key
        return st.resolve(libs, m.group(1), int(m.group(2), 16), tables)[0] or key

    single: list = []
    skipped_multi = 0
    for g in graphs:
        if g.get("phase", "?") != args.phase:
            continue
        lp, _mk, _nt = st.layer_passes(g["nodes"], lambda nm: st.resolve_name(nm, {}, symt), cfg)
        if lp == 1:
            single.append(g)
        else:
            skipped_multi += 1
    if not single:
        print(f"  NOT MEASURED: no single-layer {args.phase} graph in {args.trace_dir} "
              f"({skipped_multi} graph(s) of that phase were skipped as multi-layer or unattributable).")
        print("  A mixed multi-layer graph cannot be averaged into a per-layer rate: a captured graph's node "
              f"list is not in execution order, so per-CLASS counts need a one-layer model of that class "
              f"(~/vllm-native/run_class_probe.sh kda_moe). No bench run was spent to find this out.")
        return 2

    prices, med = bench_prices(args.python)
    print("=== unbilled node bill, priced by name composition ===")
    print(f"  bench prices (us/node, chained): " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(prices.items())))
    print(f"  fallback for unnamed elementwise nodes: the measured median {med:.3f} us")

    per_layer: collections.Counter = collections.Counter()
    n_graphs = len(single)
    for g in single:
        for c, key in g["nodes"]:
            per_layer[name_of(key)] += c
    for k in list(per_layer):
        per_layer[k] /= n_graphs

    unbilled: dict[str, tuple[float, str, float]] = {}
    fallback_nodes = 0.0
    total_nodes = 0.0
    for nm, cnt in per_layer.items():
        low = nm
        if any(b.lower() in low.lower() for b in BILLED):
            continue
        op = next((o for frag, o in PRICE_BY if frag in nm), None)
        us = prices.get(op) if op else None
        if us is None:
            us = med
            fallback_nodes += cnt
        unbilled[nm] = (cnt, op or "median(fallback)", us)
        total_nodes += cnt

    print(f"\n  {args.phase}: {n_graphs} one-layer graphs; per layer-pass the unbilled population is "
          f"{total_nodes:.1f} nodes of {sum(per_layer.values()):.0f} total "
          f"({100.0 * total_nodes / max(1, sum(per_layer.values())):.0f}% of nodes, 0% of the bill)")
    print(f"  {'kernel (truncated)':52s} {'/layer':>7s} {'priced as':>16s} {'us/node':>8s}")
    for nm, (cnt, op, us) in sorted(unbilled.items(), key=lambda kv: -kv[1][0])[:14]:
        print(f"  {re.sub('<.*', '', nm)[:52]:52s} {cnt:7.1f} {op:>16s} {us:8.3f}")

    per_layer_us = sum(c * us for c, _op, us in unbilled.values())
    named = total_nodes - fallback_nodes
    print(f"\n  composition-weighted price: {per_layer_us / 1000.0:.3f} ms per layer-pass "
          f"({per_layer_us / max(1.0, total_nodes):.3f} us per unbilled node)")
    print(f"  named by a measured bench op: {named:.0f}/{total_nodes:.0f} nodes "
          f"({100.0 * named / max(1.0, total_nodes):.0f}%); the rest ride the median")

    # Project to the served step. Only the class this trace measured is exact; the other layer classes are
    # bounded, and that is printed rather than hidden.
    for label, mult in (("target layers", args.layers_target), ):
        step = per_layer_us / 1000.0 * mult
        print(f"\n  if every target layer cost this much: {step:.2f} ms/step over {mult} layers")
        print(f"    residue 12.85 ms would leave {12.85 - step:.2f} ms unexplained "
              f"({(12.85 - step) / mult * 1000:.0f} us per layer-pass for the in-situ question)")
    lo = per_layer_us / 1000.0 * (args.layers_target * 0.69)      # KDA+MoE share, measured class
    hi = per_layer_us / 1000.0 * args.layers_target
    print(f"  honest interval: {lo:.2f}-{hi:.2f} ms/step. The low end charges the measured class only "
          f"(31 of {args.layers_target} layers are KDA+MoE) and gives the other 14 layers nothing; the high "
          f"end charges all 45 at the MoE-layer rate, which over-bills the 3 dense-MLP layers.")
    print(f"  plus the drafter: {args.drafter_passes} passes at its own rate (run --phase spec_decode to "
          f"measure it, do not reuse the target's), and {args.ar_per_step} collectives whose kernels are NOT "
          f"graph nodes (no AR node appears inside any captured target graph), so they are not double counted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
