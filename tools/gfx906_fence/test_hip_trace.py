#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Coverage gate for the HIP-API tracer. WHY THIS EXISTS: an LD_PRELOAD tracer that
fails to bind a symbol reports nothing, not an error. The first run of this tool
reported "3 launches" for 40 matmuls -- a 13x undercount that looked like a real
measurement of a cheap-launching workload. Every number this shim produces is
therefore gated on a known-workload count, and totals are untrusted until it passes.

  python3 tools/gfx906_fence/test_hip_trace.py [--lib PATH] [--gpu 7]
"""
from __future__ import annotations
import argparse, os, re, subprocess, sys, tempfile
from pathlib import Path

LIB_DEFAULT = str(Path(__file__).resolve().parent / "libgfx906_hip_trace.so")
PY = str(Path(__file__).resolve().parents[2] / ".venv" / "bin" / "python")

RELA = '''
import torch
x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
for _ in range({n}):
    x = torch.relu(x)
torch.cuda.synchronize()
print("relu_done", float(x.sum()))
'''

def run(workload: str, lib: str, gpu: str, tag: str,
        census: bool = False) -> dict[str, int]:
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "w.py"
        script.write_text(workload)
        out = Path(d) / "trace.txt"
        env = dict(os.environ)
        env["LD_PRELOAD"] = f"{lib} {env.get('LD_PRELOAD', '')}".strip()
        env["GFX906_HIP_TRACE_FILE"] = str(out)
        if census:
            env["GFX906_HIP_TRACE_CENSUS"] = "1"
        env["HIP_VISIBLE_DEVICES"] = gpu
        subprocess.run([PY, str(script)], env=env, capture_output=True, timeout=600)
        text = out.read_text() if out.exists() else ""
    counts: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"\s+(\w+)\s+n=(\d+)", line)
        if m:
            counts[m.group(1)] = int(m.group(2))
        m = re.match(r"\s+census \((\d+) distinct functions", line)
        if m:
            counts["census_distinct"] = int(m.group(1))
    print(f"  [{tag}] {counts or 'NO COUNTERS (shim did not load?)'}")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=LIB_DEFAULT)
    ap.add_argument("--gpu", default="7")
    a = ap.parse_args()
    if not Path(a.lib).exists():
        print(f"FAIL tracer not built: {a.lib} (run build_hip_trace.sh)")
        return 1
    fails = []

    N = 60
    c = run(RELA.format(n=N), a.lib, a.gpu, f"elementwise x{N}")
    if c.get("launch", 0) < N:
        fails.append(f"elementwise: captured {c.get('launch', 0)} of {N} launches "
                     f"-- interposition incomplete")

    # A graphed workload must register graph launches, or the shim is blind to the
    # regime our production steps actually run in.
    graphed = '''
import torch
x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): y = torch.relu(x) * 2
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = torch.relu(x) * 2
for _ in range(25): g.replay()
torch.cuda.synchronize()
print("graph_done", float(y.sum()))
'''
    # Census mode: distinct-function counting must engage. Names are NOT resolvable from
    # HIP function pointers (dladdr returns nothing, and interposing __hipRegisterFunction
    # is ABI-guesswork that would corrupt the stack if wrong), so the census answers
    # "how many distinct kernels, repeated how often" rather than "which kernels" -- which
    # is what distinguishes a small loop from a 1000-kernel graph fallback.
    cen = run(RELA.format(n=20), a.lib, a.gpu, "census x20", census=True)
    if not cen.get("census_distinct"):
        fails.append("census: GFX906_HIP_TRACE_CENSUS=1 produced no census block")

    c2 = run(graphed, a.lib, a.gpu, "graph replay x25")
    if c2.get("graph_launch", 0) < 25:
        fails.append(f"graphs: captured {c2.get('graph_launch', 0)} of 25 replays "
                     f"-- a step timer blind to hipGraphLaunch cannot describe vLLM")

    if fails:
        print("\nFAIL")
        for f in fails:
            print("  -", f)
        print("\nDo not quote hip_trace totals as host-cost totals until this passes;")
        print("under-counting looks identical to a workload with few calls.")
        return 1
    print("\nPASS: interposition covers eager launches and graph replays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
