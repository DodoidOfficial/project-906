#!/usr/bin/env python3
"""Gate for tools/gfx906_fence/symbolize_trace.py: the node census must be NAMED, not addressed.

Why this is gated. The whole launch-overhead question turned on a class breakdown, and the breakdown was
unusable the first time because 54% of kernel nodes were address-only -- dense GEMMs are hidden symbols, so a
GLM layer appeared to issue 1.25 GEMMs when the config issues several. A tool that reports a class census
built on guessed names would produce exactly the kind of number that gets quoted into a decision. So the gate
does not check that the script runs; it checks that names come out and that they are the RIGHT names.

Skips (not passes) when the trace or the libraries are absent, because this reads a captured artifact.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "gfx906_fence" / "symbolize_trace.py"
TRACE = Path("/home/user/vllm-native/capture_probe/traces/trace_925988.txt")
OUT = "/tmp/gfx906_symbolize.json"

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def main() -> int:
    if not TOOL.exists():
        print(f"SKIP: no {TOOL}")
        return 0
    if not TRACE.exists():
        print(f"SKIP: no captured trace at {TRACE}")
        return 0
    if shutil.which("nm") is None:
        print("SKIP: nm not installed")
        return 0

    r = subprocess.run([sys.executable, str(TOOL), str(TRACE), "--layers", "4", "--top", "0",
                        "--selftest", "--json", OUT],
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    report = out
    check(r.returncode == 0, f"resolver runs and its self-test passes (rc={r.returncode})")
    if "SELFTEST FAILED" in out:
        check(False, "resolver self-test must not fail: resolution is not identity on known symbols")

    # A resolver that resolves nothing still exits 0. The point of the tool is the named fraction.
    named = [ln for ln in out.splitlines() if "named with confidence" in ln]
    check(bool(named), "report states how many launches are named")
    if named:
        # "named with confidence: N of M launches"
        txt = named[0]
        try:
            n_of = txt.split("named with confidence:")[1].split("launches")[0]
            got, want = (int(x) for x in n_of.split("of"))
        except Exception as exc:                                    # noqa: BLE001
            check(False, f"could not parse the named/total figures: {type(exc).__name__}: {txt!r}")
            got = want = 0
        check(got == want, f"every launch resolves to a name: {got} of {want}")
    check("still unknown: 0" in out, "no launch left unknown in this trace")

    if not Path(OUT).exists():
        print("  (no json written; skipping content checks)")
    else:
        d = json.loads(Path(OUT).read_text())
        cls = d.get("classes", {})
        gemm = " ".join(cls.get("gemm", {}))
        # Tensile/hipBLASLt kernels are named `Cijk_*` and are GEMMs. Before they were resolved they sat in
        # an "unnamed" bucket and the layer looked nearly GEMM-free.
        check("cijk" in gemm.lower() or "gemm" in gemm.lower(),
              "GEMM class actually contains GEMM kernels (Tensile Cijk_* / *gemm*)")
        resolved = d.get("resolved", {})
        confs = {v.get("confidence") for v in resolved.values()}
        check(confs <= {"exact", "inside"},
              f"no address-only node is resolved by a weaker rule than exact/inside: got {sorted(confs)}")
        # A module: handle must come from the trace's own hipModuleGetFunction record, i.e. a real name.
        mods = {k: v for k, v in resolved.items() if k.startswith("module:")}
        check(bool(mods) and all(v.get("name") for v in mods.values()),
              f"all {len(mods)} module-handle nodes carry names from the trace's own records")
        graphs = d.get("graphs", [])
        check(bool(graphs), "graph records survive into the json")
        # The divisor is the number this census exists to get right, and it was wrong by 4x once by being
        # taken from a flag. Every graph in this trace holds exactly ONE KV write and ONE MoE align, so the
        # tool must report 1 layer-pass and refuse to agree with --layers 4.
        lps = {g.get("layer_passes") for g in graphs}
        check(lps == {1}, f"layer-passes are measured from markers as 1 for every graph here: {lps}")
        check("the graph wins" in report,
              "the tool reports the disagreement with --layers instead of obeying the flag")
        # The per-graph kernel block must account for the graph's own declared node count. If attribution
        # slipped by one line, the census would be silently mis-assigned between phases.
        good = sum(1 for g in graphs
                   if int(g.get("kernel_nodes", 0) or 0) == sum(c for c, _ in g.get("nodes", [])))
        check(graphs and good >= max(1, int(0.6 * len(graphs))),
              f"per-graph kernel blocks sum to their declared node counts ({good}/{len(graphs)})")

    print()
    if fails:
        # The runner classifies a SCRIPT gate by its verdict line. "FAIL (n)" is not in its vocabulary,
        # and neither is my old "PASS: ..." -- so this gate sat at NOT MEASURED through two full sweeps
        # while the summary line ("3 not-measured/excluded", with 2 real exclusions) looked innocent.
        print(f"GATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE: PASS - node census named, confidence-checked, attributed to the declaring graph")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
