#!/usr/bin/env python3
"""Gate for tools/gfx906_fence/unbilled_bill.py: it must price a one-layer graph and REFUSE a mixed one.

The number this tool produces (~5 ms/step of elementwise scaffolding) is what decides how much of the in-span
residue is left for the "billed kernels are slower in situ" hypothesis. Its one dangerous failure is the error
this project has now made three times: turning a per-graph count into a per-layer rate using a divisor that was
assumed rather than measured. A mixed multi-layer graph makes that failure silent, because the arithmetic looks
fine and the answer is 4x wrong -- so the tool's refusal is the thing under test, not the price.

Also checked: it must not spend a bench run (~40 s of GPU) discovering that its trace cannot answer the
question, and it must never borrow a price it did not measure without printing how many nodes rode the
fallback.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "gfx906_fence" / "unbilled_bill.py"
PY = REPO / ".venv" / "bin" / "python"
NATIVE = Path(os.environ.get("GFX906_PROBE_DIR", str(Path.cwd() / "capture_probe")))
ONE_LAYER = NATIVE / "cls_kda_moe"
MIXED_TRACE = NATIVE / "traces"

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def main() -> int:
    if not TOOL.exists():
        print(f"SKIP: no {TOOL}")
        return 0
    if not PY.exists() or subprocess.run([str(PY), "-c", "import torch"], capture_output=True).returncode:
        print("SKIP: torch unavailable; the bench half of this tool cannot run")
        return 0

    # 1. A mixed graph must be refused, cheaply, and in words that name the reason.
    if MIXED_TRACE.exists():
        t0 = time.monotonic()
        r = subprocess.run([str(PY), str(TOOL), "--trace-dir", str(MIXED_TRACE),
                            "--phase", "target_capture"], capture_output=True, text=True, timeout=900)
        dt = time.monotonic() - t0
        out = r.stdout + r.stderr
        check(r.returncode == 2 and "NOT MEASURED" in out,
              f"a trace with no single-layer graph of that phase is refused, not averaged (rc={r.returncode})")
        check("not in execution order" in out,
              "the refusal says WHY a mixed graph cannot be cut into layers, so the reader learns the rule")
        check(dt < 30.0,
              f"the refusal costs no bench time ({dt:.1f}s) -- discovery must be cheaper than measurement")
    else:
        print("  NOTE  no mixed trace on this box: the refusal path went unexercised")

    # 2. A one-layer graph must produce a price, and the price must stay inside what the bench can produce.
    tr = ONE_LAYER / "traces"
    cfg = ONE_LAYER / "tiny" / "config.json"
    if not tr.exists() or not cfg.exists():
        print(f"  NOTE  no one-layer probe artifact at {ONE_LAYER}; run tools/gfx906_fence/run_class_probe.sh "
              f"kda_moe to restore it -- the per-layer census cannot be re-derived without one")
    else:
        r = subprocess.run([str(PY), str(TOOL), "--trace-dir", str(tr), "--config", str(cfg),
                            "--phase", "target_capture"], capture_output=True, text=True, timeout=1200)
        out = r.stdout + r.stderr
        check(r.returncode == 0, f"the one-layer census runs (rc={r.returncode})")
        m = re.search(r"(\d+\.\d+) nodes of (\d+) total", out)
        check(bool(m), f"the unbilled population is counted out of the graph itself: {m.group(0) if m else '-'}")
        if m:
            share = float(m.group(1)) / float(m.group(2))
            check(0.3 < share <= 1.0,
                  f"the unbilled share of nodes is a real fraction, not a mis-attribution: {share:.0%}")
        w = re.search(r"([\d.]+) us per unbilled node", out)
        check(bool(w), "the composition-weighted per-node price is printed")
        if w:
            v = float(w.group(1))
            check(1.0 <= v <= 4.0,
                  f"the weighted node price sits between the dispatch floor and the dearest measured node: "
                  f"{v} us/node")
        n = re.search(r"named by a measured bench op: (\d+)/(\d+)", out)
        check(bool(n) and int(n.group(1)) * 2 >= int(n.group(2)),
              f"most nodes carry a measured price rather than the fallback: "
              f"{n.group(0) if n else 'not printed'}")
        check("honest interval" in out, "the projection is printed as an interval with its bias named")
        check("NOT graph nodes" in out or "not double counted" in out,
              "all-reduce kernels are excluded from the node bill because they are not captured in the graphs")
        check("do not reuse the target's" in out,
              "the drafter is told to be measured in its own pass rather than priced at the target's rate")

    print()
    if fails:
        print(f"GATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE: PASS - per-layer rate comes from a one-layer graph or not at all, and the price is bounded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
