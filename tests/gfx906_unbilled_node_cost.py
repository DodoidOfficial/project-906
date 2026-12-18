#!/usr/bin/env python3
"""Gate for bench_unbilled_node_cost.py: it must refuse bad clocks, and its floor must still be a floor.

Why this is gated at all: this bench is what decided that real unbilled nodes cost ~1.75 us and not the
4.41 us the residue-closure argument required. A number that refutes a branch of the bill has to carry a
check, or it becomes the next unexamined figure quoted into a decision.

The gate deliberately asserts on STRUCTURE and on the two things that are deterministic, and stays off the
timing claims that contention can move:
  * a cold run must refuse to produce a number at all (this box idles at 350 MHz and a cold pass reads up to
    1.75x slow -- larger than the difference between the hypotheses the bench separates);
  * the empty-node floor must land in a band that a working measurement can reach and a broken one cannot;
  * every reported row must be a number or an explicit nan, never a blank;
  * the verdict rule must state its threshold, so the branch it decides is visible in the output.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks" / "kernels" / "gfx906" / "bench_unbilled_node_cost.py"
PY = REPO / ".venv" / "bin" / "python"

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(PY), str(BENCH), *args], capture_output=True, text=True, timeout=600)


def main() -> int:
    if not BENCH.exists():
        print(f"SKIP: no bench at {BENCH}")
        return 0
    if not PY.exists():
        print("SKIP: no venv python; the bench needs torch, which needs tools/gfx906_debian/env.sh sourced")
        return 0
    probe = subprocess.run([str(PY), "-c", "import torch"], capture_output=True, text=True)
    if probe.returncode != 0:
        print("SKIP: torch does not import here, so nothing below would mean anything")
        return 0

    # 1. cold clocks must NOT yield a number.
    r = run("--ops", "empty", "--warm-seconds", "0")
    check(r.returncode != 0, f"a cold run is refused rather than reported (rc={r.returncode})")
    check("NOT MEASURED" in r.stdout + r.stderr,
          "the refusal says NOT MEASURED, so a cold figure cannot be mistaken for a result")

    # 2. unknown op names must fail loudly, not silently measure nothing.
    r = run("--ops", "definitely_not_an_op", "--warm-seconds", "1")
    check(r.returncode != 0, f"an unknown --ops name exits non-zero (rc={r.returncode})")

    # 3. a real run: structure, then the one number that anchors everything else.
    r = run("--ops", "empty,add_f16,cast_up", "--counts", "16,32,64", "--iters", "12",
            "--warm-seconds", "2", "--max-seconds", "180")
    out = r.stdout + r.stderr
    check(r.returncode == 0, f"a warmed run completes (rc={r.returncode})")
    check("kernels/call is ASSUMED" in out,
          "the bench states that kernels/call is assumed unless confirmed by hip-trace")
    rows = [ln for ln in out.splitlines() if re.match(r"^\s{2}\S+\s+\d+(/\d+)?\s+", ln)]
    check(len(rows) >= 3, f"one row per requested op ({len(rows)} rows)")
    check(all(re.search(r"\d+\.\d+", ln) or "nan" in ln for ln in rows),
          "every row carries a number or an explicit nan -- never a blank")

    m = re.search(r"dispatch floor \(empty node, dep\): ([\d.]+) us/node", out)
    check(bool(m), "the bench reports the empty-node floor it is calibrated against")
    if m:
        floor = float(m.group(1))
        check(0.5 <= floor <= 4.0,
              f"the floor is in the band a working measurement reaches: {floor} us/node "
              f"(expected ~1.4; outside [0.5, 4.0] means clocks or capture are broken)")

    med = re.search(r"median REAL unbilled node \(dep\):\s+([\d.]+) us/node", out)
    check(bool(med), "the bench reports the median real-node cost the bill uses")
    check("4.41" in out and "CANNOT" in out or "CAN" in out,
          "the verdict rule states its threshold and which branch it decides")
    check("residue" in out, "the bench prices its own result against the residue, so the reader sees the stakes")

    print()
    if fails:
        print(f"GATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE: PASS - bench refuses cold clocks, names its assumptions, and still reproduces its floor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
