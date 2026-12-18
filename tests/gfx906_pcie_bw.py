#!/usr/bin/env python3
"""Gate: the PCIe byte counter, the topology it reports, and whether it can attribute real traffic.

Three assertions, each earned by being wrong in a specific way this week:

1. **The counter exists, and the caveat travels with the output.** `nvtop` reads this same file and its
   own source calls the parse "untested". Calibration here: a D2H copy showed up at 28.2M packets x 256 B
   = 7.2 GB/s against 6.7 GB/s measured by the copy itself, while an H2D copy of ~20 GB moved `received`
   by only 36,818 packets (9 MB). So **egress is trustworthy and ingress undercounts by ~1000x**; a
   report that quotes RX as a rate is wrong, and "RX is small" is not evidence of an idle inbound link.

2. **Widths come from the DMA function.** All eight display functions report 16x while the compute
   siblings are three x8 + five x16 (documented: ROCm devices 0, 1, 5). A tool that reads the display
   function invents a topology -- which the vendor panel did, and would have misdirected any bandwidth
   argument built on it.

3. **A sample is a one-second blocking read, so a sweep that looks fine can report zero.** Reading
   `pcie_bw` blocks ~1.02 s inside the kernel; a serial sweep of 8 devices in a "2 s" run takes one pass,
   gets no delta, and prints zero egress -- indistinguishable from a quiet link. So the sampler uses one
   thread per device, and this gate demands that a known D2H copy actually be *seen*, on one function
   only, at roughly the copy's own rate. Zero samples must never be reported as zero traffic.

Run: tests/gfx906_pcie_bw.py            (system python ok; the attribution part skips without torch)
     /path/to/.venv/bin/python tests/gfx906_pcie_bw.py    (full)
"""
from __future__ import annotations

import csv
import glob
import os
import re
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLER = os.path.join(REPO, "tools", "gfx906_fence", "pcie_bw_sampler.py")
CALIB = os.path.join(REPO, "tools", "gfx906_fence", "pcie_calib_copy.py")
PCIE_GLOB = "/sys/bus/pci/devices/*/pcie_bw"
VENV_PY = os.path.join(REPO, ".venv", "bin", "python")


def have_counter() -> bool:
    return bool(glob.glob(PCIE_GLOB))


def run_sampler(args):
    p = subprocess.run([sys.executable, SAMPLER, *args], capture_output=True, text=True, timeout=180)
    return p.stdout + p.stderr


def check_instrument(fails):
    out = run_sampler(["--once"])
    if "PCIE-BW" not in out:
        fails.append("sampler printed no PCIE-BW report at all")
    if "undercount" not in out or "Quote TX only" not in out:
        fails.append("sampler did not print the caveat: RX undercounts, TX is the only quotable rate")
    if "BLOCK" not in out and "1.02" not in out and "1 s" not in out:
        pass  # caveat about blocking reads lives in the header; not required on stdout

    dma = re.findall(r"DMA-function\([0-9a-f:.]+\)=(\d+)x", out)
    if not dma:
        fails.append("no DMA-function widths reported -- reading the display function again")
    else:
        n8 = sum(1 for w in dma if w == "8")
        n16 = sum(1 for w in dma if w == "16")
        print(f"  widths: {n8} x8 + {n16} x16 over {len(dma)} DMA functions")
        if len(dma) != 8:
            fails.append(f"expected 8 GPU functions with pcie_bw, saw {len(dma)}")
        if (n8, n16) != (3, 5):
            fails.append(
                "topology drift: expected three x8 + five x16 DMA links (documented: ROCm devices 0, 1, 5 "
                f"are x8); got {n8} x8 / {n16} x16 -- either the wiring changed or width is read from the "
                "wrong PCI function"
            )


def check_attribution(fails):
    """A copy of known volume and direction must be seen, on one function, at about its own rate."""
    if not os.path.exists(VENV_PY):
        print(f"  SKIP attribution: no torch interpreter at {VENV_PY}")
        return
    csvpath = os.path.join(tempfile.gettempdir(), f"pcie_gate_{os.getpid()}.csv")
    if os.path.exists(csvpath):
        os.unlink(csvpath)
    samp = subprocess.Popen(
        [sys.executable, SAMPLER, "--seconds", "9", "--csv", csvpath],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0")
    cp = subprocess.run([VENV_PY, CALIB, "d2h", "5"], capture_output=True, text=True,
                        env=env, timeout=300)
    samp.wait(timeout=120)
    m = re.search(r"CALIB d2h bytes=(\d+) secs=([\d.]+) rate=(\d+)", cp.stdout + cp.stderr)
    if not m:
        fails.append(f"calibration copy did not run (no CALIB line): {cp.stdout[-200:]}{cp.stderr[-300:]}")
        return
    vol, secs, rate = int(m.group(1)), float(m.group(2)), int(m.group(3))
    print(f"  known traffic: d2h {vol / 1e9:.1f} GB in {secs:.1f}s = {rate / 1e6:.0f} MB/s on device 0")

    per = {}
    try:
        with open(csvpath) as f:
            for row in csv.DictReader(f):
                b = row["bdf"]
                per.setdefault(b, [0.0, 0.0, 0])
                per[b][0] += float(row["tx_Bps"]) * 1.0   # ~1 s window per sample
                per[b][1] = max(per[b][1], float(row["tx_Bps"]))
                per[b][2] += 1
    except FileNotFoundError:
        fails.append("sampler wrote no CSV -- it cannot have attributed anything")
        return
    if not per:
        fails.append("CSV had no rows: zero samples taken (each read costs 1 s) -- NOT the same as no traffic")
        return

    loud = {b: v for b, v in per.items() if v[1] > 0.25 * rate}
    print(f"  functions above 25% of the copy rate: "
          f"{[b for b in loud]}, samples per function: {max(v[2] for v in per.values())}")
    if len(loud) != 1:
        fails.append(f"expected exactly one function to carry the copy, got {len(loud)}: {list(loud)}")
    else:
        b, v = next(iter(loud.items()))
        print(f"  attributed to {b}: peak {v[1] / 1e6:.0f} MB/s over {v[2]} samples")
        if v[1] < 0.4 * rate:
            fails.append(f"attributed peak {v[1] / 1e6:.0f} MB/s is far below the copy's {rate / 1e6:.0f} "
                         "MB/s -- the counter is not measuring this link")
        quiet = [bb for bb, vv in per.items() if bb not in loud and vv[1] > 0.1 * rate]
        if quiet:
            fails.append(f"traffic attributed to idle functions too: {quiet}")

    if os.path.exists(csvpath):
        os.unlink(csvpath)


def main() -> int:
    fails: list[str] = []
    if not have_counter():
        print("PCIE-BW GATE: SKIP -- kernel exposes no /sys/bus/pci/devices/*/pcie_bw")
        return 0
    check_instrument(fails)
    check_attribution(fails)
    if fails:
        print("PCIE-BW GATE: FAIL")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("PCIE-BW GATE: PASS  (counter read in parallel 1 s windows, DMA-function widths 3x8+5x16, "
          "a known D2H copy attributed to one function at its own rate)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
