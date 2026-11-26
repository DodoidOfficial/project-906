#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Sample GPU clocks / utilization through a run, so "was it DVFS?" becomes a column.

Why this exists even though the caller's judgement is that DVFS cannot be limiting these runs
(and is almost certainly right: a 62 ms decode step is continuous work, DVFS reacts to
utilization smoothed over far longer windows than that, and downclocking under sustained 8-GPU
inference would be a VBIOS defect affecting every workload on the box). That reasoning is
sound; it is also the kind of sound reasoning that stays unexamined because checking it feels
expensive. This makes checking it free: a sidecar that reads `rocm-smi` every 200 ms costs
nothing measurable, does not open a device handle, and turns "I've watched the clocks" into
numbers in the arm directory -- including the ones nobody was looking for, like PCIe link state
and the perf level.

The statistic that answers the question is NOT the minimum clock. Idle sclk on this box is
925 MHz and idle mclk 350 MHz, so a raw minimum just reports that the box idled between reps --
the thing `docs/gfx906/dvfs-mi50.md` warns about for short microbenchmarks. What matters is the
minimum clock **while the GPU read busy**: if under load sclk never leaves a narrow band, DVFS
is exonerated for that run by observation rather than by argument.

Usage:
  clock_sampler.py --out <dir>/clocks.csv --seconds 600 &      # sample until told to stop
  clock_sampler.py --stats <dir>/clocks.csv                    # summarise afterwards
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

# A sample counts as "under load" at or above this GPU utilisation. 20% is deliberately low:
# decode at concurrency 1 does not saturate these cards -- that is one of the findings -- so a
# 50% threshold would throw away the very samples that prove clocks stayed up during decode.
BUSY_PCT = 20

_NUM = re.compile(r"(\d+)")


def _mhz(blob: str) -> int | None:
    """'(925Mhz)' -> 925. None if there is no number to read."""
    m = _NUM.search(blob or "")
    return int(m.group(1)) if m else None


def parse_smi(blob: str) -> dict[int, dict]:
    """Merge `--showclocks` and `--showuse --showperflevel` JSON into {card: {...}}.

    Parsing is tolerant on purpose: rocm-smi changes key text between releases, and a sampler
    that stops writing rows because a key gained a colon would look identical to a run where
    the box was idle. Missing fields become None and are counted in the summary instead.
    """
    out: dict[int, dict] = {}
    for chunk in ([blob] if isinstance(blob, str) else blob):
        if not chunk:
            continue
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        for key, vals in data.items():
            m = re.match(r"card(\d+)", str(key))
            if not m or not isinstance(vals, dict):
                continue
            g = out.setdefault(int(m.group(1)), {})
            for k, v in vals.items():
                kl = str(k).lower()
                if kl.startswith("sclk clock speed"):
                    g["sclk"] = _mhz(str(v))
                elif kl.startswith("mclk clock speed"):
                    g["mclk"] = _mhz(str(v))
                elif kl.startswith("fclk clock speed"):
                    g["fclk"] = _mhz(str(v))
                elif "pcie clock level" in kl:
                    g["pcie"] = str(v)
                elif kl.startswith("gpu use"):
                    g["use"] = _mhz(str(v))          # same parser: first integer
                elif "performance level" in kl:
                    g["perf"] = str(v)
    return out


def read_smi(timeout: float = 10.0) -> dict[int, dict]:
    """One rocm-smi read. Never raises: a failed sample is a gap in the CSV, not a dead run."""
    blobs = []
    for args in (["--showclocks", "--showuse", "--showperflevel", "--json"],):
        try:
            p = subprocess.run(["rocm-smi", *args], capture_output=True, text=True,
                               timeout=timeout)
            blobs.append(p.stdout)
        except Exception:                         # noqa: BLE001
            continue
    return parse_smi(blobs)


def sample(out: Path, seconds: float, interval: float) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    t_end = time.monotonic() + (seconds if seconds > 0 else 86400.0)
    n = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ts", "card", "sclk_mhz", "mclk_mhz", "fclk_mhz", "use_pct",
                    "perf", "pcie"])
        while time.monotonic() < t_end:
            t0 = time.time()
            cards = read_smi()
            for idx in sorted(cards):
                c = cards[idx]
                w.writerow([f"{t0:.3f}", idx, c.get("sclk", ""), c.get("mclk", ""),
                            c.get("fclk", ""), c.get("use", ""), c.get("perf", ""),
                            c.get("pcie", "")])
            fh.flush()
            n += 1
            time.sleep(max(0.0, interval - (time.time() - t0)))
    return n


def clock_stats(path: Path) -> dict:
    """Summarise a clocks.csv. Reports the BUSY minimum, not the raw minimum."""
    if not path or not path.exists():
        return {"clk_samples": 0, "clk_note": "no clocks.csv (sampler did not run)"}
    sclk_busy, sclk_all, mclk_busy, use, pcie = [], [], [], [], set()
    # Link states seen WHILE BUSY, kept separate from the idle set. At idle this box reports a
    # mix of "8.0GT/s x8" (cards 0, 1, 5) and x16 (2, 3, 4, 6, 7), which is equally consistent
    # with an asymmetric mesh and with ordinary per-link power management -- and the two have
    # opposite consequences for a pull all-reduce whose cost is set by the slowest link. Only
    # the busy samples can tell them apart, so they are recorded separately rather than mixed
    # into one set where the answer is invisible.
    pcie_busy: set[str] = set()
    bad_rows = 0
    with open(path) as fh:
        for row in csv.DictReader(fh):
            try:
                u = int(row.get("use_pct") or 0)
            except ValueError:
                u = 0
            use.append(u)
            pcie.add(row.get("pcie") or "")
            try:
                s = int(row["sclk_mhz"])
                m = int(row["mclk_mhz"])
            except (KeyError, TypeError, ValueError):
                bad_rows += 1
                continue
            sclk_all.append(s)
            if u >= BUSY_PCT:
                sclk_busy.append(s)
                mclk_busy.append(m)
                pcie_busy.add(row.get("pcie") or "")
    if not sclk_all:
        return {"clk_samples": 0,
                "clk_note": f"clocks.csv had no readable clock rows (bad={bad_rows})"}
    mx = max(sclk_all)
    out = {
        "clk_samples": len(sclk_all),
        "clk_sclk_max": mx,
        "clk_sclk_med": int(statistics.median(sclk_all)),
        "clk_busy_frac_pct": round(100.0 * len(sclk_busy) / max(1, len(use)), 1),
        "clk_pcie_idle": sorted(p for p in pcie if p)[:3],
        "clk_pcie_busy": sorted(p for p in pcie_busy if p)[:3],
    }
    if sclk_busy:
        # Distribution, not minimum. Window 20261125-1955 is the object lesson: 94% of its
        # busy samples were at mclk 1000 (max) and 75% at sclk 1725 (max), and the minimum
        # came from 21 samples out of 5336 -- 0.4%. Reported as "sag 46.4%" that reads as a
        # DVFS finding when the run had none, and it came within one careless sentence of
        # overturning a caller who was right. A minimum is a question ("how often, and was
        # it during the scored reps?"), so the verdict below is computed from the fractions
        # and the minimum is kept only as a labelled outlier count.
        mxx = max(mclk_busy) if mclk_busy else 0
        n = len(sclk_busy)
        # "at max" tolerates the intermediate DPM states, which are NOT sag: this box steps
        # sclk 1725 -> 1606 -> 1485 -> ... and 1606 is 93% of max, i.e. the card is boosted
        # and merely not at the top bin. A 95% tolerance would have called window 20261125-
        # 1955's perfectly healthy run "clocks not pinned" (75% at max) and manufactured the
        # DVFS finding all over again, in the opposite direction.
        at_s = sum(1 for s in sclk_busy if s >= mx * 0.90)
        at_m = sum(1 for m in mclk_busy if m >= mxx * 0.90) if mclk_busy else 0
        low_s = sum(1 for s in sclk_busy if s < mx * 0.75)
        low_pct = round(100.0 * low_s / n, 1)
        out["clk_busy_n"] = n
        out["clk_busy_sclk_at_max_pct"] = round(100.0 * at_s / n, 1)
        out["clk_busy_mclk_at_max_pct"] = round(100.0 * at_m / max(1, len(mclk_busy)), 1)
        out["clk_busy_sclk_p50"] = int(statistics.median(sclk_busy))
        out["clk_busy_sclk_min"] = min(sclk_busy)
        out["clk_busy_sclk_low_n"] = low_s
        out["clk_busy_sclk_low_pct"] = low_pct
        out["clk_busy_mclk_min"] = min(mclk_busy) if mclk_busy else None
        # Retained for continuity with older rows, explicitly labelled as the outlier
        # statistic it is -- do not read it as "the clocks sagged by this much".
        out["clk_busy_sag_pct_outlier"] = round(100.0 * (1.0 - min(sclk_busy) / mx), 1)
        if (out["clk_busy_sclk_at_max_pct"] >= 90.0
                and out["clk_busy_mclk_at_max_pct"] >= 90.0
                and low_pct <= 2.0):
            out["clk_verdict"] = (f"clocks pinned at max under load (sclk {mx} MHz in "
                                  f"{out['clk_busy_sclk_at_max_pct']}% of busy samples, "
                                  f"mclk {mxx} MHz in {out['clk_busy_mclk_at_max_pct']}%) "
                                  f"-- DVFS excluded; {low_s} low sample(s) are outliers")
        else:
            out["clk_verdict"] = (f"clocks NOT pinned: only "
                                  f"{out['clk_busy_sclk_at_max_pct']}% of busy samples at "
                                  f"sclk max and {out['clk_busy_mclk_at_max_pct']}% at mclk "
                                  f"max -- DVFS is a live candidate for this arm")
    else:
        # Named rather than left blank: a sampler that ran outside the load window must not
        # be readable as "clocks were fine".
        out["clk_busy_sclk_min"] = None
        out["clk_busy_sag_pct_outlier"] = None
        out["clk_verdict"] = "no busy samples -- DVFS neither confirmed nor excluded"
        out["clk_note"] = (f"no sample reached {BUSY_PCT}% utilisation -- the sampler ran "
                           "outside the load window, so DVFS is neither confirmed nor "
                           "excluded by this run")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="csv to write")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = until terminated")
    ap.add_argument("--interval", type=float, default=0.2)
    ap.add_argument("--stats", help="summarise an existing csv and exit")
    a = ap.parse_args()
    if a.stats:
        print(json.dumps(clock_stats(Path(a.stats)), indent=1))
        return 0
    if not a.out:
        print("need --out or --stats", file=sys.stderr)
        return 2
    n = sample(Path(a.out), a.seconds, a.interval)
    print(f"clock sampler: {n} sample rounds -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
