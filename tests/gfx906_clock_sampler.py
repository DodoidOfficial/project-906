# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""The clock sampler must answer "was it DVFS?" without being able to answer it wrongly.

The caller's judgement is that DVFS cannot be limiting a 62 ms continuous decode step, and that
is almost certainly right. The point of measuring is not to relitigate it -- it is that an
unexamined assumption which happens to be load-bearing on a 40 ms finding should be checked by a
number rather than kept as a belief. Which means the instrument must be able to say "I did not
see any load", because a sampler that reported "clocks fine" after sampling an idle box would
settle the question wrongly and definitively.

Run: .venv/bin/python -m pytest -q --noconftest tests/gfx906_clock_sampler.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

_CANDS = [Path("/home/user/vllm-gfx906-mobydick/tools/gfx906_fence/clock_sampler.py"),
          Path("/home/user/vllm-native/clock_sampler.py")]
_path = next((p for p in _CANDS if p.exists()), None)
if _path is None:
    pytest_skip = True
else:
    pytest_skip = False
    _spec = importlib.util.spec_from_file_location("gfx906_clock_sampler", _path)
    cs = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(cs)

import pytest  # noqa: E402

if pytest_skip:
    pytest.skip("clock_sampler.py not present", allow_module_level=True)


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "clocks.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ts", "card", "sclk_mhz", "mclk_mhz",
                                           "fclk_mhz", "use_pct", "power_w", "perf",
                                           "pcie"])
        w.writeheader()
        for i, r in enumerate(rows):
            r.setdefault("ts", f"179565000{i}.000")
            r.setdefault("card", 0)
            r.setdefault("fclk_mhz", 550)
            # A row without a clock is not a clock sample: clock_stats drops it as bad, so the
            # per-card fixtures below (which care only about watts, or only about mclk) would
            # otherwise produce an empty result and a confusing assertion.
            r.setdefault("sclk_mhz", 1725)
            r.setdefault("mclk_mhz", 1000)
            r.setdefault("perf", "auto")
            r.setdefault("power_w", 200)
            w.writerow(r)
    return p


def test_steady_clocks_under_load_report_no_sag(tmp_path):
    p = _write(tmp_path, [{"sclk_mhz": 1180, "mclk_mhz": 1000, "use_pct": 95,
                           "pcie": "0 (8.0GT/s x16)"}] * 20)
    got = cs.clock_stats(p)
    assert got["clk_busy_sag_pct_outlier"] == 0.0, got
    assert got["clk_busy_sclk_min"] == 1180, got
    assert got["clk_busy_sclk_at_max_pct"] == 100.0, got
    assert got["clk_verdict"].startswith("clocks pinned"), got
    assert got["clk_pcie_busy"] == ["0 (8.0GT/s x16)"], got
    assert "clk_note" not in got or not got["clk_note"], got


def test_a_real_dvfs_sag_under_load_is_caught(tmp_path):
    rows = [{"sclk_mhz": 1180, "mclk_mhz": 1000, "use_pct": 90,
             "pcie": "0 (8.0GT/s x16)"}] * 10
    rows += [{"sclk_mhz": 400, "mclk_mhz": 350, "use_pct": 80,
              "pcie": "0 (8.0GT/s x16)"}] * 10
    got = cs.clock_stats(_write(tmp_path, rows))
    # Half the samples at 400 MHz is a real sag: 50% of busy samples below 75% of max, and
    # the outlier statistic says 66.1% (400/1180) which is the right question to ask.
    assert got["clk_busy_sag_pct_outlier"] == pytest.approx(66.1, abs=0.2), got
    assert got["clk_busy_sclk_min"] == 400, got
    assert got["clk_busy_sclk_low_pct"] == 50.0, got
    assert got["clk_verdict"].startswith("clocks NOT pinned"), got
    assert "live candidate" in got["clk_verdict"], got


def test_this_box_s_real_clock_histogram_is_called_clean(tmp_path):
    """The distribution behind window 20261125-1955, as sampled.

    sclk 1725/1606/1485 are intermediate DPM states, not sag -- 1606 is 93% of max, so a
    tolerance that only accepted the top bin would call this run "not pinned" and invent a
    DVFS finding. And the 21 samples at 925 MHz out of 4253 busy samples are exactly what the
    minimum reports as "sag 46.4%": a statistic that turns 0.5% of samples into a headline
    would have spent the evening disproving a caller who was right about the box.
    """
    rows = ([{"sclk_mhz": 1725, "mclk_mhz": 1000, "use_pct": 100}] * 3292
            + [{"sclk_mhz": 1606, "mclk_mhz": 1000, "use_pct": 100}] * 705
            + [{"sclk_mhz": 1485, "mclk_mhz": 800, "use_pct": 100}] * 248
            + [{"sclk_mhz": 1386, "mclk_mhz": 800, "use_pct": 100}] * 16
            + [{"sclk_mhz": 925, "mclk_mhz": 350, "use_pct": 100}] * 21)
    got = cs.clock_stats(_write(tmp_path, rows))
    # Expectations derived from the fixture, not remembered from a terminal: 3997 of 4282
    # busy samples sit at max on both clocks (the 248+16+21 at 800 MHz mclk / 1386 & 925 MHz
    # sclk are the ones that are not).
    at_max = (3292 + 705) / (3292 + 705 + 248 + 16 + 21) * 100
    assert got["clk_busy_sclk_at_max_pct"] == pytest.approx(at_max, abs=0.1), got
    assert got["clk_busy_mclk_at_max_pct"] == pytest.approx(at_max, abs=0.1), got
    assert got["clk_busy_sag_pct_outlier"] == pytest.approx(46.4, abs=0.2), got
    assert got["clk_busy_sclk_low_pct"] <= 0.5, got
    assert got["clk_verdict"].startswith("clocks pinned"), got
    assert "DVFS excluded" in got["clk_verdict"], got


def test_idle_clocks_are_not_reported_as_a_clean_result(tmp_path):
    """The trap this exists to avoid: idle sclk 925 / mclk 350 is NORMAL, not a finding.

    A summary that reported "sclk min 925 MHz, mclk min 350 MHz" from an idle box would look
    exactly like the DVFS story dvfs-mi50.md warns about, and would have 'proven' a claim that
    the run never tested. No busy samples must produce a named note instead.
    """
    p = _write(tmp_path, [{"sclk_mhz": 925, "mclk_mhz": 350, "use_pct": 0,
                           "pcie": "0 (8.0GT/s x8)"}] * 15)
    got = cs.clock_stats(p)
    assert got["clk_busy_sag_pct_outlier"] is None, got
    assert got["clk_busy_sclk_min"] is None, got
    assert "neither confirmed nor excluded" in got["clk_verdict"], got
    assert "neither confirmed nor excluded" in got["clk_note"], got
    assert got["clk_busy_frac_pct"] == 0.0, got


def test_mixed_link_widths_are_visible_under_load(tmp_path):
    """x8 on three cards at idle is either an asymmetric mesh or ordinary power management.

    Those two have opposite consequences for a pull all-reduce whose cost is set by the slowest
    link, and only the busy samples distinguish them -- so the busy link set is reported
    separately from the idle set instead of merged into one list where it disappears.
    """
    rows = [{"sclk_mhz": 1180, "mclk_mhz": 1000, "use_pct": 70,
             "pcie": "0 (8.0GT/s x16)"} for _ in range(5)]
    rows += [{"sclk_mhz": 1180, "mclk_mhz": 1000, "use_pct": 70,
              "pcie": "0 (8.0GT/s x8)"} for _ in range(5)]
    got = cs.clock_stats(_write(tmp_path, rows))
    assert len(got["clk_pcie_busy"]) == 2, got
    assert got["clk_busy_sag_pct_outlier"] == 0.0, got


def test_missing_or_unparseable_csv_is_named_not_zero(tmp_path):
    assert "did not run" in cs.clock_stats(tmp_path / "absent.csv")["clk_note"]
    bad = tmp_path / "clocks.csv"
    bad.write_text("ts,card,sclk_mhz\n1,0,\n2,0,\n")
    got = cs.clock_stats(bad)
    assert got["clk_samples"] == 0 and got["clk_note"], got


def test_parser_reads_this_box_s_real_output():
    """Captured from `rocm-smi --showclocks --showuse --showperflevel --json` on this host."""
    blob = json.dumps({
        "card0": {"sclk clock speed:": "(925Mhz)", "mclk clock speed:": "(350Mhz)",
                  "fclk clock speed:": "(550Mhz)", "socclk clock speed:": "(309Mhz)",
                  "pcie clock level": "0 (8.0GT/s x8)", "Performance Level": "auto",
                  "GPU use (%)": "37"},
        "card7": {"sclk clock speed:": "(1180Mhz)", "mclk clock speed:": "(1000Mhz)",
                  "pcie clock level": "0 (8.0GT/s x16)", "Performance Level": "auto",
                  "GPU use (%)": "0"},
    })
    got = cs.parse_smi([blob])
    assert got[0]["sclk"] == 925 and got[0]["mclk"] == 350, got
    assert got[0]["use"] == 37 and got[0]["pcie"].endswith("x8)"), got
    assert got[7]["sclk"] == 1180 and got[7]["pcie"].endswith("x16)"), got


def test_parser_survives_a_key_change_rather_than_looking_idle():
    """A sampler that silently stops parsing looks identical to a box that went idle."""
    got = cs.parse_smi([json.dumps({"card0": {"GPU use (%)": "44"}})])
    assert got[0]["use"] == 44, got
    assert "sclk" not in got[0], got
    assert cs.parse_smi(["not json"]) == {}
    assert cs.parse_smi([None]) == {}


# ------------------------------------------------------- per-card power -----

def test_power_is_parsed_and_the_first_key_wins():
    """rocm-smi can report average and instantaneous power; mixing them mid-series is worse
    than picking one, because the per-card median is compared ACROSS cards, not over time."""
    blob = json.dumps({"card0": {"average graphics power (s):": "(207.0W)",
                                 "current graphics power (s):": "(12.0W)",
                                 "GPU use (%)": "100"}})
    got = cs.parse_smi([blob])
    assert got[0]["power"] == 207, got


def test_a_quiet_card_at_full_utilisation_is_named_not_averaged(tmp_path):
    """The caller's nvtop, as a statistic: six cards ~200 W, two at 55/112 W, all at 100%.

    Utilisation cannot see this at all -- every card reads 100% -- and an eight-card power
    average would bury it. This is the outside view of "resident kernel, no memory traffic",
    which is what two ablations that removed 19.4 ms of device work for 3.5 ms of effect
    implied from the inside.
    """
    rows = [{"use_pct": 100, "power_w": 207, "card": c} for c in range(6) for _ in range(40)]
    rows += [{"use_pct": 100, "power_w": 55, "card": 6} for _ in range(40)]
    rows += [{"use_pct": 100, "power_w": 112, "card": 7} for _ in range(40)]
    got = cs.clock_stats(_write(tmp_path, rows))
    assert got["clk_power_spread_pct"] == pytest.approx(73.4, abs=1.0), got
    assert "c6:55W" in got["clk_power_by_card"], got
    assert "resident-but-not-computing" in got["clk_power_note"], got


def test_uniform_power_reports_a_spread_and_no_accusation(tmp_path):
    rows = [{"use_pct": 100, "power_w": 200 + (c % 3), "card": c} for c in range(8)
            for _ in range(30)]
    got = cs.clock_stats(_write(tmp_path, rows))
    assert got["clk_power_spread_pct"] <= 2.0, got
    assert "clk_power_note" not in got, got


def test_a_global_dpm_dip_and_a_single_quiet_rank_are_told_apart(tmp_path):
    """Same aggregate mclk number, opposite meanings: 12% of samples at 800 MHz is a global DPM
    state if all eight cards dip together (20261125-2045's reference arm: 87.1-90.1% at max on
    every card, which bounds the whole effect near 1.5 ms/step) and a rank doing less work if
    one card dips alone."""
    # The dip must be independent of the card index: `i % 8` for BOTH would put every dipped
    # sample on card 0, which is the non-uniform case, and the test would pass for the wrong
    # reason while asserting the opposite.
    uniform = [{"use_pct": 100, "mclk_mhz": (800 if (i // 8) % 8 == 0 else 1000),
                "card": i % 8} for i in range(8 * 40)]
    assert cs.clock_stats(_write(tmp_path, uniform))["clk_dip_uniform"] == 1
    one = [{"use_pct": 100, "mclk_mhz": (350 if c == 3 else 1000), "card": c}
           for c in range(8) for _ in range(40)]
    assert cs.clock_stats(_write(tmp_path, one)).get("clk_dip_uniform") == 0, \
        "one card alone must not read as a global dip"
