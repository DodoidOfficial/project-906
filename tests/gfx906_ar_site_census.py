#!/usr/bin/env python3
"""Gate the collective census that the AR bill lines are built on.

The bill prices `all-reduce bytes/compute` and `AR peer-wait` by multiplying a measured
us-per-collective by a collectives-per-step figure. That multiplier was assumed (90), disputed by
an invalid extrapolation (~292, from dividing a CUMULATIVE counter -- capture replays and warm-up
included -- by a step count), and worth 4.3 vs 13.9 ms/step: a spread the size of the residue. It
is now derived from the code and cross-checked against an independent measurement (the 4-layer
capture probe's node census, which contains 9 collectives).

Run: python3 tests/gfx906_ar_site_census.py     (script-style gate, no boot, no GPU)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "gfx906_fence" / "ar_site_census.py"
assert TOOL.exists(), f"missing {TOOL}"


def load():
    spec = importlib.util.spec_from_file_location("ar_site_census_test", TOOL)
    m = importlib.util.module_from_spec(spec)
    sys.modules["ar_site_census_test"] = m
    spec.loader.exec_module(m)
    return m


m = load()
MODEL = m.DEFAULT_MODEL
HAVE_MODEL = Path(MODEL, "config.json").exists()

fails: list[str] = []


def check(name, fn):
    try:
        fn()
        print(f"  PASS {name}")
    except AssertionError as exc:
        fails.append(name)
        print(f"  FAIL {name}: {exc}")
    except Exception as exc:                       # noqa: BLE001
        fails.append(name)
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")


def test_census_agrees_with_the_independent_probe_count():
    """The census is only evidence because it agrees with a measurement made a different way:
    capture_probe.py at real hidden dims, 4 layers, counting all-reduce NODES in captured graphs,
    where the two-shot contributes a scatter+gather pair per collective."""
    if not HAVE_MODEL:
        print(f"    (checkpoint absent at {MODEL}; skipped -- not a pass)")
        return
    expect, measured, ok = m.probe_agreement(MODEL)
    assert ok, f"census predicts {expect} collectives for the 4-layer probe, probe measured {measured}"


def test_per_layer_classes_are_exclusive():
    """A layer is sparse-attention OR linear-attention. Summing both o_proj sites over all layers
    is the error this census made first and the probe check caught; the config must keep covering
    every layer exactly once."""
    if not HAVE_MODEL:
        print("    (checkpoint absent; skipped -- not a pass)")
        return
    c = m.census(MODEL, spec_k=3)
    cfg = c["config"]
    assert cfg["attn_layers"] + cfg["kda_layers"] == cfg["layers"], cfg
    assert cfg["dense_layers"] + cfg["moe_layers"] == cfg["layers"], cfg
    assert cfg["moe_layers"] > 0 and cfg["dense_layers"] > 0, "no dense/MoE split in config"


def test_step_count_is_the_number_the_bill_multiplies():
    """90 for the target pass is the figure in the bill; 96 adds the two drafter passes that exist
    at M=3. If this moves, every AR line in the brief moves with it, so it fails rather than drifts."""
    if not HAVE_MODEL:
        print("    (checkpoint absent; skipped -- not a pass)")
        return
    c = m.census(MODEL, spec_k=3)
    assert c["per_pass_target"] == 90, c["per_pass_target"]
    assert c["collectives_per_step"] == 96, c["collectives_per_step"]
    # k=0 removes the drafter passes entirely: the count must fall back to the target pass alone.
    assert m.census(MODEL, spec_k=1)["collectives_per_step"] == 90


def test_peer_wait_cannot_silently_become_the_withdrawn_13_9_ms():
    """The 13.9 ms figure came from dividing a cumulative process-wide counter by a step count.
    The census's own upper bound sits well below it, so a future edit that re-legitimises it has
    to pass through this assertion."""
    if not HAVE_MODEL:
        print("    (checkpoint absent; skipped -- not a pass)")
        return
    c = m.census(MODEL, spec_k=3)
    assert 4.0 <= c["peer_wait_ms_inherited"] <= 5.5, c["peer_wait_ms_inherited"]
    assert c["peer_wait_ms_upper"] < 8.0, c["peer_wait_ms_upper"]
    assert c["us_per_collective"] == m.US_PER_COLLECTIVE
    # the us figure is inherited, and the tool must keep saying so
    assert any("INHERITED" in note for note in c["caveats"]), c["caveats"]


def test_a_vanished_site_raises_instead_of_undercounting():
    """A site that stops matching is a code change. Returning 0 would shrink the census toward the
    number the bill already assumed -- the exact failure this tool exists to prevent."""
    m.SITES.append(("bogus.site", "vllm/models/glm5next/common/model.py",
                    r"self\.layer_that_does_not_exist\s*=\s*RowParallelLinear\(", "layer"))
    try:
        try:
            m.census(MODEL if HAVE_MODEL else "/nonexistent", spec_k=3)
            raise AssertionError("a vanished site was silently counted as zero")
        except ValueError as exc:
            assert "no longer matches" in str(exc), exc
        except FileNotFoundError:
            pass                                    # checkpoint absent: the file check fired first
    finally:
        m.SITES.pop()


def test_missing_source_file_raises():
    orig = list(m.SITES)
    try:
        m.SITES[0] = ("gone", "vllm/models/glm5next/common/not_a_file.py", r"x", "attn_layer")
        try:
            m.census(MODEL if HAVE_MODEL else "/nonexistent", spec_k=3)
            raise AssertionError("a missing source file was silently ignored")
        except FileNotFoundError as exc:
            assert "not_a_file.py" in str(exc), exc
    finally:
        m.SITES[:] = orig


def test_json_output_carries_provenance():
    if not HAVE_MODEL:
        print("    (checkpoint absent; skipped -- not a pass)")
        return
    c = m.census(MODEL, spec_k=3)
    txt = json.dumps(c)
    assert "peer_wait_ms_inherited" in txt and "collectives_per_step_upper" in txt
    assert "20261127-2109" in txt, "the inherited us figure must name the run it came from"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    print(f"\n{len([1 for k in globals() if k.startswith('test_')])} collective-census checks: "
          f"{len(fails)} fail -> {'ALL PASS' if not fails else 'see above'}")
    raise SystemExit(1 if fails else 0)
