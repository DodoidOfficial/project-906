# SPDX-License-Identifier: Apache-2.0
"""Gate for AR census call-site attribution.

Sizes alone could not say whether the 144/192/200 KiB declines are a c=1 decode lever, a concurrency lever,
or a prefill-only lever -- which is the difference between chasing the ceiling and parking it. This gate
proves the attribution exists, names the *caller* rather than the plumbing, and stays silent-cost on the
path that runs hundreds of times per step.

Census swallows every exception by design (it must never break a collective), so every assertion here is on
recorded CONTENT: a counter that did not move is indistinguishable from a workload that did not happen.

Run: .venv/bin/python -m pytest tests/gfx906_ar_census_site.py -q --noconftest
"""
from __future__ import annotations

import io
import os
import contextlib

import pytest

torch = pytest.importorskip("torch")

from vllm.distributed.device_communicators import cuda_communicator as CC  # noqa: E402
from vllm.distributed.device_communicators import custom_all_reduce as CAR  # noqa: E402


class FakeIn:
    """Only numel() and element_size() are used for sizing."""

    def __init__(self, nbytes: int, es: int = 2):
        assert nbytes % es == 0
        self._n, self._es = nbytes // es, es

    def numel(self) -> int:
        return self._n

    def element_size(self) -> int:
        return self._es


class FakeCA:
    def __init__(self, takes: bool):
        self.disabled = False
        self._takes = takes

    def should_custom_ar(self, inp) -> bool:
        return self._takes


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    CC._GFX906_AR_SITES.clear()
    CC._GFX906_AR_BY.clear()
    CC._GFX906_AR_N = 0
    CC._GFX906_AR_REPORTED = 0
    # The real predicate calls into tensor internals; the census only needs a bool.
    monkeypatch.setattr(CAR, "is_weak_contiguous", lambda x: True)
    yield


def test_declined_collective_is_attributed_to_its_caller():
    CC.gfx906_ar_census(FakeIn(200 * 1024), FakeCA(takes=False), None, lambda ws, x: False)
    assert CC._GFX906_AR_SITES, "a declined call must record a site; silence here is not a null result"
    (site, phase, nbytes, why), n = next(iter(CC._GFX906_AR_SITES.items()))
    assert n == 1
    assert nbytes == 200 * 1024, f"payload recorded wrong: {nbytes}"
    assert phase == "serve", f"outside capture the phase must say serve, got {phase}"
    assert why == "ceiling_or_disabled", why
    assert os.path.basename(__file__) in site, (
        f"site must name the CALLER ({os.path.basename(__file__)}), got {site}. Naming the plumbing "
        "instead of the caller is the failure this attribution exists to prevent.")
    for skip in CC._AR_SKIP_FILES:
        assert skip not in site, f"site walked only plumbing: {site}"


def test_taken_collective_records_no_site_because_that_path_is_hot():
    CC.gfx906_ar_census(FakeIn(24 * 1024), FakeCA(takes=True), None, lambda ws, x: False)
    assert CC._GFX906_AR_SITES == {}, (
        "pulled collectives must not pay for a frame walk: they run hundreds of times per step and the "
        "census must not become the thing it measures")
    assert sum(CC._GFX906_AR_BY.values()) == 1, "the size histogram still records the call"


def test_report_prints_the_site_and_says_so_when_there_is_none(capsys):
    CC.gfx906_ar_census(FakeIn(192 * 1024), FakeCA(takes=False), None, lambda ws, x: False)
    CC.gfx906_ar_report("gate")
    out = capsys.readouterr().out
    assert "declined collectives by call site" in out, out
    assert os.path.basename(__file__) in out, out
    assert "192.0KiB" in out, "the size must ride with the site or the row cannot be priced"

    CC._GFX906_AR_SITES.clear()
    CC.gfx906_ar_report("gate-empty")
    out2 = capsys.readouterr().out
    assert "no declined collectives recorded" in out2, out2
    assert "not the instrument" in out2, "an empty table must name which side was empty"


def test_site_label_is_stable_across_branches_of_one_function():
    # co_first_lineno/co_name grouping: one function must produce ONE bucket, not one per branch.
    def caller(flag):
        if flag:
            CC.gfx906_ar_census(FakeIn(144 * 1024), FakeCA(takes=False), None, lambda ws, x: False)
        else:
            CC.gfx906_ar_census(FakeIn(144 * 1024), FakeCA(takes=False), None, lambda ws, x: False)

    caller(True)
    caller(False)
    sites = {k[0] for k in CC._GFX906_AR_SITES}
    assert len(sites) == 1, f"one function split into {len(sites)} buckets: {sites}"
    assert sum(CC._GFX906_AR_SITES.values()) == 2, CC._GFX906_AR_SITES


def test_report_survives_being_called_with_nothing_at_all(capsys):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        CC.gfx906_ar_report("cold")
    out = buf.getvalue()
    assert "CENSUS NEVER REACHED" in out, out
    assert "no declined collectives recorded" in out, out
