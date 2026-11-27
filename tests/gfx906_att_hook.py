# SPDX-License-Identifier: Apache-2.0
"""Offline gate for the ATT worker hook and the report joiner.

No boot, no window, no device: this proves the instrument's *lifecycle*, which is where every profiler
failure on this box has actually happened -- arming that silently measured nothing, warnings that reprint
per step, denominators that were invented, and parsers that quietly stopped matching.

Run: .venv/bin/python -m pytest tests/gfx906_att_hook.py -q --noconftest
"""
from __future__ import annotations

import ast
import importlib.util
import io
import os
import subprocess
import sys
import contextlib
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD = os.path.join(ROOT, "vllm", "gfx906_att.py")
REPORT = os.path.join(ROOT, "tools", "gfx906_fence", "att", "att_report.py")

_spec = importlib.util.spec_from_file_location("gfx906_att_gate", MOD)


def load(env: dict[str, str]):
    for k in [k for k in os.environ if k.startswith("VLLM_GFX906_ATT")]:
        del os.environ[k]
    os.environ.update(env)
    mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod)
    return mod


class StubLib:
    """Stands in for the preloaded collector: records calls, never touches a device."""

    def __init__(self, begin_rc=0, end_rc=0):
        self.calls = []
        self._begin_rc = begin_rc
        self._end_rc = end_rc

    def att_init(self, se_mask, target_cu, sentinel, buffer_mb):
        self.calls.append(("init", se_mask, target_cu, sentinel, buffer_mb))
        return 0

    def att_begin(self, qidx):
        self.calls.append(("begin", qidx))
        return self._begin_rc

    def att_end(self, tag):
        self.calls.append(("end", tag))
        return self._end_rc

    def note_step(self):
        self.calls.append(("step",))


def armed_module(env, stub):
    mod = load(env)
    mod.gfx906_att_step()          # triggers lazy init
    mod._LIB = stub                # pretend the shim is preloaded
    mod._ENABLED = True
    mod._GAVE_UP = False
    mod._INIT_DONE = True
    return mod


def test_disabled_is_completely_silent():
    mod = load({})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(5):
            mod.gfx906_att_step()
    assert buf.getvalue() == "", f"disabled hook must print nothing, got {buf.getvalue()!r}"
    assert mod.gfx906_att_state()["enabled"] is False


def test_enabled_without_shim_says_inert_exactly_once():
    mod = load({"VLLM_GFX906_ATT": "1"})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(200):
            mod.gfx906_att_step()
    lines = [ln for ln in buf.getvalue().splitlines() if ln]
    text = "\n".join(lines)
    assert "INERT" in text, "an enabled hook with no shim must announce that nothing is measured"
    assert "LD_PRELOAD" in text, "and name the usual cause: LD_PRELOAD replaced instead of appended"
    assert len(lines) <= 2, f"warning must print once, not per step; got {len(lines)} lines"
    assert mod.gfx906_att_state()["gave_up"] is True, (
        "gave_up must propagate: an assignment without a matching `global` statement leaves the flag "
        "False and turns a one-line warning into per-step spam across eight ranks")


def test_arm_refusal_is_reported_and_stops_retrying():
    mod = armed_module({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_START": "2"},
                       StubLib(begin_rc=-5))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(10):
            mod.gfx906_att_step()
    text = buf.getvalue()
    assert "att_begin refused" in text and "instrument failure" in text, text
    assert mod.gfx906_att_state()["gave_up"] is True
    stub = mod._LIB
    assert sum(1 for c in stub.calls if c[0] == "begin") == 1, "refused arm must not be retried per step"


def test_span_brackets_exactly_the_configured_number_of_steps():
    steps_env = {"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_START": "3", "VLLM_GFX906_ATT_STEPS": "4"}
    stub = StubLib()
    mod = armed_module(steps_env, stub)
    buf = io.StringIO()
    for _ in range(12):
        before = len(stub.calls)
        with contextlib.redirect_stdout(buf):
            mod.gfx906_att_step()
        if len(stub.calls) == before:
            # The hook neither armed nor closed: an executed step that ran inside (or after) the span.
            stub.note_step()
    # Expected shape: init, begin at the top of step 3, three more executed steps, end at the top of
    # step 7 -- i.e. exactly VLLM_GFX906_ATT_STEPS=4 executed steps inside the bracket, no more, no less.
    kinds = [c[0] for c in stub.calls]
    # START=3 means steps 1-2 run untraced; the bracket then covers exactly 4 executed steps (3..6) and
    # closes at the top of step 7. Asserting the whole shape catches an off-by-one that would silently
    # trace 3 or 5 steps and mis-scale every per-step number downstream.
    assert kinds[:2] == ["step", "step"], f"steps before START must not arm anything: {kinds}"
    assert kinds[2:8] == ["init", "begin", "step", "step", "step", "end"], f"span shape wrong: {kinds}"
    out = buf.getvalue()
    assert "steps_traced=4" in out, "the report divides by this; without it per-step cost is unquotable"
    assert "first_step=3 last_step=6" in out, out


def test_att_init_argument_order_is_se_mask_first_not_qidx():
    # Passing (qidx, se_mask, target_cu, ...) sets se_mask=0, which yields ZERO wave records from real
    # work while every return code says success. The order is a measured trap, so it is asserted here.
    stub = StubLib()
    mod = armed_module({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_SE_MASK": "0x1f",
                        "VLLM_GFX906_ATT_TARGET_CU": "3", "VLLM_GFX906_ATT_BUFFER_MB": "8",
                        "VLLM_GFX906_ATT_START": "1"}, stub)
    with contextlib.redirect_stdout(io.StringIO()):
        mod.gfx906_att_step()
    init = [c for c in stub.calls if c[0] == "init"]
    assert len(init) == 1, stub.calls
    assert init[0] == ("init", 0x1F, 3, -1, 8), init[0]


def test_hook_never_synchronizes_the_device():
    """A sync inside the step loop would pace the very thing being measured. AST, not substring: the
    module's own docstring contains the word 'synchronize', which a text grep reads as a violation."""
    tree = ast.parse(open(MOD).read())
    bad = [n.lineno for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and n.func.attr in ("synchronize", "cudaDeviceSynchronize", "hipDeviceSynchronize")]
    assert not bad, f"device syncs found at lines {bad}"


def _report(log: str) -> str:
    proc = subprocess.run([sys.executable, REPORT, log], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def _rec(pid, dur, entry):
    return f"[att pid={pid}] RECORD se=0 cu=4 simd=2 wave=1 begin=1 end={dur} dur={dur} entry={entry}\n"


def test_report_refuses_per_step_without_a_span(tmp_path):
    log = tmp_path / "w.log"
    log.write_text(_rec(111, 1000, "0xaaa") * 3)
    out = _report(str(log))
    assert "span UNKNOWN" in out, out
    assert "suppressed" in out, "per-step columns must be refused, never divided by a guessed count"


def test_report_divides_by_the_span_when_it_exists(tmp_path):
    log = tmp_path / "w.log"
    log.write_text(_rec(111, 1000, "0xaaa") * 4 +
                   "[att-hook] pid=111 SPAN CLOSED rc=0 steps_traced=4 first_step=20 last_step=23\n")
    proc = subprocess.run([sys.executable, REPORT, str(log), "--ghz", "1.0"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert "span=4 steps" in out, out
    # 4 records x 1000 ticks over 4 steps = 1000 ticks/step; at 1 GHz that is exactly 1.0 us. Match the
    # whole row: slicing a fixed window out of the header once passed on the wrong columns entirely.
    assert re.search(r"\n\s*0xaaa\s+4\s+1000\s+0\.004\s+1\.0\s+100\.0%", out), out


def test_report_announces_the_clock_assumption_and_empty_result(tmp_path):
    log = tmp_path / "empty.log"
    log.write_text("")
    proc = subprocess.run([sys.executable, REPORT, str(log)], capture_output=True, text=True, timeout=120)
    assert "GHz" in proc.stdout, "durations are gfx ticks: the clock must be stated with any number"
    assert "NO RECORDS" in proc.stdout, "an empty log is an instrument failure, not a fast step"
    assert proc.returncode == 1, f"empty result must fail loudly, got rc={proc.returncode}"


def test_prefill_trigger_arms_on_a_big_step_only():
    """A census of a 40 s prefill cannot come from a decode trigger, and vice versa: the two regimes have
    different floors (decode ~10x off bytes, prefill ~3x off fp16 peak). The prefill trigger selects a
    chunked-prefill step by scheduled-token count, which is robust to how many warmup steps a given
    compile config happens to run."""
    stub = StubLib()
    mod = armed_module({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_TRIGGER": "prefill",
                        "VLLM_GFX906_ATT_MIN_TOKENS": "1024", "VLLM_GFX906_ATT_MIN_STEPS": "3",
                        "VLLM_GFX906_ATT_STEPS": "2"}, stub)
    buf = io.StringIO()
    seq = [1, 1, 1, 2, 3, 4096, 4096, 1]
    with contextlib.redirect_stdout(buf):
        for tk in seq:
            mod.gfx906_att_step(tk)
    kinds = [c[0] for c in stub.calls]
    assert kinds.count("begin") == 1, kinds
    assert "prefill trigger tokens=4096>=1024" in buf.getvalue(), buf.getvalue()
    # armed at the 6th step (index 6), closed after 2 traced steps -> end on the 8th call
    assert kinds.index("begin") == 1 and kinds[-1] == "end", kinds


def test_prefill_trigger_does_not_fire_on_decode_only_traffic():
    stub = StubLib()
    mod = armed_module({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_TRIGGER": "prefill",
                        "VLLM_GFX906_ATT_MIN_TOKENS": "1024", "VLLM_GFX906_ATT_MIN_STEPS": "3"}, stub)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(50):
            mod.gfx906_att_step(3)          # decode-sized steps with MTP rows
    # Nothing at all: no init (the collector is only armed once a trigger fires) and no begin/end.
    assert stub.calls == [], (
        f"prefill trigger armed on decode-sized steps: {stub.calls}. A decode census labelled prefill is "
        "worse than no measurement.")


def test_only_the_selected_ranks_are_traced(monkeypatch):
    """All eight ranks run identical captured graphs, so eight copies of the census buys nothing and is
    paid for in pinned host pages. VLLM_GFX906_ATT_RANKS picks who traces; the others must say so ONCE
    and stay out of the way -- not print per step, and not silently produce nothing."""
    mod = load({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_RANKS": "0,1",
                "VLLM_GFX906_ATT_START": "1", "VLLM_GFX906_ATT_ASSUME_RANK": "5"})
    stub = StubLib()
    mod.gfx906_att_step()
    mod._LIB, mod._ENABLED, mod._GAVE_UP, mod._INIT_DONE = stub, True, False, True
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(30):
            mod.gfx906_att_step()
    text = buf.getvalue()
    assert stub.calls == [], f"rank 5 traced although RANKS=0,1: {stub.calls}"
    lines = [ln for ln in text.splitlines() if ln]
    assert len(lines) == 1, f"skip notice must print once, not per step; got {len(lines)} lines"
    assert "produces NO kernel timings by request" in text, text


def test_selected_rank_does_trace(monkeypatch):
    mod = load({"VLLM_GFX906_ATT": "1", "VLLM_GFX906_ATT_RANKS": "5",
                "VLLM_GFX906_ATT_START": "1", "VLLM_GFX906_ATT_ASSUME_RANK": "5",
                "VLLM_GFX906_ATT_STEPS": "1"})
    stub = StubLib()
    mod.gfx906_att_step()
    mod._LIB, mod._ENABLED, mod._GAVE_UP, mod._INIT_DONE = stub, True, False, True
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(4):
            mod.gfx906_att_step()
    kinds = [c[0] for c in stub.calls]
    assert "begin" in kinds and "end" in kinds, f"selected rank produced nothing: {kinds}"
