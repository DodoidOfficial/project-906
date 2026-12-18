#!/usr/bin/env python3
"""Gate for tools/gfx906_fence/run_gates.sh: the runner must report what actually happened, in any mode.

The runner is the one piece of machinery that decides whether every other gate counts, so it gets the same
treatment it hands out: verdicts are checked by CONTENT, and the modes that exist to save time must not
change what is reported.

Three properties, each of which has already been violated here:

1. **A gate whose verdict line the runner does not recognise is NOT MEASURED, and is NAMED as such.**
   `gfx906_symbolize_trace.py` printed "PASS: ..." rather than a runner-vocabulary verdict and sat at
   NOT MEASURED through two full sweeps, because the summary said "3 not-measured/excluded" and there are
   two known exclusions. Silence in a count is not information.
2. **`--parallel N` reports the same verdicts as a serial run.** Speed obtained by changing what is
   reported is not speed, it is a different (worse) instrument.
3. **`--cached` skips only while the code fingerprint is unchanged, and never caches a failure or a
   NOT MEASURED.** A cache that guesses which gate a file affects is how a suite starts lying.

Runs against a throwaway fake repo (the runner honours `$REPO`), so the real suite is not re-run to test
the tool that runs it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REAL = Path(__file__).resolve().parent.parent
RUNNER = REAL / "tools" / "gfx906_fence" / "run_gates.sh"
PY = sys.executable

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def make_fake_repo(root: Path) -> Path:
    """A repo-shaped directory with four gates: pytest-pass, script-pass, script-silent, script-fail."""
    repo = root / "repo"
    (repo / "tests").mkdir(parents=True)
    # No fake interpreter lives here: a venv finds its site-packages from where its interpreter sits, so
    # a symlinked .venv/bin/python would import nothing and every verdict would mean nothing. The runner
    # takes GATE_PY instead.
    (repo / ".venv" / "bin").mkdir(parents=True)

    (repo / "tests" / "gfx906_alpha_ok.py").write_text(
        "def test_ok():\n    assert True\n\n\ndef test_also_ok():\n    assert 1 + 1 == 2\n")
    (repo / "tests" / "gfx906_beta_script_pass.py").write_text(
        "import sys\nprint('  PASS  something')\nprint('GATE: PASS - scripted verdict line')\nsys.exit(0)\n")
    # The trap: exits 0, ran fine, and says nothing the runner can read. Must NOT become a pass.
    (repo / "tests" / "gfx906_gamma_silent.py").write_text(
        "print('did some work, declared no verdict')\nraise SystemExit(0)\n")
    (repo / "tests" / "gfx906_delta_fail.py").write_text(
        "print('GATE: FAIL (1 checks)')\nprint('  - the thing that is broken')\nraise SystemExit(1)\n")
    # Named like one of the runner's two real GPU-heavy exclusions. It must be skipped BY NAME
    # and counted separately: if it ever runs, the pass count moves and the exclusion checks
    # below fail. That is the point -- the real two take all 8 GPUs and would steal a serving
    # model, and they used to be folded into the same count as gates that produced no verdict,
    # which is where a silent gate hides.
    (repo / "tests" / "gfx906_pcie_bw.py").write_text(
        "print('GATE: PASS - must never run inside this gate')\nraise SystemExit(0)\n")

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=g@g", "-c", "user.name=g", "add", "-A"],
                   cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=g@g", "-c", "user.name=g", "commit", "-q",
                    "-m", "fake gate repo"], cwd=repo, check=True)
    return repo


def run_runner(repo: Path, *args: str, cache: Path, resdir: Path | None = None) -> dict:
    root = cache.parent          # the throwaway tree; every shared path lives under it
    env = dict(os.environ, REPO=str(repo), GATES_CACHE=str(cache), GATE_PY=PY,
               GATE_TIMES_FILE=str(root / 'times'), GATE_FAIL_FILE=str(root / 'fails'))
    if resdir is not None:
        env["GATE_RES_DIR"] = str(resdir)   # the inheritance path that caused the nesting bug
    r = subprocess.run(["bash", str(RUNNER), *args], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr
    verdicts: dict[str, str] = {}
    for line in out.splitlines():
        m = re.match(r"^(\S+\.py)\s+(.*?)\s+\((pytest|script)\)", line)
        if m:
            verdicts[m.group(1)] = m.group(2).strip()
    summary = {"rc": r.returncode, "verdicts": verdicts, "out": out}
    m = re.search(r"gates: (\d+) pass \((\d+) measured now, (\d+) inherited[^)]*\), "
                  r"(\d+) fail, (\d+) produced no verdict, (\d+) excluded by design", out)
    if m:
        summary.update(pass_=int(m.group(2)), fail=int(m.group(4)),
                       notrun=int(m.group(5)), excl=int(m.group(6)), cached=int(m.group(3)))
        check(int(m.group(1)) == int(m.group(2)) + int(m.group(3)),
              "the summary's pass total equals measured-now plus inherited, never one or the other")
    return summary


def main() -> int:
    if not RUNNER.exists():
        print(f"SKIP: no runner at {RUNNER}")
        return 0
    root = Path(tempfile.mkdtemp(prefix="gfx906_gates_runner_"))
    try:
        repo = make_fake_repo(root)
        cache = root / "gates-cache.json"

        # Exactly one serial sweep: it is the baseline the parallel verdicts are compared against.
        # Everything after it exercises repeat behaviour, so it runs in parallel mode and this gate
        # stops being the slowest thing in the suite (104s of a 148s sweep, once).
        serial = run_runner(repo, cache=cache)
        check("pass_" in serial, f"runner produced a summary (rc={serial['rc']})")
        v = serial.get("verdicts", {})
        check(v.get("gfx906_alpha_ok.py", "").startswith("PASS"),
              f"pytest gate passes: {v.get('gfx906_alpha_ok.py')!r}")
        check(v.get("gfx906_beta_script_pass.py", "").startswith("PASS"),
              f"script gate passes on its verdict LINE: {v.get('gfx906_beta_script_pass.py')!r}")
        check(v.get("gfx906_gamma_silent.py", "").startswith("NOT MEASURED"),
              f"a script that exits 0 and declares nothing is NOT a pass: {v.get('gfx906_gamma_silent.py')!r}")
        check(v.get("gfx906_delta_fail.py", "").startswith("FAIL"),
              f"a failing gate fails: {v.get('gfx906_delta_fail.py')!r}")
        check(serial.get("notrun") == 1 and serial.get("fail") == 1 and serial.get("pass_") == 2,
              f"counts match the four gates it runs (a fifth is excluded): "
              f"{serial.get('pass_')} pass / {serial.get('fail')} fail / "
              f"{serial.get('notrun')} no-verdict / {serial.get('excl')} excluded")
        # The honesty fix: a gate with no verdict must be named, not folded into a count.
        # An exclusion is a decision, not a defect: it must be NAMED, counted separately, and
        # never run (the two real ones take all 8 GPUs and would steal a serving model).
        check(serial.get("excl") == 1,
              f"the GPU-heavy gate is counted as an exclusion, not as a no-verdict gate "
              f"(excl={serial.get('excl')}, notrun={serial.get('notrun')})")
        # Both name-checks read THE LINE, not the log. `out.split(prefix)[-1]` returns the whole
        # output when the prefix is absent, so the check below passed for months on a runner that
        # printed nothing: the old fail branch exited before the names, and this repo's fixture
        # always has a red gate. A membership test that is satisfied by absence is not a test.
        def named(out: str, prefix: str) -> str:
            return next((ln for ln in out.splitlines() if ln.startswith(prefix)), "")

        nv = named(serial["out"], "no verdict from:")
        ex = named(serial["out"], "excluded by design:")
        check(nv != "",
              "a sweep that had a no-verdict gate PRINTS the names even beside a red gate "
              "(the old runner exited on failure first, so this line never existed)")
        check("gfx906_gamma_silent.py" in nv,
              f"the gate that gave no verdict is NAMED on that line: {nv!r}")
        check(ex != "" and "gfx906_pcie_bw.py" in ex,
              f"the exclusion is named on its own line, not folded into a count: {ex!r}")
        check("gfx906_pcie_bw.py" not in nv,
              "an excluded gate is never also reported as producing no verdict")

        par = run_runner(repo, "--parallel", "4", cache=cache)
        check(par.get("verdicts", {}) == v,
              f"--parallel 4 reports IDENTICAL verdicts to serial "
              f"(diff: {sorted(set(par.get('verdicts', {}).items()) ^ set(v.items()))})")
        check(par["out"].count("gfx906_alpha_ok.py") == 1,
              "parallel children do not double-print: each gate appears once in the log")
        check(par.get("fail") == 1 and par.get("notrun") == 1 and par.get("pass_") == 2,
              f"parallel counts match serial: {par.get('pass_')} pass / {par.get('fail')} fail / "
              f"{par.get('notrun')} not-measured")

        cached = run_runner(repo, "--cached", "--parallel", "4", cache=cache)
        check(cached.get("cached") == 2,
              f"--cached skips exactly the two PASSED gates: cached={cached.get('cached')}")
        check(cached.get("fail") == 1 and cached.get("notrun") == 1,
              "a FAIL and a NOT MEASURED are never served from cache")
        check(cache.exists() and len(json.loads(cache.read_text())) == 2,
              "cache stores PASS results only")

        # Any code change at all invalidates every skip: the cache does not guess dependencies.
        (repo / "vllm_thing.py").write_text("X = 1\n")
        after = run_runner(repo, "--cached", "--parallel", "4", cache=cache)
        check(after.get("cached") == 0,
              f"adding one untracked code file invalidates every skip: cached={after.get('cached')}")
        # The nesting hazard, made explicit. tests/gfx906_gate_runner.py is a gate that RUNS this
        # runner, and a nested sweep inherits GATE_RES_DIR through xargs -- so when the inner runner
        # `rm -rf`'d what it thought was its own result directory, it deleted the OUTER sweep's, and 18
        # gates of a real parallel sweep came back "no result file" while every verdict still printed.
        sentinel = root / "outer_res"
        sentinel.mkdir()
        (sentinel / "gfx906_other.py.res").write_text("x|PASS|pytest|3 passed|1.0\n")
        nested = run_runner(repo, "--parallel", "2", cache=cache, resdir=sentinel)
        # rc=1 is correct here: the fake repo contains a gate that fails on purpose. What matters is
        # that the nested sweep reached and reported every gate rather than dying on the way.
        check(len(nested.get("verdicts", {})) == 4,
              f"a nested sweep reaches all four gates (got {sorted(nested.get('verdicts', {}))})")
        check((sentinel / "gfx906_other.py.res").exists(),
              "a nested sweep does not delete the result directory it inherited")
        check(nested.get("verdicts", {}).get("gfx906_alpha_ok.py", "").startswith("PASS"),
              "a nested sweep still reports its own gates normally")

        # Child isolation: a --one child puts its failure detail in its own directory and leaves the
        # shared capture alone, so a parallel failure is never eaten by another gate's truncation.
        child = root / "child_res"
        child.mkdir()
        run_runner(repo, "--one", "tests/gfx906_delta_fail.py", cache=cache, resdir=child)
        det = child / "gfx906_delta_fail.py.fail"
        check(det.exists() and "thing that is broken" in det.read_text(),
              "a parallel child writes its failure detail into its own directory")

        (repo / "notes_only.md").write_text("# prose\n")
        prose = run_runner(repo, "--cached", "--parallel", "4", cache=cache)
        check(prose.get("cached") == 2,
              f"editing prose keeps the skips: cached={prose.get('cached')}")

        # COMMIT-level behaviour, which is the whole point of the mode and was broken in the first version:
        # the fingerprint hashed HEAD, so committing a prose edit invalidated every skip -- the case the mode
        # exists for. Code identity must be blob ids, so a prose commit keeps its skips and a code commit
        # loses them.
        def commit(msg: str) -> None:
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(["git", "-c", "user.email=g@g", "-c", "user.name=g", "commit", "-q",
                            "-m", msg], cwd=repo, check=True)

        (repo / "committed_note.md").write_text("# a prose commit\n")
        commit("docs: prose only")
        after_prose = run_runner(repo, "--cached", "--parallel", "4", cache=cache)
        check(after_prose.get("cached") == 2,
              f"a PROSE commit keeps the skips (HEAD is not the fingerprint): cached={after_prose.get('cached')}")

        (repo / "module_code.py").write_text("ANSWER = 42\n")
        commit("feat: a code change")
        after_code = run_runner(repo, "--cached", "--parallel", "4", cache=cache)
        check(after_code.get("cached") == 0,
              f"a CODE commit invalidates every skip: cached={after_code.get('cached')}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print()
    if fails:
        print(f"GATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE: PASS - runner reports content, parallel matches serial, cache cannot outlive a code change")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
