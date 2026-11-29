#!/usr/bin/env bash
# run_gates.sh -- run every gfx906 offline gate and report one verdict.
#
# WHY THIS EXISTS. `pytest tests/gfx906_*.py` does not work and cannot be made to
# work: several of these files are SCRIPT gates -- they execute at import and end in
# sys.exit()/raise SystemExit(), which under pytest is a SystemExit raised during
# collection, i.e. INTERNALERROR with no summary at all. The failure is silent in the
# worst way: the run looks like it happened, and every gate in the directory -- the
# green ones included -- reported nothing. That is how a suite of ~100 gates got
# replaced by an eyeballed subset.
#
# So: try pytest on each file (the right harness for the test-style gates, and it
# gives per-assertion failures), and when the measured result is "pytest could not
# run this" re-run it as a script. Classification is by OUTPUT CONTENT, never by exit
# status -- a gate that exits 0 having measured nothing is not a pass.
#
# Never run here, and listed rather than silently skipped:
#   gfx906_custom_ar_pull.py  -- mp.spawn across all 8 GPUs. It steals the resident
#                               llama-server (which is tensor-split across every
#                               device) and a wedged child outlives its parent. Run it
#                               by hand with --max-seconds and --hang-guard.
#   gfx906_pcie_bw.py          -- saturates DMA links; needs a quiet box and a bound.
set -uo pipefail

REPO=${REPO:-/home/user/vllm-gfx906-mobydick}
PY="$REPO/.venv/bin/python"
PER_GATE_TIMEOUT=${PER_GATE_TIMEOUT:-420}
EXCLUDE="gfx906_custom_ar_pull.py gfx906_pcie_bw.py"

cd "$REPO" || { echo "no repo at $REPO"; exit 2; }
[ -x "$PY" ] || { echo "no venv at $PY (source ~/vllm-native-env.sh elsewhere)"; exit 2; }

# Environment before verdicts. The venv's torch resolves RCCL symbols out of
# /usr/lib/x86_64-linux-gnu, which ~/vllm-native-env.sh is what puts on
# LD_LIBRARY_PATH. Run this without it and `import torch` fails with
# `libtorch_hip.so: undefined symbol: ncclCommResume` -- which presents as ~23 red
# gates across unrelated files, indistinguishable on screen from having broken 23
# things. Measured, not assumed: try the import, source only if it failed, and if it
# STILL fails report NOT MEASURED and refuse to produce verdicts, because an
# environment error is not a code result and a red gate nobody can act on is worse
# than no gate.
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  [ -f "$HOME/vllm-native-env.sh" ] && . "$HOME/vllm-native-env.sh"
fi
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  echo "NOT MEASURED: torch does not import here, so no gate result below would mean anything." >&2
  "$PY" -c "import torch" 2>&1 | tail -3 >&2
  echo "Fix the environment (source ~/vllm-native-env.sh) and re-run. Nothing here is a code result." >&2
  exit 3
fi

pass=0; fail=0; notrun=0
: > /tmp/run_gates.fails

if [ "$#" -gt 0 ]; then
  # Named subset, so a red gate can be re-read without paying for the whole suite.
  FILES=$(for a in "$@"; do b=$(basename "$a"); [ -f "tests/$b" ] && echo "tests/$b"; done | sort)
else
  FILES=$(ls tests/gfx906_*.py tests/test_gfx906_*.py 2>/dev/null | sort)
fi
for f in $FILES; do
  base=$(basename "$f")
  case " $EXCLUDE " in *" $base "*)
      printf '%-42s %s\n' "$base" "EXCLUDED (needs a quiet box / all 8 GPUs -- run by hand)"
      notrun=$((notrun + 1)); continue ;;
  esac

  out=$(timeout "$PER_GATE_TIMEOUT" "$PY" -m pytest "$f" --noconftest -q 2>&1)
  rc=$?
  # rc=5 is "no tests collected": the file is a script gate, which is neither a
  # failure nor a pass -- it means pytest is the wrong harness, so ask the script.
  if [ "$rc" = "5" ] || printf '%s' "$out" | grep -q "INTERNALERROR\|mainloop: caught unexpected SystemExit"; then
    # Script gate: pytest cannot collect it without aborting its own run.
    out=$(timeout "$PER_GATE_TIMEOUT" "$PY" "$f" 2>&1)
    rc=$?
    how=script
    if printf '%s' "$out" | grep -qiE "GATE: PASS|ALL CHECKS PASSED|ALL PASS\$|: PASS\$"; then
      verdict=PASS; pass=$((pass + 1))
    elif printf '%s' "$out" | grep -qiE "GATE: FAIL|FAIL \(|Traceback|Error"; then
      verdict=FAIL; fail=$((fail + 1)); printf '%s\n---\n' "$out" >> /tmp/run_gates.fails
    else
      # Ran, produced no recognisable verdict: that is NOT MEASURED, not a pass.
      verdict="NOT MEASURED (no verdict line)"; notrun=$((notrun + 1))
      printf '%s\n---\n' "$out" >> /tmp/run_gates.fails
    fi
  else
    how=pytest
    # Content, not exit status -- but match the SUMMARY line, not any line: "5 passed"
    # plus a teardown error still prints "1 error", and a run that collected nothing
    # says nothing. The old pattern matched the word "error" anywhere in the file's own
    # text, which is how a green gate got reported as not-measured.
    if printf '%s' "$out" | grep -qE "[0-9]+ (failed|error)"; then
      verdict=FAIL; fail=$((fail + 1)); printf '%s\n---\n' "$out" >> /tmp/run_gates.fails
    elif printf '%s' "$out" | grep -qE "[0-9]+ passed"; then
      verdict=PASS; pass=$((pass + 1))
    else
      verdict="NOT MEASURED (rc=$rc, no summary)"; notrun=$((notrun + 1))
      printf '%s\n---\n' "$out" >> /tmp/run_gates.fails
    fi
  fi
  n=$(printf '%s' "$out" | grep -oE "[0-9]+ passed" | tail -1)

  # A gate can be green and still not have run its own tests. Two ways that happened here:
  # a test appended BELOW the file's `if __name__ == "__main__":` runner is never executed
  # (2026-11-28: the k=0 gate printed "6 checks" while the file declared 7), and a gate
  # whose verdict line the runner does not recognise is reported NOT MEASURED, which people
  # route around. So: compare what the file DECLARES with what the gate SAYS it ran, and
  # fail on a shortfall. Gates that print no count are left alone -- inventing a number for
  # them would be the runner lying, not the gate.
  declared=$(grep -c '^def test_' "$f" 2>/dev/null || echo 0)
  ran=""
  if [ "$how" = "script" ]; then
    ran=$(printf '%s' "$out" | grep -oE '[0-9]+ [A-Za-z0-9_-]+ checks:' | head -1 | awk '{print $1}')
  else
    ran=$(printf '%s' "$out" | grep -oE '[0-9]+ passed' | tail -1 | awk '{print $1}')
  fi
  # Only ever applied to a gate that would otherwise be reported PASS. The first version
  # ran unconditionally and rewrote "1 failed, 14 passed" into "declared 15 tests, ran 14",
  # which buried a real assertion failure under a bookkeeping message -- strictly worse than
  # no guard, because the reader goes looking for a skipped test instead of a broken one.
  if [ "$verdict" = "PASS" ] && [ -n "$ran" ] && [ "$declared" -gt 0 ] 2>/dev/null && [ "$ran" -lt "$declared" ]; then
    pass=$((pass - 1))
    verdict="FAIL (declared $declared tests, ran $ran)"
    fail=$((fail + 1))
    printf 'declared=%s ran=%s file=%s\n---\n%s\n' "$declared" "$ran" "$f" "$out" \
      >> /tmp/run_gates.fails
  fi
  printf '%-42s %-14s %s %s\n' "$base" "$verdict" "($how)" "${n:-}"
done

echo
echo "gates: $pass pass, $fail fail, $notrun not-measured/excluded"
if [ "$fail" -gt 0 ]; then
  echo "FAILURES captured in /tmp/run_gates.fails -- read them; a red gate is a finding,"
  echo "not something to re-run until it goes green."
  exit 1
fi
if [ "$notrun" -gt 0 ]; then
  echo "Some gates produced no verdict. That is a hole in the evidence, not a pass:"
  echo "see /tmp/run_gates.fails."
  exit 0
fi
exit 0
