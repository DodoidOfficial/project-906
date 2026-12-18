#!/usr/bin/env python3
"""Gate the M=2..16 GEMV split-K chunk rule (the narrow-N dispatch change).

Why this is a swept gate and not only a pytest case: `_gemv_m4_kchunk` decides KSPLIT for
every dense projection on the spec-decode path, it is reachable only by env, and a wrong
value does not raise -- the launcher TORCH_CHECKs and the engine dies mid-serving, or worse
it silently picks a 2.8x slower variant. Measured 2026-11-30 at rows=3, hidden 4096, in a
captured graph, interleaved A/B/A/B: `shared.gate_up` (N=512, K=4096) is 63.4 us with
kchunk=2048 and 22.9 us with kchunk=4096, and split-K never wins at M>=2 for any N tested
(128..3072). The single pass also needs no pre-zeroed accumulator and no CAS epilogue, and
it sums in one order, so it measured 1.9x closer to an fp64 reference.

Prints the project's verdict vocabulary so the runner can parse it.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, ".")

from vllm.model_executor.layers.utils import _gemv_m4_kchunk  # noqa: E402

LEGAL = (512, 1024, 2048, 4096)
fails: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {got!r} want {want!r}")
    if not ok:
        fails.append(name)


def with_env(**env):
    """Decorator: run the case with these vars set, restore them afterwards, return the case
    itself so the driver loop still has something to call. (Returning fn() made every
    decorated name None and the loop died on the last line -- caught by running it.)"""
    def deco(fn):
        def run():
            saved = {k: os.environ.get(k) for k in env}
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            try:
                fn()
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return run
    return deco


# 1. The flag OFF must reproduce the old rule exactly, or the anchor 40.99 ms is not comparable
#    (the plan tool inherits an anchor when the env dict and the probed code defaults match, and
#    a dispatch change that alters the default would make that inheritance a lie).
@with_env(VLLM_GFX906_GEMVM_KC=None, VLLM_GFX906_GEMVM_KC_NOSPLIT=None)
def _default_rule():
    for k, want in ((4096, 2048), (2048, 2048), (1024, 1024), (512, 512)):
        check(f"default kchunk for K={k}", _gemv_m4_kchunk(k), want)


# 2. ON means one pass: kchunk must equal K wherever that is legal.
@with_env(VLLM_GFX906_GEMVM_KC=None, VLLM_GFX906_GEMVM_KC_NOSPLIT="1")
def _nosplit():
    for k in (512, 1024, 2048, 4096):
        check(f"nosplit kchunk for K={k} is a single pass", _gemv_m4_kchunk(k), k)


# 3. Whatever the flags say, the kernel's contract holds: legal value, divides K. This is the
#    check that keeps a typo from becoming a crash in the middle of a served step.
@with_env(VLLM_GFX906_GEMVM_KC=None, VLLM_GFX906_GEMVM_KC_NOSPLIT="1")
def _contract_nosplit():
    for k in (512, 1024, 2048, 4096, 8192):
        kc = _gemv_m4_kchunk(k)
        check(f"K={k}: kchunk legal", kc in LEGAL, True)
        check(f"K={k}: kchunk divides K", k % kc, 0)


# 4. The explicit override wins, and is refused rather than passed on when it is illegal.
@with_env(VLLM_GFX906_GEMVM_KC="1024", VLLM_GFX906_GEMVM_KC_NOSPLIT="1")
def _override():
    check("explicit override beats nosplit", _gemv_m4_kchunk(4096), 1024)


@with_env(VLLM_GFX906_GEMVM_KC="777", VLLM_GFX906_GEMVM_KC_NOSPLIT=None)
def _bad_override():
    check("illegal override falls back to a legal value", _gemv_m4_kchunk(4096) in LEGAL, True)


@with_env(VLLM_GFX906_GEMVM_KC="not-a-number", VLLM_GFX906_GEMVM_KC_NOSPLIT=None)
def _nonnumeric_override():
    check("non-numeric override falls back", _gemv_m4_kchunk(4096) in LEGAL, True)


# 5. A chunk that does not divide K must be ignored, not forwarded.
@with_env(VLLM_GFX906_GEMVM_KC="4096", VLLM_GFX906_GEMVM_KC_NOSPLIT=None)
def _nondivisable_override():
    kc = _gemv_m4_kchunk(1024)
    check("override that does not divide K is ignored", kc, 1024)


for fn in (_default_rule, _nosplit, _contract_nosplit, _override, _bad_override,
           _nonnumeric_override, _nondivisable_override):
    fn()

if fails:
    print(f"\nGEMV KCHUNK GATE: FAIL ({len(fails)}) -- {fails}")
    sys.exit(1)
print("\nGEMV KCHUNK GATE: PASS")
