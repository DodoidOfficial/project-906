#!/usr/bin/env python3
"""Offline CPU-only gate for VLLM_GFX906_RMSNORM_VLLMC (default ON)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROCM_PY = REPO / "vllm" / "platforms" / "rocm.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    check(ROCM_PY.exists(), f"file exists: {ROCM_PY.relative_to(REPO)}")
    src = ROCM_PY.read_text()

    check('os.environ.get("VLLM_GFX906_RMSNORM_VLLMC", "1") == "1"' in src,
          "VLLM_GFX906_RMSNORM_VLLMC defaults to '1'")
    check('rms_norm = ["vllm_c", "native"]' in src,
          "when enabled, rms_norm and fused_add_rms_norm select ['vllm_c', 'native']")
    try:
        ast.parse(src)
        check(True, "ast.parse clean: vllm/platforms/rocm.py")
    except SyntaxError as exc:
        check(False, f"ast.parse failed: {exc}")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - VLLM_GFX906_RMSNORM_VLLMC defaults ON and selects vllm_c")
    return 0


if __name__ == "__main__":
    sys.exit(main())
