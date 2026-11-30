#!/usr/bin/env python3
"""Offline CPU+GPU gate for VLLM_GFX906_KPOOL_GATE_GEMV (default ON)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
ATTN_PY = REPO / "vllm" / "models" / "glm5next" / "common" / "attention.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    check(ATTN_PY.exists(), f"file exists: {ATTN_PY.relative_to(REPO)}")
    src = ATTN_PY.read_text()

    check('os.environ.get("VLLM_GFX906_KPOOL_GATE_GEMV", "1") == "1"' in src,
          "VLLM_GFX906_KPOOL_GATE_GEMV defaults to '1'")
    check("dispatch_unquantized_gemm" in src and "_kpool_gate_gemm" in src,
          "attention.py wires dispatch_unquantized_gemm to _kpool_gate_gemm")
    try:
        ast.parse(src)
        check(True, "ast.parse clean: vllm/models/glm5next/common/attention.py")
    except SyntaxError as exc:
        check(False, f"ast.parse failed: {exc}")

    if not torch.cuda.is_available():
        check(False, "CUDA device required for numerical verification")
        return 1

    sys.path.insert(0, str(REPO))
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    gemm = dispatch_unquantized_gemm()
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    w_bf16 = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    w_fp16 = w_bf16.to(torch.float16).contiguous()
    for M in (1, 3):
        x = torch.randn(M, 4096, device="cuda", dtype=torch.float16)
        ref = F.linear(x.to(torch.bfloat16), w_bf16)
        opt = gemm(None, x, w_fp16).to(torch.bfloat16)
        err = (ref - opt).abs().max().item()
        check(err < 2e-2, f"M={M}: fp16 GEMV + bf16 cast matches bf16 F.linear (max_err={err:.4e} < 2e-2)")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - VLLM_GFX906_KPOOL_GATE_GEMV defaults ON and matches bf16 F.linear")
    return 0


if __name__ == "__main__":
    sys.exit(main())
