#!/usr/bin/env python3
"""Offline CPU-only gate for the three MTP drafter optimizations:
1. VLLM_GFX906_MTP_EH_GEMV    -> eh_proj via dispatch_unquantized_gemm()
2. VLLM_GFX906_MTP_LOCAL_ARGMAX -> use_local_argmax_reduction in speculator
3. VLLM_GFX906_MTP_SHARE_TOPK   -> hf_text_config fallback for index_share_for_mtp_iteration

All three must default ON when unset (with =0 escape hatches) and be wired to the served paths.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MTP_PY = REPO / "vllm" / "models" / "glm5next" / "common" / "mtp.py"
SPEC_PY = REPO / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "speculator.py"
MTP_SPEC_PY = REPO / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "mtp" / "speculator.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    for p in (MTP_PY, SPEC_PY, MTP_SPEC_PY):
        check(p.exists(), f"file exists: {p.relative_to(REPO)}")

    mtp_src = MTP_PY.read_text()
    spec_src = SPEC_PY.read_text()
    mtp_spec_src = MTP_SPEC_PY.read_text()

    # 1. All three flags default ON ('1' when unset) with =0 escape hatches
    check('os.environ.get("VLLM_GFX906_MTP_EH_GEMV", "1") == "1"' in mtp_src,
          "VLLM_GFX906_MTP_EH_GEMV defaults to '1'")
    check('os.environ.get("VLLM_GFX906_MTP_LOCAL_ARGMAX")' in spec_src
          and "self._auto_local_argmax" in spec_src
          and 'local_argmax_env == "1"' in spec_src,
          "VLLM_GFX906_MTP_LOCAL_ARGMAX defaults ON (auto-guarded) with =0 escape hatch")
    check('os.environ.get("VLLM_GFX906_MTP_SHARE_TOPK", "1") == "1"' in mtp_spec_src,
          "VLLM_GFX906_MTP_SHARE_TOPK defaults to '1'")

    # 2. mtp.py wires eh_proj via dispatch_unquantized_gemm without renaming self.eh_proj
    check("self.eh_proj = nn.Linear(" in mtp_src,
          "self.eh_proj weight module name preserved for checkpoint loading")
    check("dispatch_unquantized_gemm()" in mtp_src,
          "dispatch_unquantized_gemm() imported and constructed in mtp.py")
    check("self._eh_gemm(None, eh_input, self.eh_proj.weight)" in mtp_src,
          "Glm5NextMultiTokenPredictorLayer.forward dispatches eh_proj through _eh_gemm")

    # 3. spec_decode/speculator.py wires local argmax
    check("self.speculative_config.use_local_argmax_reduction" in spec_src
          and "VLLM_GFX906_MTP_LOCAL_ARGMAX" in spec_src,
          "use_local_argmax_reduction ORs config flag with VLLM_GFX906_MTP_LOCAL_ARGMAX")

    # 4. spec_decode/mtp/speculator.py wires hf_text_config fallback
    check("hf_text_config" in mtp_spec_src and "index_share_for_mtp_iteration" in mtp_spec_src,
          "MTPSpeculator.load_draft_model falls back to hf_text_config when flag is set")

    # 5. AST parse sanity on all three files
    for p, src in ((MTP_PY, mtp_src), (SPEC_PY, spec_src), (MTP_SPEC_PY, mtp_spec_src)):
        try:
            ast.parse(src)
            check(True, f"ast.parse clean: {p.relative_to(REPO)}")
        except SyntaxError as exc:
            check(False, f"ast.parse failed on {p.relative_to(REPO)}: {exc}")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - all 3 MTP drafter flags default ON and are wired cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
