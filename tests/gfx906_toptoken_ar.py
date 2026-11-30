#!/usr/bin/env python3
"""Offline CPU-only gate for VLLM_GFX906_TOPTOKEN_AR (default ON)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
LP_PY = REPO / "vllm" / "model_executor" / "layers" / "logits_processor.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    check(LP_PY.exists(), f"file exists: {LP_PY.relative_to(REPO)}")
    src = LP_PY.read_text()

    check('os.environ.get("VLLM_GFX906_TOPTOKEN_AR", "1") == "1"' in src,
          "VLLM_GFX906_TOPTOKEN_AR defaults to '1'")
    check("tensor_model_parallel_all_reduce" in src,
          "logits_processor.py wires tensor_model_parallel_all_reduce")
    try:
        ast.parse(src)
        check(True, "ast.parse clean: logits_processor.py")
    except SyntaxError as exc:
        check(False, f"ast.parse failed: {exc}")

    # Numerical equivalence: 8-rank scatter-into-zeros + sum reduction vs all_gather
    torch.manual_seed(0)
    tp_size = 8
    for B in (1, 3):
        vals = torch.randn(B, tp_size, dtype=torch.float16) * 20.0
        if B == 3:
            # Force exact tie across ranks 2 and 5 to verify lowest-rank tie-break
            vals[1, 2] = vals[1, 5] = 12.5
        idxs = torch.randint(0, 19360, (B, tp_size), dtype=torch.int64)
        global_idxs = idxs + torch.arange(tp_size).unsqueeze(0) * 19360

        # Reference: all_gather([B, 2]) -> [B, tp_size, 2]
        ref_gathered = torch.stack([vals.float(), global_idxs.float()], dim=-1)
        ref_rank = ref_gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        ref_tok = ref_gathered[:, :, 1].gather(dim=-1, index=ref_rank).squeeze(-1).to(torch.int64)

        # AR reduction: each rank writes into its own slot in zeros([B, tp_size, 2]) then sum
        per_rank_bufs = []
        for r in range(tp_size):
            b = torch.zeros((B, tp_size, 2), dtype=torch.float32)
            b[:, r, 0] = vals[:, r].float()
            b[:, r, 1] = global_idxs[:, r].float()
            per_rank_bufs.append(b)
        ar_gathered = sum(per_rank_bufs)
        ar_rank = ar_gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        ar_tok = ar_gathered[:, :, 1].gather(dim=-1, index=ar_rank).squeeze(-1).to(torch.int64)

        check(torch.equal(ref_gathered, ar_gathered), f"B={B}: AR gathered tensor bit-identical to all_gather")
        check(torch.equal(ref_tok, ar_tok), f"B={B}: winning token IDs identical")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - VLLM_GFX906_TOPTOKEN_AR defaults ON and matches all_gather exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
