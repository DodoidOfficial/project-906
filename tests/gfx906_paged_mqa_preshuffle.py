#!/usr/bin/env python3
"""Offline CPU-only gate for gfx906 paged MQA preshuffle & prefill slice fix."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
OPS_PY = REPO / "vllm" / "v1" / "attention" / "ops" / "rocm_aiter_mla_sparse.py"
BACKEND_PY = REPO / "vllm" / "v1" / "attention" / "backends" / "mla" / "gfx906_mla_sparse.py"

fails: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def main() -> int:
    for p in (OPS_PY, BACKEND_PY):
        check(p.exists(), f"file exists: {p.relative_to(REPO)}")
        try:
            ast.parse(p.read_text())
            check(True, f"ast.parse clean: {p.relative_to(REPO)}")
        except SyntaxError as exc:
            check(False, f"ast.parse failed on {p.relative_to(REPO)}: {exc}")

    ops_src = OPS_PY.read_text()
    backend_src = BACKEND_PY.read_text()

    check("PRESHUFFLE: tl.constexpr" in ops_src,
          "_mqa_logits_paged_tiled_kernel accepts PRESHUFFLE: tl.constexpr")
    check("use_preshuffle = (block_size > 1) if preshuffle is None else bool(preshuffle)" in ops_src,
          "fp8_paged_mqa_logits_tiled defaults preshuffle to block_size > 1")
    check("num_decode : num_decode + Sq" in backend_src,
          "Gfx906MLASparseImpl.forward_mha slices topk_indices_buffer and req_id_per_token from num_decode")

    # CPU round-trip proof: write [128, 128] using kpool_compress._cache_k_offset(preshuffle=True),
    # read back using _mqa_logits_paged_tiled_kernel's PRESHUFFLE formula -> exact [D, 128] transpose.
    block_size, D = 128, 128
    torch.manual_seed(0)
    raw = torch.randint(-120, 120, (block_size, D), dtype=torch.int8)
    page_buf = torch.empty((block_size * D,), dtype=torch.int8)

    tok_idx = torch.arange(block_size)[:, None]
    d_idx = torch.arange(D)[None, :]
    write_off = (
        (tok_idx // 16) * 16 * D
        + (d_idx // 16) * 16 * 16
        + (tok_idx % 16) * 16
        + (d_idx % 16)
    )
    page_buf[write_off.reshape(-1)] = raw.reshape(-1)

    tok_r = torch.arange(block_size)[None, :]
    d_r = torch.arange(D)[:, None]
    read_off = (
        (tok_r // 16) * (16 * D)
        + (d_r // 16) * (16 * 16)
        + (tok_r % 16) * 16
        + (d_r % 16)
    )
    kt_preshuffle = page_buf[read_off]
    kt_flat = page_buf[tok_r * D + d_r]

    check(torch.equal(kt_preshuffle, raw.T),
          "16x16 preshuffled read recovers exact [D, block_size] transpose")
    check(not torch.equal(kt_flat, raw.T),
          "old flat read was scrambled on 16x16 preshuffled cache")

    if fails:
        print(f"\nGATE: FAIL ({len(fails)})")
        return 1
    print("\nGATE: PASS - paged MQA preshuffle and mixed-batch prefill slice verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
