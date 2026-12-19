# SPDX-License-Identifier: MIT
"""Offline parity, HIP-graph, and microbenchmark test for
torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906 vs triton_sparse_mqa_fp8_fwd.
"""

from __future__ import annotations

import math
import os
import sys
import time

# Avoid tests/models/transformers shadowing site-packages transformers.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _THIS_DIR]

import torch

from vllm import _custom_ops as ops  # noqa: F401 - loads _rocm_C
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)


def make_fp8_kv(
    seq_kv: int,
    device: str = "cuda",
    seed: int = 0,
    stride_pad_bytes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic 528-byte fp8_ds_mla KV rows with power-of-two scales.

    Returns (kv_view [seq_kv, 1, 528], backing_buffer).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    assert stride_pad_bytes % 4 == 0
    row_stride = FP8_ROW_BYTES + stride_pad_bytes
    buf = torch.zeros((seq_kv, row_stride), dtype=torch.uint8, device=device)
    kv = buf[:, :FP8_ROW_BYTES].view(seq_kv, 1, FP8_ROW_BYTES)

    # Random K/V fp8 values avoiding NaN (0x7f, 0xff).
    raw = torch.randint(0, 255, (seq_kv, 512), dtype=torch.uint8, device=device, generator=gen)
    raw = torch.where((raw & 0x7F) == 0x7F, torch.zeros_like(raw), raw)
    buf[:, :512] = raw

    # Power-of-two scales in [2^-6, 2^1] for K0, K1, V0, V1.
    exps = torch.randint(-6, 2, (seq_kv, 4), dtype=torch.int32, device=device, generator=gen)
    scales = torch.pow(2.0, exps.float()).contiguous()
    buf[:, 512:528] = scales.view(torch.uint8).view(seq_kv, 16)
    return kv, buf


def make_indices(
    s_q: int,
    index_topk: int,
    seq_kv: int,
    valid_len: int,
    seed: int = 1,
    include_oob: bool = False,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randint(
        0, seq_kv, (s_q, 1, index_topk), dtype=torch.int32, device=device, generator=gen
    )
    if valid_len < index_topk:
        idx[:, :, valid_len:] = -1
    if include_oob and valid_len > 4:
        # Sprinkle -1 and >= seq_kv inside the active window.
        idx[:, 0, 1] = -1
        idx[:, 0, 3] = seq_kv + 7
    topk_len = torch.full((s_q,), valid_len, dtype=torch.int32, device=device)
    return idx, topk_len


def test_lut_e4m3fn() -> None:
    """Verify all 256 OCP E4M3FN byte values match torch conversion."""
    b = torch.arange(256, dtype=torch.uint8, device="cuda")
    ref = b.view(torch.float8_e4m3fn).to(torch.float16)

    # Check using a single-row KV where K0 has bytes 0..127 and K1 has 128..255.
    # Instead of exposing the LUT, test dot against one-hot Q vector per byte.
    kv_buf = torch.zeros((1, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    # Skip NaN bytes (127 and 255) in KV so 0 * NaN does not poison wave_sum64.
    b_safe = b.clone()
    b_safe[127] = 0
    b_safe[255] = 0
    kv_buf[0, :256] = b_safe
    scales = torch.ones((1, 4), dtype=torch.float32, device="cuda")
    kv_buf[0, 512:528] = scales.view(torch.uint8).view(16)
    kv = kv_buf.view(1, 1, FP8_ROW_BYTES)

    # Skip NaN bytes (127 and 255) for numerical comparison.
    ok_mask = (b != 127) & (b != 255)
    # Build Q = eye(256) as [256, 1, 256] fp16.
    q = torch.eye(256, dtype=torch.float16, device="cuda").unsqueeze(1)
    idx = torch.zeros((256, 1, 1), dtype=torch.int32, device="cuda")
    _, max_logits, _ = torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906(
        q, kv, idx, 1.0, None, None
    )
    got = max_logits[:, 0]
    ref_f = ref.float()
    max_err = (got[ok_mask] - ref_f[ok_mask]).abs().max().item()
    assert max_err < 1e-4, f"LUT mismatch! max_err={max_err}"
    print(f"[PASS] Full 256-entry E4M3FN->FP16 LUT match (non-NaN max_err={max_err:.3e}, kLog2E*kLogE2 roundtrip)")


def check_parity_case(
    s_q: int,
    h_q: int,
    valid_len: int,
    index_topk: int = 2048,
    seq_kv: int = 4096,
    stride_pad_bytes: int = 0,
    include_oob: bool = False,
    use_topk_len: bool = True,
    prealloc_out: bool = False,
) -> None:
    sm_scale = 1.0 / math.sqrt(256.0)
    gen = torch.Generator(device="cuda").manual_seed(42 + s_q * 7 + h_q * 13 + valid_len)
    q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda", generator=gen) * 0.5
    kv, _ = make_fp8_kv(seq_kv, seed=100 + valid_len, stride_pad_bytes=stride_pad_bytes)
    idx, topk_len = make_indices(
        s_q, index_topk, seq_kv, valid_len, seed=200 + s_q, include_oob=include_oob
    )
    tl_arg = topk_len if use_topk_len else None

    out_ref, max_ref, lse_ref = triton_sparse_mqa_fp8_fwd(
        q, kv, idx, sm_scale, None, tl_arg, None
    )
    out_pre = (
        torch.full((s_q, h_q, 256), -123.0, dtype=torch.float16, device="cuda")
        if prealloc_out
        else None
    )
    out_hip, max_hip, lse_hip = torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906(
        q, kv, idx, sm_scale, tl_arg, out_pre
    )
    if prealloc_out:
        assert out_hip.data_ptr() == out_pre.data_ptr(), "Did not write into preallocated out"

    if valid_len == 0:
        assert torch.all(out_hip == 0), "Empty row out must be 0"
        assert torch.all(torch.isinf(lse_hip) & (lse_hip > 0)), "Empty row lse must be +inf"
        assert torch.all(torch.isinf(max_hip) & (max_hip < 0)), "Empty row max must be -inf"
        return

    # Check rows with finite output.
    ref_f = out_ref.float()
    hip_f = out_hip.float()
    cos = torch.nn.functional.cosine_similarity(
        ref_f.reshape(-1, 256), hip_f.reshape(-1, 256), dim=-1
    ).min().item()
    max_abs = (ref_f - hip_f).abs().max().item()
    ref_mag = ref_f.abs().max().item()
    max_lse = (lse_ref - lse_hip).abs().max().item()
    max_ml = (max_ref - max_hip).abs().max().item()
    # Allow 1-2 FP16 ULP when synthetic large V values produce |out| > 1.
    tol_out = max(2e-3, 4e-3 * ref_mag)
    assert cos >= 0.99999, f"cos={cos} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    assert max_abs < tol_out, (
        f"max_abs={max_abs} tol={tol_out:.4g} ref_mag={ref_mag:.2f} "
        f"(s_q={s_q}, h_q={h_q}, valid={valid_len})"
    )
    assert max_lse < 5e-3, f"max_lse={max_lse} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    assert max_ml < 5e-3, f"max_ml={max_ml} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    return cos, max_abs, max_lse, max_ml, ref_mag


def test_parity() -> None:
    min_cos = 1.0
    worst_abs = 0.0
    worst_lse = 0.0
    worst_ml = 0.0
    worst_mag = 0.0
    for s_q in [1, 3, 4, 8, 12, 32]:
        for h_q in [1, 2, 4, 8, 16]:
            for valid_len in [0, 1, 7, 32, 300, 2048]:
                res = check_parity_case(s_q, h_q, valid_len)
                if res is not None:
                    c, a, l, m, mag = res
                    min_cos = min(min_cos, c)
                    worst_abs = max(worst_abs, a)
                    worst_lse = max(worst_lse, l)
                    worst_ml = max(worst_ml, m)
                    worst_mag = max(worst_mag, mag)
    # Extra edge cases: strided kv, OOB/-1, topk_length=None, preallocated out.
    check_parity_case(4, 4, 300, stride_pad_bytes=64, include_oob=True, prealloc_out=True)
    check_parity_case(3, 4, 512, stride_pad_bytes=16, use_topk_len=False, include_oob=True)
    check_parity_case(1, 4, 0, prealloc_out=True)
    print(
        f"[PASS] All parity matrix + edge cases passed "
        f"(min_cos={min_cos:.7f}, max_abs={worst_abs:.3e} at max|ref|={worst_mag:.1f}, "
        f"max_lse={worst_lse:.3e}, max_ml={worst_ml:.3e})"
    )


def test_hip_graph() -> None:
    s_q, h_q, index_topk, seq_kv = 4, 4, 2048, 4096
    sm_scale = 1.0 / math.sqrt(256.0)
    q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda") * 0.5
    kv, _ = make_fp8_kv(seq_kv, seed=777)
    idx, topk_len = make_indices(s_q, index_topk, seq_kv, 32, seed=888)
    out_buf = torch.empty((s_q, h_q, 256), dtype=torch.float16, device="cuda")

    # Warmup
    out_cap, ml_cap, lse_cap = torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906(
        q, kv, idx, sm_scale, topk_len, out_buf
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cap, ml_cap, lse_cap = torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906(
            q, kv, idx, sm_scale, topk_len, out_buf
        )

    for vlen in [32, 300, 2048, 0]:
        q_new = torch.randn_like(q) * 0.5
        idx_new, tl_new = make_indices(s_q, index_topk, seq_kv, vlen, seed=900 + vlen)
        q.copy_(q_new)
        idx.copy_(idx_new)
        topk_len.copy_(tl_new)
        g.replay()
        torch.cuda.synchronize()
        out_ref, ml_ref, lse_ref = triton_sparse_mqa_fp8_fwd(
            q, kv, idx, sm_scale, None, topk_len, None
        )
        if vlen == 0:
            assert torch.all(out_cap == 0)
            assert torch.all(torch.isinf(lse_cap) & (lse_cap > 0))
            assert torch.all(torch.isinf(ml_cap) & (ml_cap < 0))
        else:
            ref_f = out_ref.float()
            cap_f = out_cap.float()
            cos = torch.nn.functional.cosine_similarity(
                ref_f.reshape(-1, 256), cap_f.reshape(-1, 256), dim=-1
            ).min().item()
            max_abs = (ref_f - cap_f).abs().max().item()
            ref_mag = ref_f.abs().max().item()
            tol_out = max(2e-3, 4e-3 * ref_mag)
            assert cos >= 0.99999 and max_abs < tol_out, (
                f"HIP graph replay vlen={vlen}: cos={cos} max_abs={max_abs} "
                f"tol={tol_out:.4g} ref_mag={ref_mag:.2f}"
            )
    print("[PASS] HIP graph capture/replay (32 -> 300 -> 2048 -> 0) passed.")


def bench_fn(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters  # microseconds


def run_microbench() -> None:
    print("\n--- Microbenchmark: HIP vs Triton (S_kv=4096, index_topk=2048) ---")
    print(f"{'s_q':>4} {'h_q':>4} {'valid':>6} | {'HIP us':>8} {'HIP x8ms':>9} | {'Tri us':>8} {'Tri x8ms':>9} | {'Speedup':>7}")
    sm_scale = 1.0 / math.sqrt(256.0)
    kv, _ = make_fp8_kv(4096, seed=1234)
    for h_q in [4, 16]:
        for s_q in [1, 3, 4, 12]:
            for vlen in [32, 300, 2048]:
                q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda") * 0.5
                idx, tl = make_indices(s_q, 2048, 4096, vlen, seed=555 + vlen)
                out = torch.empty_like(q)
                hip_us = bench_fn(
                    lambda: torch.ops._rocm_C.sparse_mqa_fp8_decode_gfx906(
                        q, kv, idx, sm_scale, tl, out
                    )
                )
                tri_us = bench_fn(
                    lambda: triton_sparse_mqa_fp8_fwd(
                        q, kv, idx, sm_scale, None, tl, out
                    )
                )
                print(
                    f"{s_q:4d} {h_q:4d} {vlen:6d} | "
                    f"{hip_us:8.1f} {hip_us * 8 / 1000.0:9.3f} | "
                    f"{tri_us:8.1f} {tri_us * 8 / 1000.0:9.3f} | "
                    f"{tri_us / hip_us:6.2f}x"
                )


def make_fp16_kv(
    seq_kv: int,
    device: str = "cuda",
    seed: int = 0,
    stride_pad_elems: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic 512-elem fp16 [K | V] KV rows."""
    gen = torch.Generator(device=device).manual_seed(seed)
    assert stride_pad_elems % 2 == 0
    row_stride = 512 + stride_pad_elems
    buf = torch.randn((seq_kv, row_stride), dtype=torch.float16, device=device, generator=gen) * 0.5
    kv = buf[:, :512].view(seq_kv, 1, 512)
    return kv, buf


def check_parity_fp16_case(
    s_q: int,
    h_q: int,
    valid_len: int,
    index_topk: int = 2048,
    seq_kv: int = 4096,
    stride_pad_elems: int = 0,
    include_oob: bool = False,
    use_topk_len: bool = True,
    prealloc_out: bool = False,
):
    sm_scale = 1.0 / math.sqrt(256.0)
    gen = torch.Generator(device="cuda").manual_seed(142 + s_q * 7 + h_q * 13 + valid_len)
    q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda", generator=gen) * 0.5
    kv, _ = make_fp16_kv(seq_kv, seed=300 + valid_len, stride_pad_elems=stride_pad_elems)
    idx, topk_len = make_indices(
        s_q, index_topk, seq_kv, valid_len, seed=400 + s_q, include_oob=include_oob
    )
    tl_arg = topk_len if use_topk_len else None

    out_ref, max_ref, lse_ref = triton_sparse_mqa_fwd(
        q, kv, idx, sm_scale, None, tl_arg, None
    )
    out_pre = (
        torch.full((s_q, h_q, 256), -123.0, dtype=torch.float16, device="cuda")
        if prealloc_out
        else None
    )
    out_hip, max_hip, lse_hip = torch.ops._rocm_C.sparse_mqa_fp16_decode_gfx906(
        q, kv, idx, sm_scale, tl_arg, out_pre
    )
    if prealloc_out:
        assert out_hip.data_ptr() == out_pre.data_ptr(), "FP16 did not write into preallocated out"

    if valid_len == 0:
        assert torch.all(out_hip == 0), "FP16 empty row out must be 0"
        assert torch.all(torch.isinf(lse_hip) & (lse_hip > 0)), "FP16 empty row lse must be +inf"
        assert torch.all(torch.isinf(max_hip) & (max_hip < 0)), "FP16 empty row max must be -inf"
        return None

    ref_f = out_ref.float()
    hip_f = out_hip.float()
    cos = torch.nn.functional.cosine_similarity(
        ref_f.reshape(-1, 256), hip_f.reshape(-1, 256), dim=-1
    ).min().item()
    max_abs = (ref_f - hip_f).abs().max().item()
    ref_mag = ref_f.abs().max().item()
    max_lse = (lse_ref - lse_hip).abs().max().item()
    max_ml = (max_ref - max_hip).abs().max().item()
    tol_out = max(2e-3, 4e-3 * ref_mag)
    assert cos >= 0.99999, f"FP16 cos={cos} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    assert max_abs < tol_out, (
        f"FP16 max_abs={max_abs} tol={tol_out:.4g} ref_mag={ref_mag:.2f} "
        f"(s_q={s_q}, h_q={h_q}, valid={valid_len})"
    )
    assert max_lse < 5e-3, f"FP16 max_lse={max_lse} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    assert max_ml < 5e-3, f"FP16 max_ml={max_ml} (s_q={s_q}, h_q={h_q}, valid={valid_len})"
    return cos, max_abs, max_lse, max_ml, ref_mag


def test_parity_fp16() -> None:
    min_cos = 1.0
    worst_abs = 0.0
    worst_lse = 0.0
    worst_ml = 0.0
    worst_mag = 0.0
    for s_q in [1, 3, 4, 8, 12, 32]:
        for h_q in [1, 2, 4, 8, 16]:
            for valid_len in [0, 1, 7, 32, 300, 2048]:
                res = check_parity_fp16_case(s_q, h_q, valid_len)
                if res is not None:
                    c, a, l, m, mag = res
                    min_cos = min(min_cos, c)
                    worst_abs = max(worst_abs, a)
                    worst_lse = max(worst_lse, l)
                    worst_ml = max(worst_ml, m)
                    worst_mag = max(worst_mag, mag)
    check_parity_fp16_case(4, 4, 300, stride_pad_elems=32, include_oob=True, prealloc_out=True)
    check_parity_fp16_case(3, 4, 512, stride_pad_elems=8, use_topk_len=False, include_oob=True)
    check_parity_fp16_case(1, 4, 0, prealloc_out=True)
    print(
        f"[PASS] FP16 parity matrix + edge cases passed "
        f"(min_cos={min_cos:.7f}, max_abs={worst_abs:.3e} at max|ref|={worst_mag:.2f}, "
        f"max_lse={worst_lse:.3e}, max_ml={worst_ml:.3e})"
    )


def test_hip_graph_fp16() -> None:
    s_q, h_q, index_topk, seq_kv = 4, 4, 2048, 4096
    sm_scale = 1.0 / math.sqrt(256.0)
    q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda") * 0.5
    kv, _ = make_fp16_kv(seq_kv, seed=777)
    idx, topk_len = make_indices(s_q, index_topk, seq_kv, 32, seed=888)
    out_buf = torch.empty((s_q, h_q, 256), dtype=torch.float16, device="cuda")

    out_cap, ml_cap, lse_cap = torch.ops._rocm_C.sparse_mqa_fp16_decode_gfx906(
        q, kv, idx, sm_scale, topk_len, out_buf
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cap, ml_cap, lse_cap = torch.ops._rocm_C.sparse_mqa_fp16_decode_gfx906(
            q, kv, idx, sm_scale, topk_len, out_buf
        )

    for vlen in [32, 300, 2048, 0]:
        q_new = torch.randn_like(q) * 0.5
        idx_new, tl_new = make_indices(s_q, index_topk, seq_kv, vlen, seed=900 + vlen)
        q.copy_(q_new)
        idx.copy_(idx_new)
        topk_len.copy_(tl_new)
        g.replay()
        torch.cuda.synchronize()
        out_ref, ml_ref, lse_ref = triton_sparse_mqa_fwd(
            q, kv, idx, sm_scale, None, topk_len, None
        )
        if vlen == 0:
            assert torch.all(out_cap == 0)
            assert torch.all(torch.isinf(lse_cap) & (lse_cap > 0))
            assert torch.all(torch.isinf(ml_cap) & (ml_cap < 0))
        else:
            ref_f = out_ref.float()
            cap_f = out_cap.float()
            cos = torch.nn.functional.cosine_similarity(
                ref_f.reshape(-1, 256), cap_f.reshape(-1, 256), dim=-1
            ).min().item()
            max_abs = (ref_f - cap_f).abs().max().item()
            ref_mag = ref_f.abs().max().item()
            tol_out = max(2e-3, 4e-3 * ref_mag)
            assert cos >= 0.99999 and max_abs < tol_out, (
                f"FP16 HIP graph replay vlen={vlen}: cos={cos} max_abs={max_abs} "
                f"tol={tol_out:.4g} ref_mag={ref_mag:.2f}"
            )
    print("[PASS] FP16 HIP graph capture/replay (32 -> 300 -> 2048 -> 0) passed.")


def run_microbench_fp16() -> None:
    print("\n--- Microbenchmark FP16: HIP vs Triton (S_kv=4096, index_topk=2048) ---")
    print(f"{'s_q':>4} {'h_q':>4} {'valid':>6} | {'HIP us':>8} {'HIP x8ms':>9} | {'Tri us':>8} {'Tri x8ms':>9} | {'Speedup':>7}")
    sm_scale = 1.0 / math.sqrt(256.0)
    kv, _ = make_fp16_kv(4096, seed=2234)
    for h_q in [4, 16]:
        for s_q in [1, 3, 4, 12, 64]:
            for vlen in [32, 300, 2048]:
                q = torch.randn((s_q, h_q, 256), dtype=torch.float16, device="cuda") * 0.5
                idx, tl = make_indices(s_q, 2048, 4096, vlen, seed=655 + vlen)
                out = torch.empty_like(q)
                hip_us = bench_fn(
                    lambda: torch.ops._rocm_C.sparse_mqa_fp16_decode_gfx906(
                        q, kv, idx, sm_scale, tl, out
                    )
                )
                tri_us = bench_fn(
                    lambda: triton_sparse_mqa_fwd(
                        q, kv, idx, sm_scale, None, tl, out
                    )
                )
                print(
                    f"{s_q:4d} {h_q:4d} {vlen:6d} | "
                    f"{hip_us:8.1f} {hip_us * 8 / 1000.0:9.3f} | "
                    f"{tri_us:8.1f} {tri_us * 8 / 1000.0:9.3f} | "
                    f"{tri_us / hip_us:6.2f}x"
                )


def main() -> None:
    t0 = time.time()
    test_lut_e4m3fn()
    test_parity()
    test_hip_graph()
    test_parity_fp16()
    test_hip_graph_fp16()
    run_microbench()
    run_microbench_fp16()
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
