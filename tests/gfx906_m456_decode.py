"""1-GPU offline verification of M4, M5, and M6 wired into vllm._rocm_C and Python dispatch."""

import os
import torch
import vllm._rocm_C  # noqa: F401
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    _repack_w4a16_gptq_kfirst_layout,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

DEV = "cuda:0"
torch.manual_seed(42)


def test_m4():
    for M, K, N in [(3, 4096, 38720), (5, 4096, 6416), (9, 4096, 38720)]:
        x = torch.randn((M, K), dtype=torch.float16, device=DEV) * 0.1
        w = torch.randn((N, K), dtype=torch.float16, device=DEV) * 0.05
        os.environ["VLLM_GFX906_SKINNY_FP16"] = "0"
        ref = rocm_unquantized_gemm_impl(x, w)
        os.environ["VLLM_GFX906_SKINNY_FP16"] = "1"
        out = rocm_unquantized_gemm_impl(x, w)
        d = (out.float() - ref.float()).abs()
        rel = d.max().item() / max(ref.float().abs().max().item(), 1e-6)
        assert rel < 5e-3, f"M4 parity fail ({M},{K},{N}): rel={rel}"
        print(f"  [M4] ({M},{K},{N}): rel={rel:.2e} OK")


def test_m5():
    ctx_len = 4096
    blk_sz = 64
    n_pages = ctx_len // blk_sz
    H = 32
    for B, next_n in [(1, 3), (2, 3), (4, 1)]:
        M = B * next_n
        q_fp8 = (torch.randn((B, next_n, H, 128), device=DEV) * 0.5).to(torch.float8_e4m3fn)
        kv_val = (torch.randn((n_pages + 4, blk_sz, 128), device=DEV) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
        kv_sc = torch.full((n_pages + 4, blk_sz, 4), 0x3f, dtype=torch.uint8, device=DEV)
        kv_cache = torch.cat([kv_val, kv_sc], dim=-1).unsqueeze(2).contiguous()
        weights = torch.randn((M, H), dtype=torch.float32, device=DEV) * 0.2
        ctx = torch.full((B,), ctx_len, dtype=torch.int32, device=DEV)
        ctx_expanded = ctx.unsqueeze(-1).expand(-1, next_n).reshape(-1).contiguous()
        bt = torch.arange(n_pages, dtype=torch.int32, device=DEV).unsqueeze(0).expand(B, -1).contiguous()
        out_ref = torch.empty((M, ctx_len), dtype=torch.float32, device=DEV)
        out_v2 = torch.empty((M, ctx_len), dtype=torch.float32, device=DEV)
        torch.ops._rocm_C.fp8_paged_mqa_logits_gfx906(
            q_fp8.view(torch.uint8), kv_cache, weights, ctx_expanded, bt, out_ref, True
        )
        torch.ops._rocm_C.fp8_paged_mqa_logits_gfx906_v2(
            q_fp8.view(torch.uint8), kv_cache, weights, ctx_expanded, bt, out_v2, True
        )
        m = torch.isfinite(out_ref) & torch.isfinite(out_v2)
        rel = ((out_ref[m] - out_v2[m]).abs() / out_ref[m].abs().clamp(min=1e-6)).max().item()
        assert rel < 1e-4, f"M5 logits fail B={B}, next_n={next_n}: rel={rel}"

        idx_ref = torch.empty((M, 2048), dtype=torch.int32, device=DEV)
        idx_v2 = torch.empty((M, 2048), dtype=torch.int32, device=DEV)
        torch.ops._C.top_k_per_row_decode(
            out_v2, next_n, ctx, idx_ref, M, out_v2.stride(0), out_v2.stride(1), 2048
        )
        SparseIndexerTopk._per_row(out_v2, ctx, next_n, idx_v2, 2048)
        for r in range(M):
            assert idx_v2[r].unique().numel() == 2048, f"M5 topk duplicate in row {r}"
            v_ref = out_v2[r, idx_ref[r]].sort(descending=True).values
            v_v2 = out_v2[r, idx_v2[r]].sort(descending=True).values
            assert torch.equal(v_ref, v_v2), f"M5 topk values mismatch row {r}"
        print(f"  [M5 logits+topk] B={B} next_n={next_n}: logits rel={rel:.2e}, topk sorted-vals=EXACT OK")

    # Regression guard for tile_start >= max_ke early exit when max_model_len >> ctx_len
    B_ooc, next_n_ooc = 1, 3
    M_ooc = B_ooc * next_n_ooc
    ctx_ooc_len = 2048
    max_model_len_ooc = 16384
    n_pages_ooc = max_model_len_ooc // blk_sz
    q_ooc = (torch.randn((B_ooc, next_n_ooc, H, 128), device=DEV) * 0.5).to(torch.float8_e4m3fn)
    kv_val_ooc = (torch.randn((ctx_ooc_len // blk_sz + 4, blk_sz, 128), device=DEV) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    kv_sc_ooc = torch.full((ctx_ooc_len // blk_sz + 4, blk_sz, 4), 0x3f, dtype=torch.uint8, device=DEV)
    kv_cache_ooc = torch.cat([kv_val_ooc, kv_sc_ooc], dim=-1).unsqueeze(2).contiguous()
    w_ooc = torch.randn((M_ooc, H), dtype=torch.float32, device=DEV) * 0.2
    ctx_ooc = torch.full((M_ooc,), ctx_ooc_len, dtype=torch.int32, device=DEV)
    bt_ooc = torch.zeros((B_ooc, n_pages_ooc), dtype=torch.int32, device=DEV)
    bt_ooc[:, : ctx_ooc_len // blk_sz] = torch.arange(ctx_ooc_len // blk_sz, dtype=torch.int32, device=DEV)
    out_ooc_ref = torch.zeros((M_ooc, max_model_len_ooc), dtype=torch.float32, device=DEV)
    out_ooc_v2 = torch.zeros((M_ooc, max_model_len_ooc), dtype=torch.float32, device=DEV)
    torch.ops._rocm_C.fp8_paged_mqa_logits_gfx906(
        q_ooc.view(torch.uint8), kv_cache_ooc, w_ooc, ctx_ooc, bt_ooc, out_ooc_ref, True
    )
    torch.ops._rocm_C.fp8_paged_mqa_logits_gfx906_v2(
        q_ooc.view(torch.uint8), kv_cache_ooc, w_ooc, ctx_ooc, bt_ooc, out_ooc_v2, True
    )
    m_ooc = torch.isfinite(out_ooc_ref[:, :ctx_ooc_len]) & torch.isfinite(out_ooc_v2[:, :ctx_ooc_len])
    rel_ooc = (
        (out_ooc_ref[:, :ctx_ooc_len][m_ooc] - out_ooc_v2[:, :ctx_ooc_len][m_ooc]).abs()
        / out_ooc_ref[:, :ctx_ooc_len][m_ooc].abs().clamp(min=1e-6)
    ).max().item()
    assert rel_ooc < 1e-4, f"M5 OOC logits parity fail: rel={rel_ooc}"
    assert torch.all(out_ooc_v2[:, ctx_ooc_len:] == float("-inf")), "M5 OOC tail not -inf"
    print(f"  [M5 logits OOC] max_model_len={max_model_len_ooc} ctx={ctx_ooc_len}: rel={rel_ooc:.2e}, tail=-inf OK")

    # D=576 MLA sparse paged decode + LSE parity (crucial for DCP4!)
    for M in (1, 3, 5, 9):
        q = torch.randn((M, 16, 576), dtype=torch.float16, device=DEV) * 0.5
        kv_c = torch.randn((n_pages + 4, blk_sz, 576), dtype=torch.float16, device=DEV) * 0.5
        topk_idx = torch.randint(0, ctx_len, (M, 2048), dtype=torch.int32, device=DEV)
        bt = torch.arange(n_pages, dtype=torch.int32, device=DEV).unsqueeze(0).expand(M, -1).contiguous()
        scale = 576.0 ** -0.5
        o_ref, lse_ref = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(q, kv_c, topk_idx, bt, scale)
        o_v2, lse_v2 = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906_v2(q, kv_c, topk_idx, bt, scale)
        o_diff = (o_ref.float() - o_v2.float()).abs().max().item()
        lse_diff = (lse_ref.float() - lse_v2.float()).abs().max().item()
        assert o_diff < 1e-2 and lse_diff < 1e-3, f"M5 D=576 fail M={M}: o={o_diff} lse={lse_diff}"
        print(f"  [M5 mla_decode D=576] M={M}: o_diff={o_diff:.2e}, lse_diff={lse_diff:.2e} OK")


def test_m6():
    E, K, N1, K2, TOPK, GS = 288, 4096, 1024, 512, 8, 128
    w_gate = torch.randn((E, K), dtype=torch.float16, device=DEV) * 0.05
    w_gate_packed = torch.ops._rocm_C.pack_router_weight_gfx906(w_gate, 64)
    e_bias = torch.randn((E,), dtype=torch.float32, device=DEV) * 0.1

    wq1 = torch.empty(E, K // 8, N1, dtype=torch.int32, device=DEV)
    sc1 = torch.empty(E, K // GS, N1, dtype=torch.float16, device=DEV)
    wq2 = torch.empty(E, K2 // 8, K, dtype=torch.int32, device=DEV)
    sc2 = torch.empty(E, K2 // GS, K, dtype=torch.float16, device=DEV)
    for e0 in range(0, E, 48):
        n = min(48, E - e0)
        q1, s1, _ = _repack_w4a16_gptq_kfirst_layout(
            torch.randint(0, (1 << 31) - 1, (n, K // 8, N1), dtype=torch.int32, device=DEV),
            (torch.rand(n, K // GS, N1, device=DEV) * 0.05 + 0.005).half(), None, N1
        )
        wq1[e0:e0 + n], sc1[e0:e0 + n] = q1, s1
        q2, s2, _ = _repack_w4a16_gptq_kfirst_layout(
            torch.randint(0, (1 << 31) - 1, (n, K2 // 8, K), dtype=torch.int32, device=DEV),
            (torch.rand(n, K2 // GS, K, device=DEV) * 0.05 + 0.005).half(), None, K
        )
        wq2[e0:e0 + n], sc2[e0:e0 + n] = q2, s2

    empty_zp = torch.empty(0, dtype=torch.int32, device=DEV)
    empty_tw = torch.empty(0, dtype=torch.float32, device=DEV)

    for M in (1, 3):
        x = torch.randn((M, K), dtype=torch.float16, device=DEV) * 0.2
        topk_w, topk_ids = torch.ops._rocm_C.router_gemm_topk_gfx906(
            x, w_gate_packed, e_bias, TOPK, 2.5, True, None, E
        )
        w1_out = torch.empty((M * TOPK, N1), dtype=torch.float16, device=DEV)
        out_m6 = torch.empty((M, K), dtype=torch.float16, device=DEV)
        torch.ops._rocm_C.moe_gemm1_m9_gfx906(x, wq1, sc1, empty_zp, topk_ids, w1_out)
        torch.ops._rocm_C.moe_fused2_m9_res_gfx906(
            w1_out, wq2, sc2, empty_zp, topk_w, topk_ids, 10.0, 1.0, None, out_m6
        )

        # Reference using shipped moe_gptq_gemm_gfx906
        s_ids, e_ids, ntp = moe_align_block_size(topk_ids, 1, E)
        w1_ref = torch.zeros((M * TOPK, N1), dtype=torch.float16, device=DEV)
        torch.ops._rocm_C.moe_gptq_gemm_gfx906(
            x, w1_ref, wq1, sc1, empty_zp, empty_tw, s_ids, e_ids, ntp, TOPK, 1, False, 0, 0
        )
        act_ref = torch.empty((M * TOPK, K2), dtype=torch.float16, device=DEV)
        torch.ops._C.silu_and_mul_with_clamp(act_ref, w1_ref, 10.0, 1.0, 0.0)
        out_ref = torch.zeros((M, K), dtype=torch.float16, device=DEV)
        torch.ops._rocm_C.moe_gptq_gemm_gfx906(
            act_ref, out_ref, wq2, sc2, empty_zp, topk_w.view(-1), s_ids, e_ids, ntp, 1, 1, True, TOPK, 0, 10.0, 1.0, False
        )
        rel = (out_m6.float() - out_ref.float()).abs().max().item() / max(out_ref.float().abs().max().item(), 1e-6)
        assert rel < 5e-3, f"M6 fail M={M}: rel={rel}"

        # Graph capture + bit-identical replay
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            tw, tid = torch.ops._rocm_C.router_gemm_topk_gfx906(x, w_gate_packed, e_bias, TOPK, 2.5, True, None, E)
            torch.ops._rocm_C.moe_gemm1_m9_gfx906(x, wq1, sc1, empty_zp, tid, w1_out)
            torch.ops._rocm_C.moe_fused2_m9_res_gfx906(w1_out, wq2, sc2, empty_zp, tw, tid, 10.0, 1.0, None, out_m6)
        g.replay()
        r1 = out_m6.clone()
        g.replay()
        assert torch.equal(r1, out_m6), f"M6 graph replay not bit-identical M={M}"
        print(f"  [M6] M={M}: rel={rel:.2e}, graph bit-identical OK")


if __name__ == "__main__":
    test_m4()
    test_m5()
    test_m6()
    print("OFFLINE_VLLM_M456_OK")
