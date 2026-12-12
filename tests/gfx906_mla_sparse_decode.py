#!/usr/bin/env python3
"""Offline gate + HIP-graph benchmark for mla_sparse_paged_decode_gfx906."""

import sys
import torch
import vllm._rocm_C  # noqa: F401
from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd
from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
    _cu_count,
    sparse_attn_kv_splits,
)


def ref_dense_fp32(q, kv_cache, topk_indices, block_table, scale):
    B, H, D = q.shape
    page_size = kv_cache.shape[1]
    out = torch.zeros((B, H, 512), dtype=torch.float32, device=q.device)
    lse = torch.full((B, H), float("-inf"), dtype=torch.float32, device=q.device)
    for b in range(B):
        idx = topk_indices[b]
        valid = idx >= 0
        if not valid.any():
            continue
        v_idx = idx[valid]
        page_id = v_idx // page_size
        page_off = v_idx % page_size
        phys_blk = block_table[b, page_id]
        k = kv_cache[phys_blk, page_off].float()  # [K, 576]
        v = k[:, :512]
        scores = torch.matmul(q[b].float(), k.t()) * scale  # [H, K]
        m = scores.max(dim=-1, keepdim=True).values
        exps = torch.exp(scores - m)
        s = exps.sum(dim=-1, keepdim=True)
        probs = exps / s
        out[b] = torch.matmul(probs, v)
        lse[b] = (m + torch.log(s)).squeeze(-1)
    return out, lse


def make_inputs(B, H, topk, valid_k, D=576, page_size=128, extra_stride=64, empty_last=False, seed=42):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    max_seq_len = max(valid_k + 64, 256)
    pages_per_req = (max_seq_len + page_size - 1) // page_size
    num_blocks = B * pages_per_req + 8

    # Allocate kv_cache with extra_stride on dim 1 to test non-packed block stride
    raw = torch.randn((num_blocks, page_size + extra_stride, D), dtype=torch.float16, device="cuda", generator=gen) * 0.25
    kv_cache = raw[:, :page_size, :]

    q = torch.randn((B, H, D), dtype=torch.float16, device="cuda", generator=gen) * 0.25
    perm_blocks = torch.randperm(num_blocks, dtype=torch.int32, device="cuda", generator=gen)
    block_table = perm_blocks[: B * pages_per_req].view(B, pages_per_req).contiguous()

    topk_indices = torch.full((B, topk), -1, dtype=torch.int32, device="cuda")
    for b in range(B):
        if empty_last and b == B - 1:
            continue
        avail = pages_per_req * page_size
        vk = min(valid_k, avail)
        chosen = torch.randperm(avail, dtype=torch.int32, device="cuda", generator=gen)[:vk]
        topk_indices[b, :vk] = chosen
    return q, kv_cache, topk_indices, block_table


def check_correctness():
    failures = 0
    configs = [
        (1, 8, 2048, 1024, False),
        (1, 16, 2176, 2051, False),
        (2, 8, 2176, 512, False),
        (3, 16, 2176, 2051, False),
        (4, 16, 2176, 1500, True),  # multi-req + empty all--1 row
    ]
    for D in (576, 512):
        scale = 1.0 / (float(D) ** 0.5)
        for B, H, topk, valid_k, empty_last in configs:
            q, kv_cache, topk_indices, block_table = make_inputs(
                B, H, topk, valid_k, D=D, page_size=128, extra_stride=64, empty_last=empty_last
            )
            out_hip, lse_hip = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
                q, kv_cache, topk_indices, block_table, scale
            )
            out_ref, lse_ref = ref_dense_fp32(q, kv_cache, topk_indices, block_table, scale)
            out_hip_f = out_hip.float()

            max_abs = (out_hip_f - out_ref).abs().max().item()
            denom = out_ref.norm().item()
            rel_l2 = (out_hip_f - out_ref).norm().item() / max(denom, 1e-6)

            # Check lse on non-empty rows
            lse_diff = 0.0
            for b in range(B):
                if empty_last and b == B - 1:
                    assert (out_hip_f[b] == 0).all(), "empty row out not zero"
                    assert torch.isneginf(lse_hip[b]).all(), "empty row lse not -inf"
                else:
                    lse_diff = max(lse_diff, (lse_hip[b] - lse_ref[b]).abs().max().item())

            ok = (max_abs < 5e-3) and (rel_l2 < 1e-3) and (lse_diff < 5e-3)
            status = "PASS" if ok else "FAIL"
            print(
                f"[acc] D={D} B={B} H={H} topk={topk} valid={valid_k} empty_last={empty_last}: "
                f"max_abs={max_abs:.6f} rel_L2={rel_l2:.6f} lse_diff={lse_diff:.6f} -> {status}"
            )
            if not ok:
                failures += 1

    # DCP=4 25%-density accuracy check (interleave=64, keeping (idx // 64) % 4 == 0)
    scale = 1.0 / (512.0 ** 0.5)
    for B in (1, 3):
        q, kv_cache, topk_indices, block_table = make_inputs(
            B, 16, 2176, 2051, D=512, page_size=128, extra_stride=64, empty_last=False, seed=200 + B
        )
        dcp_mask = (topk_indices >= 0) & (((topk_indices // 64) % 4) == 0)
        topk_dcp = torch.where(dcp_mask, topk_indices, torch.full_like(topk_indices, -1))
        out_hip, lse_hip = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
            q, kv_cache, topk_dcp, block_table, scale
        )
        out_ref, lse_ref = ref_dense_fp32(q, kv_cache, topk_dcp, block_table, scale)
        out_hip_f = out_hip.float()
        max_abs = (out_hip_f - out_ref).abs().max().item()
        rel_l2 = (out_hip_f - out_ref).norm().item() / max(out_ref.norm().item(), 1e-6)
        lse_diff = (lse_hip - lse_ref).abs().max().item()
        ok = (max_abs < 5e-3) and (rel_l2 < 1e-3) and (lse_diff < 5e-3)
        status = "PASS" if ok else "FAIL"
        print(
            f"[acc] D=512 DCP4-25% B={B} H=16 topk=2176: "
            f"max_abs={max_abs:.6f} rel_L2={rel_l2:.6f} lse_diff={lse_diff:.6f} -> {status}"
        )
        if not ok:
            failures += 1
    return failures


def check_hip_graph_and_bench():
    H = 16
    TOPK = 2176
    VALID_K = 2051
    failures = 0

    for D in (576, 512):
        scale = 1.0 / (float(D) ** 0.5)
        times_hip = {}
        times_ref = {}
        for B in (1, 3):
            q, kv_cache, topk_indices, block_table = make_inputs(
                B, H, TOPK, VALID_K, D=D, page_size=128, extra_stride=0, empty_last=False, seed=100 + B
            )
            # Warmup + verify HIP graph capture/replay for native HIP op
            out_eager, _ = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
                q, kv_cache, topk_indices, block_table, scale
            )
            g_hip = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_hip):
                out_g, lse_g = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
                    q, kv_cache, topk_indices, block_table, scale
                )
            g_hip.replay()
            torch.cuda.synchronize()
            diff = (out_g.float() - out_eager.float()).abs().max().item()
            if diff > 1e-5:
                print(f"[graph] D={D} B={B} HIP graph replay mismatch: {diff}")
                failures += 1
            else:
                print(f"[graph] D={D} B={B} HIP graph capture+replay PASS (diff={diff:.6f})")

            # Baseline: index_select gather + decode_attention_fwd
            page_size = kv_cache.shape[1]
            flat_kv = kv_cache.view(-1, D)
            # Precompute physical_topk once (equivalent to triton_convert_req_index_to_global_index)
            valid = topk_indices >= 0
            safe_idx = torch.where(valid, topk_indices, 0)
            page_id = safe_idx // page_size
            page_off = safe_idx % page_size
            phys_blk = torch.gather(block_table, 1, page_id)
            physical_topk = torch.where(valid, phys_blk * page_size + page_off, -1)

            # Allocate buffers for decode_attention_fwd (matching forward_mqa)
            max_kv_splits = sparse_attn_kv_splits(B * H, TOPK, _cu_count(0))
            attn_logits = torch.empty((B, H, max_kv_splits, 513), dtype=torch.float32, device="cuda")
            attn_lse = torch.zeros((B, H), dtype=q.dtype, device="cuda")
            o_ref = torch.zeros((B, H, 512), dtype=q.dtype, device="cuda")
            b_seq_len = torch.full((B,), VALID_K, dtype=torch.int32, device="cuda")
            req_to_tokens = torch.arange(B * TOPK, dtype=torch.int32, device="cuda").view(B, TOPK)
            idx_long = physical_topk.long().clamp(0, flat_kv.shape[0] - 1)

            def run_baseline():
                compact = flat_kv.index_select(0, idx_long.reshape(-1)).view(B * TOPK, 1, D)
                kv_c_cache_c = compact[..., :512]
                decode_attention_fwd(
                    q,
                    compact,
                    kv_c_cache_c,
                    o_ref,
                    attn_lse,
                    req_to_tokens,
                    b_seq_len,
                    attn_logits,
                    max_kv_splits,
                    scale,
                    1,
                    k_scale=None,
                    v_scale=None,
                    is_mla=True,
                )

            run_baseline()
            g_ref = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ref):
                run_baseline()
            g_ref.replay()
            torch.cuda.synchronize()

            # Benchmark both
            iters = 200
            for _ in range(20):
                g_hip.replay()
                g_ref.replay()
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            for _ in range(iters):
                g_hip.replay()
            end.record()
            torch.cuda.synchronize()
            t_hip_us = start.elapsed_time(end) * 1000.0 / iters

            start.record()
            for _ in range(iters):
                g_ref.replay()
            end.record()
            torch.cuda.synchronize()
            t_ref_us = start.elapsed_time(end) * 1000.0 / iters

            times_hip[B] = t_hip_us
            times_ref[B] = t_ref_us
            print(
                f"[bench] D={D} B={B} H={H} TOPK={TOPK} VALID_K={VALID_K}: "
                f"baseline={t_ref_us:.1f} us, hip={t_hip_us:.1f} us, speedup={t_ref_us / t_hip_us:.2f}x"
            )

        cycle_ref_ms = (11 * times_ref[3] + 2 * times_ref[1]) / 1000.0
        cycle_hip_ms = (11 * times_hip[3] + 2 * times_hip[1]) / 1000.0
        print(
            f"[cycle] D={D} 11xM3 + 2xM1: baseline={cycle_ref_ms:.3f} ms, hip={cycle_hip_ms:.3f} ms, "
            f"saved={cycle_ref_ms - cycle_hip_ms:.3f} ms/cycle"
        )
        if times_hip[3] >= times_ref[3]:
            print(f"[bench] FAIL: HIP kernel did not beat baseline at D={D}, B=3, H=16")
            failures += 1

    # DCP=4 25%-density benchmark at D=512 (matching production interleave=64)
    scale = 1.0 / (512.0 ** 0.5)
    times_dcp_hip = {}
    times_dcp_ref = {}
    for B in (1, 3):
        q, kv_cache, topk_indices, block_table = make_inputs(
            B, H, TOPK, VALID_K, D=512, page_size=128, extra_stride=0, empty_last=False, seed=300 + B
        )
        dcp_mask = (topk_indices >= 0) & (((topk_indices // 64) % 4) == 0)
        topk_dcp = torch.where(dcp_mask, topk_indices, torch.full_like(topk_indices, -1))

        g_hip = torch.cuda.CUDAGraph()
        torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(q, kv_cache, topk_dcp, block_table, scale)
        with torch.cuda.graph(g_hip):
            torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(q, kv_cache, topk_dcp, block_table, scale)

        page_size = kv_cache.shape[1]
        flat_kv = kv_cache.view(-1, 512)
        valid = topk_dcp >= 0
        safe_idx = torch.where(valid, topk_dcp, 0)
        phys_blk = torch.gather(block_table, 1, safe_idx // page_size)
        physical_topk = torch.where(valid, phys_blk * page_size + (safe_idx % page_size), -1)
        idx_long = physical_topk.long().clamp(0, flat_kv.shape[0] - 1)
        max_kv_splits = sparse_attn_kv_splits(B * H, TOPK, _cu_count(0))
        attn_logits = torch.empty((B, H, max_kv_splits, 513), dtype=torch.float32, device="cuda")
        attn_lse = torch.zeros((B, H), dtype=q.dtype, device="cuda")
        o_ref = torch.zeros((B, H, 512), dtype=q.dtype, device="cuda")
        b_seq_len = valid.sum(dim=1).to(torch.int32)
        req_to_tokens = torch.arange(B * TOPK, dtype=torch.int32, device="cuda").view(B, TOPK)

        def run_dcp_baseline():
            compact = flat_kv.index_select(0, idx_long.reshape(-1)).view(B * TOPK, 1, 512)
            decode_attention_fwd(
                q, compact, compact, o_ref, attn_lse, req_to_tokens, b_seq_len,
                attn_logits, max_kv_splits, scale, 1, k_scale=None, v_scale=None, is_mla=True,
            )

        run_dcp_baseline()
        g_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref):
            run_dcp_baseline()

        iters = 200
        for _ in range(20):
            g_hip.replay()
            g_ref.replay()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g_hip.replay()
        end.record()
        torch.cuda.synchronize()
        t_hip_us = start.elapsed_time(end) * 1000.0 / iters

        start.record()
        for _ in range(iters):
            g_ref.replay()
        end.record()
        torch.cuda.synchronize()
        t_ref_us = start.elapsed_time(end) * 1000.0 / iters
        times_dcp_hip[B] = t_hip_us
        times_dcp_ref[B] = t_ref_us
        print(
            f"[bench] D=512 DCP4-25% B={B} H={H} TOPK={TOPK}: "
            f"baseline={t_ref_us:.1f} us, hip={t_hip_us:.1f} us, speedup={t_ref_us / t_hip_us:.2f}x"
        )

    cycle_dcp_ref_ms = (11 * times_dcp_ref[3] + 2 * times_dcp_ref[1]) / 1000.0
    cycle_dcp_hip_ms = (11 * times_dcp_hip[3] + 2 * times_dcp_hip[1]) / 1000.0
    print(
        f"[cycle] D=512 DCP4-25% 11xM3 + 2xM1: baseline={cycle_dcp_ref_ms:.3f} ms, hip={cycle_dcp_hip_ms:.3f} ms, "
        f"saved={cycle_dcp_ref_ms - cycle_dcp_hip_ms:.3f} ms/cycle"
    )
    return failures


def main():
    failures = 0
    failures += check_correctness()
    failures += check_hip_graph_and_bench()
    if failures == 0:
        print("GATE: PASS")
        return 0
    print(f"GATE: FAIL ({failures})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
