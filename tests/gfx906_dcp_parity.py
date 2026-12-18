# SPDX-License-Identifier: Apache-2.0
"""Offline CPU & GPU parity tests for gfx906 DCP sparse MLA + indexer."""

import os
import pytest
import torch


def test_filter_dcp_logical_indices_cpu():
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
        _filter_dcp_logical_indices,
    )

    # cp_interleave=64, dcp_world_size=4:
    # tokens 0..63 -> rank 0 (local 0..63)
    # tokens 64..127 -> rank 1 (local 0..63)
    # tokens 128..191 -> rank 2 (local 0..63)
    # tokens 192..255 -> rank 3 (local 0..63)
    # tokens 256..319 -> rank 0 (local 64..127)
    indices = torch.tensor([[0, 63, 64, 127, 128, 192, 256, 319, -1]], dtype=torch.int32)
    r0 = _filter_dcp_logical_indices(indices, dcp_rank=0, dcp_world_size=4, cp_interleave=64)
    r1 = _filter_dcp_logical_indices(indices, dcp_rank=1, dcp_world_size=4, cp_interleave=64)
    r2 = _filter_dcp_logical_indices(indices, dcp_rank=2, dcp_world_size=4, cp_interleave=64)
    r3 = _filter_dcp_logical_indices(indices, dcp_rank=3, dcp_world_size=4, cp_interleave=64)

    assert r0.tolist() == [[0, 63, -1, -1, -1, -1, 64, 127, -1]]
    assert r1.tolist() == [[-1, -1, 0, 63, -1, -1, -1, -1, -1]]
    assert r2.tolist() == [[-1, -1, -1, -1, 0, -1, -1, -1, -1]]
    assert r3.tolist() == [[-1, -1, -1, -1, -1, 0, -1, -1, -1]]


def test_merge_dcp_topk_global_math_cpu():
    """Verify the ROCm DCP top-k merge math against global top-k on CPU."""
    torch.manual_seed(0)
    num_rows, total_pools, topk, dcp_world_size, cp_interleave = 5, 137, 16, 4, 16
    global_logits = torch.randn((num_rows, total_pools), dtype=torch.float32)

    # Exact global top-k reference
    ref_vals, ref_ids = torch.topk(global_logits, k=topk, dim=1, largest=True)

    # Simulate sharding logits across dcp_world_size ranks with cp_interleave
    per_rank_packed = []
    for r in range(dcp_world_size):
        local_cols = [
            g for g in range(total_pools) if (g // cp_interleave) % dcp_world_size == r
        ]
        local_logits = global_logits[:, local_cols]
        k_local = min(topk, local_logits.shape[1])
        vals, local_idx = torch.topk(local_logits, k=k_local, dim=1, largest=True)
        # Pad up to topk if local_logits has fewer than topk columns
        if k_local < topk:
            pad_n = topk - k_local
            vals = torch.cat([vals, torch.full((num_rows, pad_n), float("-inf"))], dim=1)
            local_idx = torch.cat([local_idx, torch.full((num_rows, pad_n), -1, dtype=torch.int64)], dim=1)

        valid = local_idx >= 0
        loc = local_idx.to(torch.int32)
        global_ids = (
            (loc // cp_interleave) * (cp_interleave * dcp_world_size)
            + r * cp_interleave
            + (loc % cp_interleave)
        ).to(torch.int32)
        global_ids = torch.where(valid, global_ids, torch.full_like(global_ids, -1))
        scores = vals.masked_fill(~valid, float("-inf"))
        per_rank_packed.append(torch.stack([scores, global_ids.view(torch.float32)], dim=-1))

    gathered = torch.cat(per_rank_packed, dim=1)
    g_scores = gathered[..., 0]
    g_ids = gathered[..., 1].view(torch.int32)
    top_vals, top_pos = torch.topk(g_scores, k=topk, dim=1, largest=True, sorted=False)
    selected = torch.gather(g_ids, 1, top_pos)
    selected = torch.where(torch.isfinite(top_vals), selected, torch.full_like(selected, -1))

    for row in range(num_rows):
        assert set(selected[row].tolist()) == set(ref_ids[row].tolist())


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("VLLM_GFX906_DCP_GPU_TEST") != "1",
    reason="Set VLLM_GFX906_DCP_GPU_TEST=1 on idle GPUs after building _rocm_C",
)
def test_gpu_dcp_decode_and_prefill_lse_parity():
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
        _filter_dcp_logical_indices,
    )

    torch.manual_seed(42)
    device = torch.device("cuda:0")
    B, H, D_total, D_c = 2, 64, 576, 512
    seq_len, block_size, topk = 512, 64, 128
    dcp_world_size, cp_interleave = 4, 64
    num_blocks = seq_len // block_size

    q_dec = torch.randn((B, H, D_total), dtype=torch.float16, device=device) * 0.1
    kv_cache = torch.randn((num_blocks, block_size, D_total), dtype=torch.float16, device=device) * 0.1
    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
    global_idx = torch.randint(0, seq_len, (B, topk), dtype=torch.int32, device=device)
    scale = (D_total ** -0.5)

    o_ref, lse_ref = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
        q_dec, kv_cache, global_idx, bt, scale
    )

    # Combine partials across 4 simulated DCP shards via LSE
    part_o, part_lse = [], []
    for r in range(dcp_world_size):
        local_idx = _filter_dcp_logical_indices(global_idx, r, dcp_world_size, cp_interleave)
        shard_blocks = [b for b in range(num_blocks) if (b % dcp_world_size) == r]
        kv_shard = kv_cache[shard_blocks].contiguous()
        bt_shard = torch.arange(len(shard_blocks), dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
        o_r, lse_r = torch.ops._rocm_C.mla_sparse_paged_decode_gfx906(
            q_dec, kv_shard, local_idx, bt_shard, scale
        )
        part_o.append(o_r.float())
        part_lse.append(lse_r.float())

    lse_stack = torch.stack(part_lse, dim=0)  # [4, B, H]
    max_lse = lse_stack.max(dim=0, keepdim=True).values
    w = torch.exp(lse_stack - max_lse)
    w = torch.where(torch.isfinite(lse_stack), w, torch.zeros_like(w))
    o_comb = (torch.stack(part_o, dim=0) * w.unsqueeze(-1)).sum(dim=0) / w.sum(dim=0).unsqueeze(-1)
    assert (o_comb - o_ref.float()).abs().max().item() < 2e-2

    # Prefill LSE parity
    Sq = 36
    q_pre = torch.randn((Sq, H, D_c), dtype=torch.float16, device=device) * 0.1
    t2r = torch.zeros((Sq,), dtype=torch.int32, device=device)
    pre_idx = torch.randint(0, seq_len, (Sq, topk), dtype=torch.int32, device=device)
    o_pre_ref, _ = torch.ops._rocm_C.mla_sparse_paged_prefill_lse_gfx906(
        q_pre, kv_cache[..., :D_c].contiguous(), pre_idx, bt[:1], t2r
    )
    p_o, p_lse = [], []
    for r in range(dcp_world_size):
        local_idx = _filter_dcp_logical_indices(pre_idx, r, dcp_world_size, cp_interleave)
        shard_blocks = [b for b in range(num_blocks) if (b % dcp_world_size) == r]
        kv_shard = kv_cache[shard_blocks, :, :D_c].contiguous()
        bt_shard = torch.arange(len(shard_blocks), dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        o_r, lse_r = torch.ops._rocm_C.mla_sparse_paged_prefill_lse_gfx906(
            q_pre, kv_shard, local_idx, bt_shard, t2r
        )
        p_o.append(o_r.float())
        p_lse.append(lse_r.float())
    p_lse_stack = torch.stack(p_lse, dim=0)
    p_max = p_lse_stack.max(dim=0, keepdim=True).values
    pw = torch.exp(p_lse_stack - p_max)
    pw = torch.where(torch.isfinite(p_lse_stack), pw, torch.zeros_like(pw))
    p_comb = (torch.stack(p_o, dim=0) * pw.unsqueeze(-1)).sum(dim=0) / pw.sum(dim=0).unsqueeze(-1)
    assert (p_comb - o_pre_ref.float()).abs().max().item() < 2e-2
