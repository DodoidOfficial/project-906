"""Offline numerical equivalence + benchmark gate for TP4 MoE optimizations."""

import os
import sys
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

device = "cuda:0"
torch.manual_seed(0)
failures = 0


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


E, K, N_W1, TOPK = 288, 4096, 1024, 8
w1 = torch.randint(-2**31, 2**31 - 1, (E, K // 8, N_W1), dtype=torch.int32, device=device)
w1_s = torch.randn((E, K // 128, N_W1), dtype=torch.float16, device=device) * 0.05
w1_zp = torch.empty(0, dtype=torch.int32, device=device)
w2 = torch.randint(-2**31, 2**31 - 1, (E, (N_W1 // 2) // 8, K), dtype=torch.int32, device=device)
w2_s = torch.randn((E, (N_W1 // 2) // 128, K), dtype=torch.float16, device=device) * 0.05
w2_zp = torch.empty(0, dtype=torch.uint8, device=device)
empty_tw = torch.empty(0, dtype=torch.float32, device=device)

# ---------------------------------------------------------------------------
# 1. Prefill M=2048, BM=8: VLLM_GFX906_MOE_PREFILL_NOKSPLIT=1 vs 0
# ---------------------------------------------------------------------------
M = 2048
hs = torch.randn((M, K), dtype=torch.float16, device=device) * 0.2
topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=device)
topk_w = torch.softmax(torch.randn((M, TOPK), dtype=torch.float32, device=device), dim=-1)
s_ids, e_ids, n_pp = moe_align_block_size(topk_ids, 8, E)

w1_ref = torch.empty((M * TOPK, N_W1), dtype=torch.float16, device=device)
act_ref = torch.empty((M * TOPK, N_W1 // 2), dtype=torch.float16, device=device)
out_ref = torch.empty((M, K), dtype=torch.float16, device=device)

w1_nok = torch.empty_like(w1_ref)
act_nok = torch.empty_like(act_ref)
out_nok = torch.empty_like(out_ref)

os.environ["VLLM_GFX906_MOE_PREFILL_NOKSPLIT"] = "0"
w1_ref.zero_()
ops.moe_gptq_gemm_gfx906(hs, w1_ref, w1, w1_s, w1_zp, empty_tw, s_ids, e_ids, n_pp, TOPK, 8, False, 0, 0)
torch.ops._C.silu_and_mul(act_ref, w1_ref)
out_ref.zero_()
ops.moe_gptq_gemm_gfx906(act_ref, out_ref, w2, w2_s, w2_zp, topk_w.view(-1), s_ids, e_ids, n_pp, 1, 8, True, TOPK, 0)

os.environ["VLLM_GFX906_MOE_PREFILL_NOKSPLIT"] = "1"
ops.moe_gptq_gemm_gfx906(hs, w1_nok, w1, w1_s, w1_zp, empty_tw, s_ids, e_ids, n_pp, TOPK, 8, False, 0, 0)
torch.ops._C.silu_and_mul(act_nok, w1_nok)
out_nok.zero_()
ops.moe_gptq_gemm_gfx906(act_nok, out_nok, w2, w2_s, w2_zp, topk_w.view(-1), s_ids, e_ids, n_pp, 1, 8, True, TOPK, 0)
torch.cuda.synchronize()

diff_w1 = (w1_nok.float() - w1_ref.float()).abs()
rel_w1 = (diff_w1.norm() / (w1_ref.float().norm() + 1e-12)).item()
diff = (out_nok.float() - out_ref.float()).abs()
max_abs = diff.max().item()
rel_l2 = (diff.norm() / (out_ref.float().norm() + 1e-12)).item()
ok_p = torch.isfinite(out_nok).all().item() and rel_l2 < 2e-3
print(f"[{'PASS' if ok_p else 'FAIL'}] Prefill M=2048 NOKSPLIT: w1_max={diff_w1.max().item():.6f} w1_rel={rel_w1:.6f} | out_max={max_abs:.6f} out_rel={rel_l2:.6f} (ref_max={out_ref.abs().max().item():.1f})")
if not ok_p:
    failures += 1

for flag, label in [("0", "base"), ("1", "noksplit")]:
    os.environ["VLLM_GFX906_MOE_PREFILL_NOKSPLIT"] = flag
    if flag == "0":
        t_g1 = bench(lambda: (w1_ref.zero_(), ops.moe_gptq_gemm_gfx906(hs, w1_ref, w1, w1_s, w1_zp, empty_tw, s_ids, e_ids, n_pp, TOPK, 8, False, 0, 0)), warmup=2, iters=5)
    else:
        t_g1 = bench(lambda: ops.moe_gptq_gemm_gfx906(hs, w1_nok, w1, w1_s, w1_zp, empty_tw, s_ids, e_ids, n_pp, TOPK, 8, False, 0, 0), warmup=2, iters=5)
    t_act = bench(lambda: torch.ops._C.silu_and_mul(act_ref, w1_ref), warmup=2, iters=5)
    t_g2 = bench(lambda: (out_ref.zero_(), ops.moe_gptq_gemm_gfx906(act_ref, out_ref, w2, w2_s, w2_zp, topk_w.view(-1), s_ids, e_ids, n_pp, 1, 8, True, TOPK, 0)), warmup=2, iters=5)
    tot = t_g1 + t_act + t_g2
    print(f"  Prefill {label:8s}: g1={t_g1:.2f}ms act={t_act:.2f}ms g2={t_g2:.2f}ms -> {tot:.2f}ms/layer (x42={42*tot:.1f}ms)")

# ---------------------------------------------------------------------------
# 2. Decode M=1 and M=3, BM=1: fused2 (size_k=512) vs unfused
# ---------------------------------------------------------------------------
for M_dec in (1, 3):
    hs_d = torch.randn((M_dec, K), dtype=torch.float16, device=device) * 0.2
    ids_d = torch.randint(0, E, (M_dec, TOPK), dtype=torch.int32, device=device)
    tw_d = torch.softmax(torch.randn((M_dec, TOPK), dtype=torch.float32, device=device), dim=-1)
    sd_ids, ed_ids, nd_pp = moe_align_block_size(ids_d, 1, E)

    w1_d = torch.empty((M_dec * TOPK, N_W1), dtype=torch.float16, device=device)
    act_d = torch.empty((M_dec * TOPK, N_W1 // 2), dtype=torch.float16, device=device)
    out_u = torch.empty((M_dec, K), dtype=torch.float16, device=device)
    out_f = torch.empty((M_dec, K), dtype=torch.float16, device=device)

    ops.moe_gptq_gemm_gfx906(hs_d, w1_d, w1, w1_s, w1_zp, empty_tw, sd_ids, ed_ids, nd_pp, TOPK, 1, False, 0, 0)
    torch.ops._C.silu_and_mul(act_d, w1_d)
    out_u.zero_()
    ops.moe_gptq_gemm_gfx906(act_d, out_u, w2, w2_s, w2_zp, tw_d.view(-1), sd_ids, ed_ids, nd_pp, 1, 1, True, TOPK, 0, -1.0, 1.0, False)
    ops.moe_gptq_gemm_gfx906(w1_d, out_f, w2, w2_s, w2_zp, tw_d.view(-1), sd_ids, ed_ids, nd_pp, 1, 1, True, TOPK, 0, -1.0, 1.0, True)
    torch.cuda.synchronize()

    diff_d = (out_f.float() - out_u.float()).abs()
    max_d = diff_d.max().item()
    rel_d = (diff_d.norm() / (out_u.float().norm() + 1e-12)).item()
    ok_d = torch.isfinite(out_f).all().item() and rel_d < 2e-3
    print(f"[{'PASS' if ok_d else 'FAIL'}] Decode M={M_dec} fused2 (K=512): max_abs={max_d:.6f} rel_L2={rel_d:.6f} (ref_max={out_u.abs().max().item():.1f})")
    if not ok_d:
        failures += 1

    def run_unfused():
        ops.moe_gptq_gemm_gfx906(hs_d, w1_d, w1, w1_s, w1_zp, empty_tw, sd_ids, ed_ids, nd_pp, TOPK, 1, False, 0, 0)
        torch.ops._C.silu_and_mul(act_d, w1_d)
        out_u.zero_()
        ops.moe_gptq_gemm_gfx906(act_d, out_u, w2, w2_s, w2_zp, tw_d.view(-1), sd_ids, ed_ids, nd_pp, 1, 1, True, TOPK, 0, -1.0, 1.0, False)

    def run_fused():
        ops.moe_gptq_gemm_gfx906(hs_d, w1_d, w1, w1_s, w1_zp, empty_tw, sd_ids, ed_ids, nd_pp, TOPK, 1, False, 0, 0)
        ops.moe_gptq_gemm_gfx906(w1_d, out_f, w2, w2_s, w2_zp, tw_d.view(-1), sd_ids, ed_ids, nd_pp, 1, 1, True, TOPK, 0, -1.0, 1.0, True)

    t_u = bench(run_unfused, warmup=5, iters=30)
    t_f = bench(run_fused, warmup=5, iters=30)
    print(f"  Decode M={M_dec}: unfused={t_u:.3f}ms (x43={43*t_u:.2f}ms) | fused2={t_f:.3f}ms (x43={43*t_f:.2f}ms)")

if failures == 0:
    print("GATE: PASS")
    sys.exit(0)
else:
    print(f"GATE: FAIL ({failures})")
    sys.exit(1)
