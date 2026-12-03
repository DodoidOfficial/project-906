"""Offline GPU gate for gfx906 single-load sparse MLA prefill kernel."""
import sys
import torch
from vllm.v1.attention.backends.mla.gfx906_mla_sparse import mla_sparse_paged_prefill

device = "cuda:0"
torch.manual_seed(0)

failures = 0


def check_case(name, Sq, H=8, D=512, page_size=128, topk=2176, valid_k=2051,
               extra_stride=0, num_reqs=1, all_neg_one_row=False):
    global failures
    num_blocks = 300
    backing = torch.randn((num_blocks, page_size + extra_stride, D), dtype=torch.float16, device=device) * 0.1
    kv_c = backing[:, :page_size, :]
    max_tok = (num_blocks // num_reqs) * page_size
    bt = torch.stack([
        torch.randperm(num_blocks, dtype=torch.int32, device=device)[: (max_tok // page_size)]
        for _ in range(num_reqs)
    ], dim=0).contiguous()
    tok2req = torch.randint(0, num_reqs, (Sq,), dtype=torch.int32, device=device)
    q = torch.randn((Sq, H, D), dtype=torch.float16, device=device) * 0.1
    logical = torch.full((Sq, topk), -1, dtype=torch.int32, device=device)
    for r in range(Sq):
        if all_neg_one_row and r == Sq - 1:
            continue
        k_use = min(valid_k, max_tok)
        logical[r, :k_use] = torch.randperm(max_tok, dtype=torch.int32, device=device)[:k_use]

    out = mla_sparse_paged_prefill(q, kv_c, logical, bt, tok2req)
    finite = torch.isfinite(out).all().item()

    # Exact FP32 reference on up to 16 rows
    rows_check = list(range(min(Sq, 15))) + ([Sq - 1] if Sq > 15 else [])
    scale = D ** -0.5
    max_abs = 0.0
    rel_sum = 0.0
    for r in rows_check:
        idx = logical[r]
        idx = idx[idx >= 0].long()
        if idx.numel() == 0:
            ref = torch.zeros((H, D), dtype=torch.float32, device=device)
        else:
            req = int(tok2req[r].item())
            k_r = kv_c[bt[req, idx // page_size].long(), idx % page_size].float()
            ref = torch.softmax((q[r].float() @ k_r.T) * scale, dim=-1) @ k_r
        diff = (out[r].float() - ref).abs()
        max_abs = max(max_abs, diff.max().item())
        rel = diff.norm().item() / (ref.norm().item() + 1e-12)
        rel_sum = max(rel_sum, rel)

    ok = finite and rel_sum < 1e-3 and max_abs < 5e-3
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}: Sq={Sq} page={page_size} stride={extra_stride} reqs={num_reqs} "
          f"finite={finite} max_abs={max_abs:.6f} max_rel_L2={rel_sum:.6f}")
    if not ok:
        failures += 1


check_case("tiny_fallback", Sq=1)
check_case("small_fallback", Sq=16)
check_case("sq64_p128", Sq=64, page_size=128)
check_case("sq512_p64", Sq=512, page_size=64)
check_case("sq2048_p128_strided", Sq=2048, page_size=128, extra_stride=64)
check_case("sq2048_tp4_h16", Sq=2048, H=16, page_size=128, extra_stride=64)
check_case("multi_req_empty_row", Sq=128, page_size=128, extra_stride=64, num_reqs=3, all_neg_one_row=True)

if failures == 0:
    print("GATE: PASS")
    sys.exit(0)
else:
    print(f"GATE: FAIL ({failures})")
    sys.exit(1)
