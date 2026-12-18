"""Offline parity test for the single-layout W4A8 dense op + packer."""
import os
import sys
import torch
import vllm._rocm_C  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm.gfx906_quant_w4a8 import quantize_weight_single_layout


def ref_w4a8(x, w, tile, scale):
    N, K = w.shape
    G = K // 128
    wg = w.float().view(N, G, 128)
    amax_w = wg.abs().amax(-1)
    sw = torch.where(amax_w > 0, amax_w / 7.5, torch.ones_like(amax_w))
    sw_h = sw.half()
    q = torch.round(wg * (1.0 / sw_h.float().unsqueeze(-1))).clamp(-8, 7)
    w_deq = (q * sw_h.float().unsqueeze(-1)).view(N, K)
    M = x.shape[0]
    amax_x = x.float().abs().amax(dim=-1, keepdim=True)
    sx = torch.where(amax_x > 0, amax_x / 127.0, torch.ones_like(amax_x))
    if M == 1:
        # gemv_1_fq_k quantises and dequantises with the fp32 scale
        xq = torch.round(x.float() * (1.0 / sx)).clamp(-127, 127)
        out = (xq @ w_deq.t()) * sx
    else:
        # actquant_rsg_k uses the fp16-rounded scale for both quant and dequant
        sxh = sx.half().float()
        xq = torch.round(x.float() * (1.0 / sxh)).clamp(-127, 127)
        out = (xq @ w_deq.t()) * sxh
    return out.half()


def main():
    torch.manual_seed(0)
    dev = "cuda:0"
    fails = 0
    for N, K in [(256, 512), (1024, 4096), (2048, 1536), (1024, 2048), (1024, 3072)]:
        w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05)
        tile, scale = quantize_weight_single_layout(w)
        assert tile.shape == (K // 32, N, 16) and tile.dtype == torch.uint8
        assert scale.shape == (K // 128, N) and scale.dtype == torch.float16
        M = 3 if N >= 1024 else 1
        for M in (1, 2, 3, 4, 5, 8) + ((16, 70) if N == 256 else ()):
            x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.1)
            out = torch.ops._rocm_C.w4a8_single_gemm_gfx906(tile, scale, x.contiguous())
            ref = ref_w4a8(x, w, tile, scale)
            denom = ref.float().abs().max().item()
            rel = (out.float() - ref.float()).abs().max().item() / max(denom, 1e-6)
            ok = rel < 2e-2
            fails += 0 if ok else 1
            print(f"N={N} K={K} M={M} rel={rel:.4e} {'OK' if ok else 'FAIL'}")
    print("PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
