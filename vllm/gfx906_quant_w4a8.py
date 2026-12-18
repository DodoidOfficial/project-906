# SPDX-License-Identifier: Apache-2.0
"""Experimental load-time single-layout W4A8 quantization of selected BF16
GLM linears for gfx906.

Env: VLLM_GFX906_W4A8_TEST=shared|mla|kda|dense|lm_head|all (comma separated).
The selected unquantized linear weights are quantized per 128-K group using the
same symmetric int4 convention as the compressed-tensors checkpoint
(scale = max_abs / 7.5, signed q in [-8,7], stored unsigned nibble q+8),
repacked into the single-layout tile [K/32, N, 16] uint8 + fp16 scale
[K/128, N], and the BF16/FP16 weight is removed. All M values (decode and
prefill) dispatch to w4a8_single_gemm_gfx906. Routed MoE experts are not
touched.
"""

import gc
import os
import sys

import torch

_KDA_TOKENS = (
    "in_proj_qkvbfg_a",
    "f_b_proj",
    "g_b_proj",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
)
_MLA_LINEARS = (
    "q_b_proj",
    "fused_qkv_a_proj",
    "q_a_proj",
    "kv_a_proj_with_mqa",
)


@torch.library.custom_op("vllm_gfx906_w4a8::apply", mutates_args=())
def _w4a8_apply(
    x: torch.Tensor,
    weight_tile: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape
    if x.dtype != torch.float16:
        x = x.to(torch.float16)
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.ops._rocm_C.w4a8_single_gemm_gfx906(weight_tile, weight_scale, x2)
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], weight_scale.shape[1])


@_w4a8_apply.register_fake
def _w4a8_apply_fake(x, weight_tile, weight_scale, bias):
    return x.new_empty((*x.shape[:-1], weight_scale.shape[1]))


class W4A8SingleLinearMethod:
    """Quant-method replacement for an unquantized linear."""

    def apply(self, layer, x, bias=None):
        return _w4a8_apply(
            x,
            layer._w4a8_tile,
            layer._w4a8_scale,
            bias,
        )


def _category(name: str, kda_layers: set[str]) -> str | None:
    if "visual" in name or ".mlp.experts" in name or "indexer" in name:
        return None
    if name == "lm_head" or name.endswith(".lm_head"):
        return "lm_head"
    if "shared_experts" in name and ("gate_up_proj" in name or "down_proj" in name):
        return "shared"
    if ".mlp." in name and ("gate_up_proj" in name or "down_proj" in name):
        return "dense"
    if "self_attn" in name:
        if any(t in name for t in _KDA_TOKENS):
            # KDA f_b/g_b are fused in gfx906 production (kda_fg_b_proj_gfx906
            # reads raw FP16 weights); do not quantize those.
            return None
        if "in_proj_qkvbfg_a" in name:
            return "kda"
        if "o_proj" in name:
            m = name.rsplit(".self_attn.o_proj", 1)[0]
            return "kda" if m in kda_layers else "mla"
        if any(t in name for t in _MLA_LINEARS):
            return "mla"
    return None


def quantize_weight_single_layout(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP16 [N,K] -> (tile uint8 [K/32,N,16], scale fp16 [K/128,N])."""
    wf = w.detach().float()
    if not wf.is_contiguous():
        wf = wf.contiguous()
    N, K = wf.shape
    if K % 128 != 0:
        raise ValueError(f"K={K} not divisible by 128")
    G = K // 128
    wg = wf.view(N, G, 128)
    amax = wg.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 7.5, torch.ones_like(amax))
    scale_h = scale.to(torch.float16)
    inv = (1.0 / scale_h.float()).unsqueeze(-1)
    q = torch.round(wg * inv).clamp_(-8, 7).to(torch.int8)
    u = (q + 8).to(torch.uint8).view(N, K)
    u8 = u.view(N, K // 8, 8)
    bytes4 = (u8[..., :4] | (u8[..., 4:] << 4)).to(torch.uint8)
    tile = bytes4.view(N, K // 32, 4, 4).permute(1, 0, 2, 3).contiguous()
    tile = tile.view(K // 32, N, 16)
    ws = scale_h.t().contiguous()
    return tile, ws


def _drop_weight(module: torch.nn.Module) -> None:
    module._parameters.pop("weight", None)
    module._buffers.pop("weight", None)
    try:
        delattr(module, "weight")
    except AttributeError:
        pass


def apply_w4a8_quant_test(model: torch.nn.Module) -> int:
    spec = os.environ.get("VLLM_GFX906_W4A8_TEST", "").strip().lower()
    if not spec:
        return 0
    if not hasattr(torch.ops._rocm_C, "w4a8_single_gemm_gfx906"):
        print("[gfx906-w4a8] op missing; skipping", file=sys.stderr, flush=True)
        return 0
    want = set(x.strip() for x in spec.split(",") if x.strip())
    all_ = "all" in want
    debug = bool(os.environ.get("VLLM_GFX906_W4A8_DEBUG"))
    kda_layers: set[str] = set()
    for _n, _m in model.named_modules():
        if ".self_attn." in _n and any(t in _n for t in _KDA_TOKENS):
            kda_layers.add(_n.rsplit(".self_attn.", 1)[0])
    n_done = 0
    counts: dict[str, int] = {}
    for name, module in model.named_modules():
        cat = _category(name, kda_layers)
        if cat is None or not (all_ or cat in want):
            continue
        w = getattr(module, "weight", None)
        if w is None or w.dim() != 2 or w.dtype not in (torch.float16, torch.bfloat16):
            continue
        qm = getattr(module, "quant_method", None)
        if qm is None or type(qm).__name__ not in (
            "UnquantizedLinearMethod",
            "UnquantizedEmbeddingMethod",
        ):
            continue
        N, K = int(w.shape[0]), int(w.shape[1])
        if K % 512 != 0 or N < 1:
            if debug:
                print(
                    f"[gfx906-w4a8-debug] skip shape {name} N={N} K={K}",
                    file=sys.stderr,
                    flush=True,
                )
            continue
        tile, ws = quantize_weight_single_layout(w)
        module.register_buffer("_w4a8_tile", tile, persistent=False)
        module.register_buffer("_w4a8_scale", ws, persistent=False)
        module.quant_method = W4A8SingleLinearMethod()
        _drop_weight(module)
        counts[cat] = counts.get(cat, 0) + 1
        n_done += 1
        if n_done <= 8:
            print(
                f"[gfx906-w4a8] {cat} {name} N={N} K={K} tile={tuple(tile.shape)} "
                f"scale={tuple(ws.shape)}",
                file=sys.stderr,
                flush=True,
            )
    if n_done:
        # Return the freed FP16/quantization-cache blocks to the driver before
        # KV-cache profiling / allocation.
        gc.collect()
        torch.cuda.empty_cache()
    print(
        f"[gfx906-w4a8] quantized {n_done} linears (spec={spec}, counts={counts})",
        file=sys.stderr,
        flush=True,
    )
    return n_done
