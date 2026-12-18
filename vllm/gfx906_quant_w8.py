# SPDX-License-Identifier: Apache-2.0
"""Experimental load-time W8A16 quantization of selected GLM dense linears.

Test-only hook (VLLM_GFX906_W8_TEST=shared|mla|kda|dense|all): after weights
load, quantize selected FP16 linears per output channel to signed int8 and
dispatch decode-size inputs (M<=8) to the existing gfx906 W8A16 GEMV kernels.
The original FP16 weight is kept for the M>8 fallback (prefill) so the test is
reversible and needs no new checkpoint.

Quantization: scale[n] = max_k |w[n,k]| / 127, q[n,k] = round(w/scale) in
[-127,127]. This is a per-output-channel W8A16 approximation of the FP16
weight, with no activation quantisation.
"""

import os
import sys

import torch

_DENSE_LINEAR_NAMES = (
    "gate_up_proj",
    "down_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "fused_qkv_a_proj",
    "o_proj",
    "in_proj_qkvbfg_a",
    "f_b_proj",
    "g_b_proj",
)


@torch.library.custom_op("vllm_gfx906_w8::apply", mutates_args=())
def _w8_apply(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scale: torch.Tensor,
    w_fp16: torch.Tensor,
    bias: torch.Tensor | None,
    kchunk: int,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if (
        x2.dtype == torch.float16
        and 1 <= m <= 8
        and hasattr(torch.ops._rocm_C, "dense_gemv_i8_m4_gfx906")
    ):
        x2c = x2.contiguous()
        out = torch.ops._rocm_C.dense_gemv_i8_m4_gfx906(w_q, scale, x2c, kchunk)
    else:
        out = torch.nn.functional.linear(x2, w_fp16, None)
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], w_q.shape[0])


@_w8_apply.register_fake
def _w8_apply_fake(x, w_q, scale, w_fp16, bias, kchunk):
    return x.new_empty((*x.shape[:-1], w_q.shape[0]))


class W8A16Gfx906LinearMethod:
    """Minimal quant-method replacement for UnquantizedLinearMethod."""

    def apply(self, layer, x, bias=None):
        return _w8_apply(
            x,
            layer._w8_q,
            layer._w8_s,
            layer.weight,
            bias,
            layer._w8_kchunk,
        )


_KDA_TOKENS = (
    "in_proj_qkvbfg_a",
    "f_b_proj",
    "g_b_proj",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
)


def _category(name: str, kda_layers: set[str]) -> str | None:
    if "visual" in name or ".mlp.experts" in name or "indexer" in name:
        return None
    if "shared_experts" in name:
        return "shared"
    if ".mlp." in name and ("gate_up_proj" in name or "down_proj" in name):
        return "dense"
    if "self_attn" in name:
        if any(t in name for t in _KDA_TOKENS):
            return "kda"
        if "o_proj" in name:
            m = name.rsplit(".self_attn.o_proj", 1)[0]
            return "kda" if m in kda_layers else "mla"
        if any(t in name for t in _DENSE_LINEAR_NAMES):
            return "mla"
    return None


def _kchunk_for(k: int) -> int:
    for kc in (4096, 2048, 1024):
        if k % kc == 0:
            return kc
    return 1024


def apply_w8_quant_test(model: torch.nn.Module) -> int:
    spec = os.environ.get("VLLM_GFX906_W8_TEST", "").strip().lower()
    if not spec:
        return 0
    want = set(x.strip() for x in spec.split(",") if x.strip())
    all_ = "all" in want
    n_done = 0
    kda_layers: set[str] = set()
    for _n, _m in model.named_modules():
        if ".self_attn." in _n and any(t in _n for t in _KDA_TOKENS):
            kda_layers.add(_n.rsplit(".self_attn.", 1)[0])
    if os.environ.get("VLLM_GFX906_W8_DEBUG"):
        print(f"[gfx906-w8-debug] start spec={spec} kda_layers={len(kda_layers)}", file=sys.stderr, flush=True)
    for name, module in model.named_modules():
        cat = _category(name, kda_layers)
        if cat is None or not (all_ or cat in want):
            continue
        w = getattr(module, "weight", None)
        if w is None or w.dim() != 2 or w.dtype not in (torch.float16, torch.bfloat16):
            continue
        if not hasattr(module, "quant_method"):
            continue
        if n_done < 6 and os.environ.get("VLLM_GFX906_W8_DEBUG"):
            print(
                f"[gfx906-w8-debug] match {name} cat={cat} w={tuple(w.shape)} {w.dtype} "
                f"qm={type(module.quant_method).__name__}",
                file=sys.stderr, flush=True,
            )
        # Only unquantized linears (dense/KDA/shared/MLA in this checkpoint).
        if hasattr(module, "weight_packed"):
            continue
        if not w.is_contiguous():
            w = w.contiguous()
            module.weight.data = w
        with torch.no_grad():
            wf = w.float()
            amax = wf.abs().amax(dim=1).clamp_min(1e-8)
            scale = (amax / 127.0).to(torch.float16)
            inv = (1.0 / scale.float()).unsqueeze(1)
            q = torch.round(wf * inv).clamp_(-127, 127).to(torch.int8)
            module.register_buffer("_w8_q", q.contiguous(), persistent=False)
            module.register_buffer("_w8_s", scale.contiguous(), persistent=False)
            module._w8_kchunk = _kchunk_for(int(w.shape[1]))
            module.quant_method = W8A16Gfx906LinearMethod()
        n_done += 1
        if n_done <= 8:
            print(
                f"[gfx906-w8] {cat} {name} shape={tuple(w.shape)} kchunk={module._w8_kchunk}",
                file=sys.stderr, flush=True,
            )
    print(f"[gfx906-w8] quantized {n_done} linears (spec={spec})", file=sys.stderr, flush=True)
    return n_done
