# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx906 (ROCm / FP16) Stage-1 bring-up backend for Mistral Large 5 MXFP4 MoE.

Linear layers use `UnquantizedLinearMethod` so FP8+UE8M0 non-expert weights are
dequantized once to FP16 at load time (running on existing gfx906 FP16 GEMV/GEMM
paths). Routed MXFP4 experts keep packed uint8 E2M1 weights and linear uint8
E8M0 block-32 scales directly on device and dequantize active experts on the fly.
"""

from typing import Any

import os

import torch
import torch.nn.functional as F

from vllm import gfx906_ablate as _ablate
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs

# OCP FP4 E2M1 magnitude/sign lookup table (exact in FP16 and FP32).
_E2M1_LUT_F32 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_e2m1_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_E2M1_LUT_F32, dtype=dtype, device=device)
        _LUT_CACHE[key] = lut
    return lut


def decode_e8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode OCP E8M0 unsigned-byte exponents to exact FP32 powers of two."""
    # IEEE-754 float32 exponent field for value 2^(e - 127) is e << 23.
    # For e == 0, IEEE gives 0.0 (denorm-free); e == 255 is NaN.
    bits = scale_u8.to(torch.int32) << 23
    out = bits.view(torch.float32)
    return torch.where(scale_u8 == 0, torch.full_like(out, 2.0**-127), out)


def dequantize_mxfp4_block32(
    packed: torch.Tensor,
    scale_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize packed MXFP4 E2M1 weights [..., K/2] + E8M0 scales [..., K/32].

    Low nibble (bits 0..3) holds element 2*j, high nibble (bits 4..7) holds 2*j+1.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed MXFP4 weights, got {packed.dtype}")
    if scale_u8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 E8M0 scales, got {scale_u8.dtype}")
    if packed.shape[-1] * 2 != scale_u8.shape[-1] * 32:
        raise ValueError(
            f"Incompatible MXFP4 shapes: packed={tuple(packed.shape)}, "
            f"scale={tuple(scale_u8.shape)}"
        )
    lut = _get_e2m1_lut(packed.device, torch.float32)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    # Interleave low and high nibbles along the last dimension -> [..., K].
    unpacked_idx = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], -1)
    vals = lut[unpacked_idx.to(torch.long)]
    scales = decode_e8m0(scale_u8)
    grouped = vals.reshape(*scale_u8.shape, 32) * scales.unsqueeze(-1)
    return grouped.reshape(*packed.shape[:-1], -1).to(out_dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Exact ML5 activation: `relu(scale * tanh(x.float() / scale)).square()`."""
    xf = x.float()
    clamped = clamp_scale * torch.tanh(xf * (1.0 / clamp_scale))
    return F.relu(clamped).square().to(x.dtype)


class Gfx906Mxfp4MoEMethod(FusedMoEMethodBase):
    """Reference/bring-up MXFP4 MoE method for gfx906 (FP16 compute, no BF16)."""

    def __init__(
        self, moe: FusedMoEConfig | None = None, clamp_scale: float = 16.0
    ) -> None:
        if moe is not None:
            super().__init__(moe)
        self.clamp_scale = clamp_scale

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        assert hidden_size % 32 == 0, "hidden_size must be a multiple of 32 for MXFP4"
        assert intermediate_size_per_partition % 32 == 0, (
            "intermediate_size_per_partition must be a multiple of 32 for MXFP4"
        )
        # Non-gated w1: [E, N_shard, K/2]; w2: [E, K, N_shard/2].
        w1 = torch.nn.Parameter(
            torch.zeros(
                (num_experts, intermediate_size_per_partition, hidden_size // 2),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w1_scale = torch.nn.Parameter(
            torch.zeros(
                (num_experts, intermediate_size_per_partition, hidden_size // 32),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w2 = torch.nn.Parameter(
            torch.zeros(
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        w2_scale = torch.nn.Parameter(
            torch.zeros(
                (num_experts, hidden_size, intermediate_size_per_partition // 32),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        for name, param in (
            ("w13_weight", w1),
            ("w13_weight_scale", w1_scale),
            ("w2_weight", w2),
            ("w2_weight_scale", w2_scale),
        ):
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs)
        w1_scale.quant_method = "block"
        w2_scale.quant_method = "block"

    def load_packed_mxfp4_weights(
        self,
        layer: torch.nn.Module,
        w1_packed: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_packed: torch.Tensor,
        w2_scale: torch.Tensor,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        """Load transport-format MXFP4 tensors, sharding intermediate dim by TP."""
        n_full = w1_packed.shape[1]
        assert n_full % tp_size == 0, f"N={n_full} not divisible by tp_size={tp_size}"
        n_shard = n_full // tp_size
        n0 = tp_rank * n_shard
        n1 = n0 + n_shard
        assert n_shard % 32 == 0, "TP shard of intermediate dim must be % 32 == 0"
        with torch.no_grad():
            layer.w13_weight.copy_(w1_packed[:, n0:n1, :])
            layer.w13_weight_scale.copy_(w1_scale[:, n0:n1, :])
            layer.w2_weight.copy_(w2_packed[:, :, n0 // 2 : n1 // 2])
            layer.w2_weight_scale.copy_(w2_scale[:, :, n0 // 32 : n1 // 32])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute routed MXFP4 MoE output for active experts only."""
        num_tokens, hidden_size = x.shape
        if _ablate.on("moe_experts"):
            # Marginal-cost seam: only the routed-expert math -- the align, the
            # MXFP4 (W4A16) or W4A8 GEMMs and the scatter -- as zeros. The
            # router gate, the top-k and the shared expert still run, so this
            # prices what a faster expert kernel could actually win. Compare
            # ms/step, never tokens/s. See vllm/gfx906_ablate.py.
            return torch.zeros(
                (num_tokens, hidden_size), dtype=x.dtype, device=x.device
            )
        w1_p = layer.w13_weight
        w1_s = layer.w13_weight_scale
        w2_p = layer.w2_weight
        w2_s = layer.w2_weight_scale

        mode = os.environ.get("VLLM_GFX906_MXFP4_MOE_MODE", "auto").lower()
        w4a8_min_m = int(os.environ.get("VLLM_GFX906_MXFP4_W4A8_MIN_M", "96"))
        if (
            mode != "ref"
            and x.is_cuda
            and x.dtype == torch.float16
            and hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "mxfp4_moe_decode_gfx906")
        ):
            use_w4a8 = (
                mode == "w4a8" or (mode == "auto" and num_tokens >= w4a8_min_m)
            )
            topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
            topk_w_f32 = topk_weights.to(torch.float32).contiguous()
            if use_w4a8 and hasattr(
                torch.ops._rocm_C, "mxfp4_moe_prefill_w4a8_gfx906"
            ):
                sorted_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size(topk_ids_i32, 8, w1_p.shape[0])
                )
                return torch.ops._rocm_C.mxfp4_moe_prefill_w4a8_gfx906(
                    x.contiguous(),
                    w1_p,
                    w1_s,
                    w2_p,
                    w2_s,
                    topk_w_f32,
                    sorted_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_ids_i32.shape[1],
                    8,
                    float(self.clamp_scale),
                )
            return torch.ops._rocm_C.mxfp4_moe_decode_gfx906(
                x.contiguous(),
                w1_p,
                w1_s,
                w2_p,
                w2_s,
                topk_ids_i32,
                topk_w_f32,
                float(self.clamp_scale),
            )

        out_f32 = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float32, device=x.device
        )
        if num_tokens == 0:
            return out_f32.to(x.dtype)

        active_experts = torch.unique(topk_ids).tolist()
        for e in active_experts:
            if e < 0 or e >= w1_p.shape[0]:
                continue
            tok_idx, slot_idx = torch.where(topk_ids == e)
            if tok_idx.numel() == 0:
                continue
            w1 = dequantize_mxfp4_block32(w1_p[e], w1_s[e], out_dtype=x.dtype)
            h = F.linear(x[tok_idx], w1)
            h = clamped_relu2(h, self.clamp_scale)
            w2 = dequantize_mxfp4_block32(w2_p[e], w2_s[e], out_dtype=x.dtype)
            y = F.linear(h, w2)
            w = topk_weights[tok_idx, slot_idx].float().unsqueeze(-1)
            out_f32.index_add_(0, tok_idx, y.float() * w)
        return out_f32.to(x.dtype)


class Gfx906Mxfp4Config(QuantizationConfig):
    """Quantization config for Mistral Large 5 on gfx906 (Stage-1 bring-up)."""

    def __init__(self, clamp_scale: float = 16.0) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale

    def get_name(self) -> str:
        return "gfx906_mxfp4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "Gfx906Mxfp4Config":
        return cls(clamp_scale=float(config.get("clamp_scale", 16.0)))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if hasattr(layer, "num_experts") or "experts" in prefix:
            return Gfx906Mxfp4MoEMethod(clamp_scale=self.clamp_scale)
        return UnquantizedLinearMethod()
