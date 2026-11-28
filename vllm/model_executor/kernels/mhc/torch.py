# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging

import torch

from vllm import gfx906_ablate as _ablate
from vllm import gfx906_mhc

from . import triton_native as _tri

_logger = logging.getLogger(__name__)


def mhc_pre_delayed_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference for mHC pre using coefficients from the previous sublayer."""
    hc_mult = residual.shape[1]
    x = (residual.flatten(1) if x is None else x).float()
    # `x @ fn.t()` is a pathological skinny fp32 GEMM on gfx906 (6.6 GB/s); see
    # vllm/gfx906_mhc.py. Inert unless VLLM_GFX906_MHC_PRE_OP is set.
    gfx906_mhc.log_once(_logger)
    mixes = gfx906_mhc.pre_mixes(x, fn) * torch.rsqrt(
        x.square().mean(-1, keepdim=True) + rms_eps)
    pre = (
        torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_pre_eps
    )
    post = (
        torch.sigmoid(
            mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        )
        * hc_post_mult_value
    )
    comb = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult) * hc_scale[2]
    comb = comb + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    layer_input = (
        residual[:, 0]
        if pre_mix is None
        else (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
    )
    return post.unsqueeze(-1), comb, layer_input, pre


def mhc_pre_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass for mHC pre block.

    Args:
        residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16 or
            torch.float16 (the activation dtype; everything below accumulates
            in fp32 and returns ``layer_input`` in the same dtype)
        fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
        hc_scale: shape (3,), dtype torch.float32
        hc_base: shape (hc_mult3,), dtype torch.float32
        rms_eps: RMS normalization epsilon
        hc_pre_eps: pre-mix epsilon
        hc_sinkhorn_eps: sinkhorn epsilon
        hc_post_mult_value: post-mix multiplier value
        sinkhorn_repeat: number of sinkhorn iterations
        n_splits: split-k factor;

    Returns:
        post_mix: shape (..., hc_mult), dtype torch.float32
        comb_mix: shape (..., hc_mult, hc_mult), dtype torch.float32
        layer_input: shape (..., hidden_size), dtype residual.dtype

    """
    # Fused Triton pre (VLLM_GFX906_MHC_TRITON=1): replaces the ~75 tiny ops of
    # the Sinkhorn/mix region with two launches. Dispatched HERE rather than in
    # layers/mhc.py so there is exactly one place where "which mHC pre ran" is
    # decided -- the same reason the ablation seams live in this function.
    if _tri.USE_TRITON_MHC_PRE:
        ok, why = _tri.triton_pre_available(
            residual, fn, sinkhorn_repeat, n_splits)
        if ok:
            # The sub-region seams below live in THIS function. If a seam were
            # armed while Triton is on, the seam would report "that region cost
            # 0 ms" for a region that never executed -- so the combination is
            # refused loudly instead of measured quietly.
            if _ablate.on("mhc_pre_gemm") or _ablate.on("mhc_mixes") \
                    or _ablate.on("mhc_layer_in"):
                _logger.warning(
                    "gfx906 mHC: VLLM_GFX906_MHC_TRITON is on, so the mHC "
                    "sub-region ablation seams are INERT for this call. Do not "
                    "read a 0 ms delta as 'that region is free'.")
            return _tri.mhc_pre_native_triton(
                residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, n_splits)
        # getattr, not a direct call: vLLM's logger has warning_once, but a stdlib logging.Logger does
        # not, and this is the one line that tells a reader "you just timed the WRONG path". It must not
        # be able to die with AttributeError on its way to saying so -- under a plain logger (tests, any
        # entry point that does not go through vllm's logger factory) it did exactly that, which is how
        # bench_mhc_sinkhorn.py came to publish torch-path numbers as if they described the fused kernel.
        getattr(_logger, "warning_once", _logger.warning)(
            "gfx906 mHC: VLLM_GFX906_MHC_TRITON=1 but the fused path is not "
            "applicable (%s); running the PyTorch reference instead, so any "
            "timing from this run is NOT the fused path's.", why)

    # Validate shapes. The activation dtype is BF16 on the targets this model
    # was developed on, but fp16 on devices without native BF16 (gfx906); the
    # math below is dtype-generic (fp32 accumulation, out dtype = residual).
    assert residual.dtype in (torch.bfloat16, torch.float16)
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2

    hc_hidden_size = hc_mult * hidden_size
    assert fn.shape[0] == hc_mult3
    assert fn.shape[1] == hc_hidden_size
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)

    outer_shape = residual.shape[:-2]

    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    fn_flat = fn

    if _ablate.on("mhc_pre_gemm"):
        # Deletes the skinny fp32 GEMM AND the fp32 residual cast and the sqrsum
        # reduction that feed it. They are not separable: `x` exists only as this
        # GEMM's operand, so pricing "the GEMM" without the cast would leave the
        # cast's cost attributed to nothing. Everything downstream (mixes, Sinkhorn,
        # layer_input, post) still runs on a constant `mixes`, so the delta vs
        # baseline is this region's marginal cost and nothing else.
        mixes = torch.zeros(num_tokens, hc_mult3, dtype=torch.float32,
                            device=residual.device)
    else:
        x = residual_flat.view(num_tokens, hc_mult * hidden_size).to(torch.float32)
        # Same pathological skinny fp32 GEMM as mhc_pre_delayed_torch: this is the one
        # the gfx906 fallback actually executes, twice per decoder layer, at 240 us a
        # call. Inert unless VLLM_GFX906_MHC_PRE_OP is set (vllm/gfx906_mhc.py).
        gfx906_mhc.log_once(_logger)
        mixes = gfx906_mhc.pre_mixes(x, fn_flat)
        sqrsum = x.square().sum(dim=-1, keepdim=True)
        mixes = mixes * torch.rsqrt(sqrsum / (hc_mult * hidden_size) + rms_eps)

    if _ablate.on("mhc_mixes"):
        # The per-token slice/scale/bias plus sigmoid x2 and softmax that turn
        # `mixes` into pre/post/comb. Constants keep every downstream op shape- and
        # finiteness-correct (comb must stay row-stochastic-ish for Sinkhorn not to
        # produce inf). The Sinkhorn loop deliberately STILL RUNS on these constants,
        # so this prices the mixes alone; pass `mhc_mixes,mhc_sinkhorn` for both.
        pre_mix = torch.ones(num_tokens, hc_mult, dtype=torch.float32,
                             device=residual.device)
        post_mix = torch.full((num_tokens, hc_mult), float(hc_post_mult_value),
                              dtype=torch.float32, device=residual.device)
        comb_mix = torch.full((num_tokens, hc_mult, hc_mult), 1.0 / hc_mult,
                              dtype=torch.float32, device=residual.device)
    else:
        pre_logits = mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
        pre_mix = torch.sigmoid(pre_logits) + hc_pre_eps

        post_logits = (
            mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        )
        post_mix = torch.sigmoid(post_logits) * hc_post_mult_value

        comb_logits = mixes[:, 2 * hc_mult :].view(
            num_tokens, hc_mult, hc_mult
        ) * hc_scale[2] + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)
        comb_mix = torch.softmax(comb_logits, dim=-1) + hc_sinkhorn_eps
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    if _ablate.on("mhc_layer_in"):
        # A VIEW, not a kernel: selecting one residual lane costs nothing on the
        # host, so the whole fp32 cast of the residual, the elementwise scale and
        # the hc_mult-way reduction are all attributed to this seam. It is a view
        # on purpose -- if it allocated, the delta would understate the deleted work
        # by the cost of the replacement.
        layer_input = residual_flat[:, 0]
    else:
        layer_input = torch.sum(
            pre_mix.unsqueeze(-1) * residual_flat.to(torch.float32), dim=1
        ).to(residual.dtype)
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def mhc_post_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    if _ablate.on("mhc_post"):
        # Deletes the hc_mult x hc_mult einsum over the residual stack and the
        # post-mix outer-product add. The replacement is a memset, which is a real
        # (small) kernel, so this arm's delta is a LOWER bound on the post cost.
        return torch.zeros_like(residual)
    mixed_residual = torch.einsum(
        "...ij,...ih->...jh",
        comb_res_mix.to(torch.float32),
        residual.to(torch.float32),
    )
    post_term = post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
    return (mixed_residual + post_term).to(residual.dtype)
