# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

# Triton JIT arguments and return values use Triton's JIT-time types.
# ruff: noqa: ANN001, ANN202


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    output_ptr: tl.tensor,
    decay_token_stride: tl.tensor,
    numel: tl.tensor,
    lower_bound: tl.tensor,
    heads: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel
    token = offsets // heads
    head = offsets % heads
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask)
    a_log = tl.load(a_log_ptr + head, mask=mask)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask)
    x = decay.to(tl.float32) + dt_bias.to(tl.float32)
    # As FLA's fused gating: F.softplus, linear above its default threshold.
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log.to(tl.float32)) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


@triton.jit
def _gdp_gates_kernel(
    decay_ptr,
    decay_s0,
    decay_s1,
    beta_ptr,
    beta_s0,
    beta_s1,
    beta_s2,
    a_log_ptr,
    dt_bias_ptr,
    g_ptr,
    g_s0,
    g_s1,
    beta_out_ptr,
    bo_s0,
    bo_s1,
    bo_s2,
    num_rows,
    lower_bound,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    mask = row < num_rows
    token = row // HEADS
    head = row % HEADS
    decay = tl.load(
        decay_ptr + token * decay_s0 + head * decay_s1, mask=mask, other=0.0
    ).to(tl.float32)
    a_log = tl.load(a_log_ptr + head, mask=mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask, other=0.0).to(tl.float32)
    x = decay + dt_bias
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g = tl.maximum(-tl.exp(a_log) * softplus, lower_bound)
    tl.store(g_ptr + token * g_s0 + head * g_s1, g, mask=mask)
    for u in tl.static_range(UPDATES):
        b = tl.load(
            beta_ptr
            + token * beta_s0
            + head * beta_s1
            + u * beta_s2,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            beta_out_ptr
            + token * bo_s0
            + head * bo_s1
            + u * bo_s2,
            tl.sigmoid(b),
            mask=mask,
        )


def gdp_gates(
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GDN log decays and update strengths in one Triton kernel."""
    assert decay.ndim == 2 and decay.stride(-1) == 1
    assert beta_logits.ndim == 3
    num_tokens, heads = decay.shape
    updates = beta_logits.shape[2]
    assert beta_logits.shape[:2] == decay.shape
    assert a_log.shape == dt_bias.shape == (heads,)
    device = decay.device
    g = torch.empty((num_tokens, heads), dtype=torch.float32, device=device)
    beta = torch.empty(
        (num_tokens, heads, updates), dtype=torch.float32, device=device
    )
    if num_tokens == 0:
        return g, beta
    _gdp_gates_kernel[(num_tokens * heads,)](
        decay,
        decay.stride(0),
        decay.stride(1),
        beta_logits,
        beta_logits.stride(0),
        beta_logits.stride(1),
        beta_logits.stride(2),
        a_log,
        dt_bias,
        g,
        g.stride(0),
        g.stride(1),
        beta,
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        num_tokens * heads,
        float("-inf") if lower_bound is None else float(lower_bound),
        HEADS=heads,
        UPDATES=updates,
        num_warps=1,
    )
    return g, beta


def bounded_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    """`compute_log_decay` with a lower bound, in one kernel instead of one per op.

    Args:
        a_log: [heads] log decay base parameter.
        decay: [tokens, heads] decay logits; tokens may be strided, e.g. when
            `decay` is a slice of a fused projection.
        dt_bias: [heads] decay bias parameter.
        lower_bound: minimum clamped log decay value.

    Returns:
        The float32 log decays, [tokens, heads].

    """
    assert decay.ndim == 2 and decay.stride(1) == 1, (
        f"Expected [tokens, heads] logits with contiguous heads, got "
        f"{decay.shape=} {decay.stride()=}"
    )
    heads = decay.shape[1]
    assert a_log.shape == dt_bias.shape == (heads,), (
        f"Expected [{heads}] decay parameters, got {a_log.shape=} {dt_bias.shape=}"
    )
    output = torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
    if not decay.numel():
        return output
    block_size = 1024
    _bounded_log_decay_kernel[(cdiv(decay.numel(), block_size),)](
        decay,
        a_log,
        dt_bias,
        output,
        decay.stride(0),
        decay.numel(),
        lower_bound,
        heads,
        block_size,
    )
    return output
