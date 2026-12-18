# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.distributed

from vllm.gfx906_ablate import on as _ablate_on

from .parallel_state import get_tp_group


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    if _ablate_on("ar"):
        # Marginal-cost seam for the TP=8 collective tax (VLLM_GFX906_ABLATE=ar):
        # RCCL never sees the tensor, so whatever the step pays in all-reduce --
        # kernel, PCIe transfer, and the inter-rank rendezvous stall -- is gone.
        # A CLONE, deliberately: returning `input_` itself would let the caller's
        # in-place bias add scribble over a producer buffer that is graph-static
        # under FULL_DECODE_ONLY capture. Cost of the clone (~24 KB at M=3) is
        # subtracted from the measured saving, i.e. this arm UNDERSTATES the
        # collective cost by a little. See vllm/gfx906_ablate.py.
        return input_.clone()
    return get_tp_group().all_reduce(input_)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_tp_group().all_gather(input_, dim)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Reduce-Scatter the input tensor across model parallel group."""
    return get_tp_group().reduce_scatter(input_, dim)


def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    return get_tp_group().gather(input_, dst, dim)


def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)
