# SPDX-License-Identifier: Apache-2.0
"""gfx906 mHC pre-op variants: the reference pre-GEMM is pathological on MI50.

`mhc_pre_torch` starts with ``torch.matmul(x, fn.t())`` where ``x`` is
``(T, hc_mult*hidden)`` fp32 and ``fn`` is ``(mix_hc, hc_mult*hidden)`` fp32 -- for
GLM-5.3-Flash that is ``(T, 16384) @ (16384, 24)``. ``fn.t()`` is a *transposed
view*, and skinny fp32 matmul on this build runs it at 6.6 GB/s against a device
that sustains 758 GB/s on a plain copy: 240 us to read 1.57 MB, where the ideal is
about 2 us (docs/gfx906/FINDINGS-mhc-preop-pathological-gemm.md). Each decoder
layer runs mHC pre twice (``hc_attn_fn`` and ``hc_ffn_fn``) and neither weight is
TP-sharded, so 45 layers cost 90 x 240 us = 21.6 ms of every decode step for what
should be ~2 ms.

OFF BY DEFAULT. ``VLLM_GFX906_MHC_PRE_OP`` selects:

    "" / unset   the reference path: matmul(x, fn.t())  -- 240 us/call
    "tcontig"    weight cached (K, M) contiguous        --  51 us/call,  4.7x
    "reduce"     (fnT * x.unsqueeze(-1)).sum(1)         --  25 us/call,  9.7x

Numerics: all three are fp32 in / fp32 out, but they are different kernels with
different summation order, so results differ by ~4e-4 absolute on a magnitude ~6
quantity (relative ~6e-5). That is small but NOT free on a 45-layer recurrent
residual mix, and it must be cleared by the fixed-text logprob gate
(FINDINGS-hc-iters-numerics.md, boot-to-boot floor 0.04-0.09 nats mean) before any
serving use. Do not promote on speed alone -- this file exists because speed alone
was assumed twice already.

Measured alternatives that are WORSE, recorded so nobody retries them:
    matmul(fn, x.t())              3430 us at T=1 (operand swap is not a fix)
    matmul(x16, fn16.t())           813 us (fp16 weights are slower, not faster)
    matmul(x16, fn16T)             2048 us
"""

from __future__ import annotations

import os
import torch

_MODES = ("", "tcontig", "reduce")
_logged = False
# Cached (K, M) contiguous copies of `fn`, keyed by tensor identity.
#
# Weights are loaded once and frozen before the first forward, but a loader may
# either copy in place (bumps _version) or swap storage (changes data_ptr), so the
# entry records both and rebuilds when either moves. Keying on id() alone would
# happily serve a stale copy after an id reuse.
_kmajor_cache: dict[int, tuple[int, int, torch.Size, torch.Tensor]] = {}


def pre_op_mode() -> str:
    """Selected variant, or "" for the reference path (fully inert)."""
    mode = os.environ.get("VLLM_GFX906_MHC_PRE_OP", "").strip().lower()
    if mode not in _MODES:
        raise ValueError(
            f"VLLM_GFX906_MHC_PRE_OP={mode!r} is not one of {_MODES}")
    return mode


def fn_kmajor(fn: torch.Tensor) -> torch.Tensor:
    """``fn`` (M, K) stored (K, M) and contiguous, built once per weight."""
    key = id(fn)
    ptr, ver = fn.data_ptr(), fn._version
    hit = _kmajor_cache.get(key)
    if hit is not None and hit[0] == ptr and hit[1] == ver and hit[2] == fn.shape:
        return hit[3]
    # The entry holds a reference to `fn` itself: without that, fn can be freed,
    # a different tensor can land at the same id(), and the ptr/version check above
    # would then be comparing a fresh object's numbers and pass.
    t = fn.detach().t().contiguous()
    _kmajor_cache[key] = (ptr, ver, fn.shape, t, fn)
    return t


def pre_mixes(x: torch.Tensor, fn: torch.Tensor,
              mode: str | None = None) -> torch.Tensor:
    """``x @ fn.t()`` computed the way this GPU actually wants.

    ``x`` is ``(T, K)`` fp32 and ``fn`` is ``(M, K)`` fp32; the result is
    ``(T, M)`` fp32 either way, so callers downstream (sigmoid / softmax /
    Sinkhorn) are untouched.
    """
    mode = pre_op_mode() if mode is None else mode
    if not mode:
        # Reference path: not one extra operation when the flag is off.
        return torch.matmul(x, fn.t())
    if mode == "tcontig":
        return torch.matmul(x, fn_kmajor(fn))
    # "reduce": no GEMM library at all -- a broadcast multiply and a reduction.
    # Cheapest at T=1 and the only variant that keeps summation in Triton-visible
    # eager ops, at the cost of a (T, K, M) fp32 temporary (1.57 MB at T=1).
    return (fn_kmajor(fn) * x.unsqueeze(-1)).sum(1)


def describe() -> str:
    mode = pre_op_mode()
    return {
        "": "reference matmul(x, fn.t()) -- 240 us/call on MI50",
        "tcontig": "weight cached (K,M) contiguous -- 51 us/call, 4.7x",
        "reduce": "elementwise multiply + reduction -- 25 us/call, 9.7x",
    }[mode]


def log_once(logger) -> None:
    global _logged
    if _logged:
        return
    _logged = True
    if not pre_op_mode():
        return
    logger.warning(
        "[gfx906-mhc] pre-op variant ACTIVE: %s. NUMERICS: fp32 summation order "
        "changes (~4e-4 absolute on mixes). Clear it with the fixed-text logprob "
        "gate before serving use, not on speed. See "
        "docs/gfx906/FINDINGS-mhc-preop-pathological-gemm.md", describe())


def cache_info() -> int:
    """Test/introspection hook: how many weights are cached."""
    return len(_kmajor_cache)


def reset_cache() -> None:
    """Test hook."""
    _kmajor_cache.clear()
    global _logged
    _logged = False
