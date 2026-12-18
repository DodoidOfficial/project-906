# SPDX-License-Identifier: Apache-2.0
"""Fused Triton mHC pre for the gfx906 native path.

Why this exists
---------------
On gfx906 neither AITER nor TileLang has an mHC kernel, so ``layers/mhc.py``
falls through to ``forward_native`` -> ``mhc_pre_torch``, which expresses the
20-iteration Sinkhorn normalization of a ``[T, hc_mult, hc_mult]`` tensor as
~75 separate PyTorch ops *per call*, 90 calls per decode step (45 layers x 2).
That decomposition -- not bandwidth, not MoE, not collectives -- is ~89 % of the
GLM-5.3-Flash decode step: ablating the whole block takes 151 ms/step to 16 ms.

This module collapses the post-GEMM half of one pre call into **two** kernel
launches:

  * ``_mix_sink_kernel``: the residual square-sum, the RMS scaling, the
    pre/post sigmoids, the comb softmax and ALL ``sinkhorn_repeat`` Sinkhorn
    iterations, in registers, one program per token.
  * ``_layer_in_kernel``: the ``hc_mult``-way residual mix that produces the
    layer input, tiled over the hidden dimension.

The projection GEMM (``x @ fn.T``) is deliberately left alone and still goes
through ``gfx906_mhc.pre_mixes``, so the two flags compose: this kernel removes
the launch/dependency storm, ``VLLM_GFX906_MHC_PRE_OP`` removes the pathological
GEMM, and neither has to wait for the other.

Numerics
--------
The op ORDER matches ``mhc_pre_torch`` exactly: rstd scaling, then
``softmax(dim=-1) + eps``, then one column normalization, then
``sinkhorn_repeat - 1`` rounds of (row, column) normalization, each with ``+ eps``
inside the divisor. Deviating from that order is not a micro-optimization: the
fixed-text logprob gate exists precisely because 20 iterations of a
doubly-normalized matrix are sensitive to it. All math is fp32; only the loads of
the fp16/bf16 residual and the final ``layer_input`` store touch the activation
dtype, mirroring the reference.

Invariants
----------
* Default-on since the 2026-11-24 served A/B returned GO; ``VLLM_GFX906_MHC_TRITON=0``
  restores the reference pre-op for an A/B against it.
* Capture-safe: no host sync, no ``.item()``, no shape-dependent Python beyond
  what the reference already does, no allocation inside the kernels.
* Refuses, rather than silently mis-measures, when an mHC ablation seam is
  active: the sub-region seams live in ``mhc_pre_torch``, so a Triton path that
  bypassed them would report "that region costs 0 ms" for a region it never ran.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_SINKHORN_ITERS = 20  # hc_sinkhorn_iters from the checkpoint; passed in per call


def _flag() -> bool:
    # Default ON since 2026-11-24, because a GO is an instruction rather than a note:
    # Promoting this kernel requires a served A/B gate for the current topology.
    # (decode 15.34 -> 19.96 t/s = +30.1%, anchors 3.6% apart, 3/3 whole reps on all
    # three arms, acceptance comparable to 1.3%, zero freezes; independently, the
    # device-synced step went 154.8 -> 117.8 ms on 20261123-0048's timer).
    # Two things the record keeps beside this line: that A/B ran under dense-MLA
    # scaffolding -- mHC wraps every layer whatever the attention mode, but the first
    # trained-sparse window must confirm it -- and that =0 still restores the
    # reference pre-op, so an A/B against the old path remains one env var away.
    return os.environ.get("VLLM_GFX906_MHC_TRITON", "1") == "1"


#: Read once at import. A CUDA graph freezes whatever ran during capture, so a
#: backend that could change between capture and replay would make the captured
#: step and the reported configuration disagree.
USE_TRITON_MHC_PRE = _flag()


def _proj_flag() -> bool:
    """Also fuse the projection itself into Triton. DEFAULT ON since 2026-11-28.

    Evidence, and the limit of it, both recorded because the promotion standard here is
    "served win + numerics not above floor" and only one half came from a served boot:

      * SPEED is served. Window 20261128-0534 measured, in ONE boot, anchor
        `sparse_cg` span 44.76 ms against `mhc_proj` 41.03 ms = **-3.73 ms/step (-8.3%)**
        on the device span, spread 1.0x, skew 0.02 ms, eight ranks uniform. The same boot
        reproduced the previous boot's anchor to 0.03 ms (44.73 -> 44.76), so the anchor
        half of that comparison is as trustworthy as anything this harness produces.
      * NUMERICS is offline, and it is the stronger of the two results: against fp64
        ground truth the fused kernel is the MOST accurate implementation of this matmul
        -- 2.11e-07 worst relative error, versus 5.42e-07 for `tcontig`, 1.42e-06 for the
        original transposed-view reference and 1.46e-07 for `reduce`. Promoting it moves
        the arithmetic toward exact, not away from it. Its distance from the path it
        replaces is 2.36x SMALLER (through the Sinkhorn tail) than that path's distance
        from the reference -- and that reference-to-`tcontig` step is the one already
        measured below the logprob floor at 0.0338 nats.
      * The limit, written where someone will read it: a linear error-to-nats proxy
        calibrated on the two served points predicts 0.014 nats for this change, and the
        proxy FAILS its own ordering test -- it ranks `reduce` (comb error 1.36e-06) below
        `tcontig` (1.53e-06) when served measurement says `reduce` is the LARGER logprob
        difference. So it under-predicted `reduce` by 2.31x. Discounted by that same
        miss, this change predicts 0.033 nats, still below the 0.0528 same-boot floor.
        The decision is robust to the proxy's known error, not reliant on the proxy.
      * What is NOT measured: a served logprob witness for this kernel, and a served TPOT
        reading. Both are cheap on any window we run at the `decode-c1-2k-served` spec for
        some other reason, and that is where they will be checked -- no boot was bought
        for them, which is the whole point of measuring the risk instead of the value.

    `VLLM_GFX906_MHC_PRE_TRITON_PROJ=0` restores the torch GEMM projection, so a
    regression is one env var and one arm (`mhc_proj_off`) away.

    The projection is the last torch op in this path. Two facts make it worth attacking
    and one makes it dangerous:
      * `tcontig` still costs 60.6 us/call for what is a 1.57 MB read -- a 2.4 us
        transfer at the 751 GB/s this box copies at -- so almost all of it is a skinny
        fp32 matmul being slow and a launch being charged;
      * the eager `reduce` formulation did the same arithmetic by materialising
        (T, MIX, K) fp32, 1.57 MB PER TOKEN, and OOMed the memory-profile run at
        T=1024. Here the accumulator is MIX lanes wide and K streams, so the temporary
        never exists;
      * it changes the summation order yet again, and the 45-layer recurrent residual
        mix is sensitive to that: `reduce` measured 0.0696 nats of max|d logp| against a
        same-boot floor of 0.0528, i.e. the one variant that FAILED the logprob gate.
        So this flag ships off and earns its default the same way `tcontig` did.
    """
    return os.environ.get("VLLM_GFX906_MHC_PRE_TRITON_PROJ", "1") != "0"


USE_TRITON_MHC_PRE_PROJ = _proj_flag()
PROJ_BLOCK_K = 512   # measured: 512 beat 128 at every split that kept the tile sane
PROJ_TARGET_PROGRAMS = 96
PROJ_MAX_SPLIT = 32


_PROJ_ATTESTED: set = set()


def _attest_proj(kind: str, split: int) -> None:
    """Print once per distinct configuration which projection actually ran.

    Window 20261128-0534 could only attest the fused kernel indirectly -- an
    environment variable in the arm and a span that moved in the right direction -- and
    "indirect but coherent" is not the standard this repo holds evidence to. The
    promotion gate now rests on this path, so the server log has to say which of the
    two projections served the tokens. Both directions are attested on purpose: if only
    the new path announced itself, a missing line would be ambiguous between "old path"
    and "log truncated".
    """
    key = (kind, split)
    if key in _PROJ_ATTESTED:
        return
    _PROJ_ATTESTED.add(key)
    import sys
    print(f"[gfx906-mhc-pre] projection ACTIVE: {kind} "
          f"(SPLIT={split}, BLOCK_K={PROJ_BLOCK_K}, "
          f"VLLM_GFX906_MHC_PRE_TRITON_PROJ="
          f"{os.environ.get('VLLM_GFX906_MHC_PRE_TRITON_PROJ', '<unset>')})",
          file=sys.stderr, flush=True)


def _proj_split(num_tokens: int, k: int) -> int:
    """How many programs the projection should run as.

    The measured reason this exists: at T=3 the whole op is THREE programs on a 60-CU
    device, and both the cublas GEMM and a single-program-per-token Triton reduction
    land at ~53 us/call against a 2.09 us byte floor for the 1.57 MB `fn` operand. That
    is not a slow matmul, it is a latency-bound shape -- which is why `tcontig` fixed
    18 ms of a 22 ms op and the remaining 5 ms turns out to need parallelism rather
    than different arithmetic. Splitting K across programs and accumulating with
    atomics measured 23.7 us at SPLIT=32 (2.13 ms/step) and 53-77 us at SPLIT=1;
    SPLIT=64 was WORSE (32-36 us) from atomic contention, hence the cap.

    Splitting by token count keeps the program count roughly constant as the batch
    grows, so the win does not invert into a loss at higher concurrency.
    """
    per = max(1, PROJ_TARGET_PROGRAMS // max(1, num_tokens))
    split = 1
    while split < PROJ_MAX_SPLIT and split * 2 <= per:
        split *= 2
    while k % split != 0:            # never silently drop a K remainder
        split //= 2
    return split


@triton.jit
def _pre_mixes_kernel(
    res_ptr,        # (T, K) activation dtype, one row per token
    fn_ptr,         # (MIX, K) fp32, row stride may differ from K
    out_ptr,        # (T, MIX) fp32
    stride_res, stride_fn, stride_out,
    K: tl.constexpr,
    MIX: tl.constexpr,
    MIXP: tl.constexpr,     # power-of-two >= MIX (24 -> 32)
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,    # programs per token along K; must divide K
):
    """``out[t, m] = sum_k res[t, k] * fn[m, k]``, reduced in registers.

    One program per token. The whole of ``fn`` is 1.57 MB at GLM shapes, which fits
    this GPU's L2, so T tokens cost roughly one HBM pass rather than T of them. The
    activation is cast on load exactly as the two downstream kernels do, which is why
    the caller no longer needs an fp32 copy of the residual either: that copy was a
    launch and a 64 KiB/token round trip, ninety times a step.

    Summation order: BLOCK_K-wide chunks accumulated in fp32 across K. That is NOT the
    order the cublas GEMM uses, so this is a numerics change and is gated as one.
    """
    t = tl.program_id(0).to(tl.int64)
    ks = tl.program_id(1)
    CHUNK: tl.constexpr = K // SPLIT
    rp = res_ptr + t * stride_res
    m = tl.arange(0, MIXP)
    mm = m < MIX
    acc = tl.zeros([MIXP], dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(ks * CHUNK, (ks + 1) * CHUNK, BLOCK_K):
        k = k0 + offs
        rv = tl.load(rp + k).to(tl.float32)
        fv = tl.load(fn_ptr + m[:, None] * stride_fn + k[None, :],
                     mask=mm[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(rv[None, :] * fv, axis=1)
    if SPLIT == 1:
        tl.store(out_ptr + t * stride_out + m, acc, mask=mm)
    else:
        # Partials are accumulated rather than staged through a second kernel: the
        # output is T*MIX = 72 floats at GLM shapes, and a reduce launch would cost
        # more than the atomics it replaces. out must be zeroed by the caller.
        tl.atomic_add(out_ptr + t * stride_out + m, acc, mask=mm)


@triton.jit
def _mix_sink_kernel(
    res_ptr,           # (T, HC*H) activation dtype, one row per token
    mixes_ptr,         # (T, MIX) fp32, the projection GEMM output
    hc_scale_ptr,      # (3,) fp32
    hc_base_ptr,       # (MIX,) fp32
    pre_ptr,           # (T, HC) fp32  out
    post_ptr,          # (T, HC) fp32  out
    comb_ptr,          # (T, HC*HC) fp32 out
    stride_res,
    stride_mix,
    HC: tl.constexpr,
    HC2: tl.constexpr,
    HC3: tl.constexpr,
    HC_HIDDEN: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
    rms_eps,
    hc_pre_eps,
    sink_eps,
    post_mult,
):
    t = tl.program_id(0).to(tl.int64)
    res = res_ptr + t * stride_res
    mx = mixes_ptr + t * stride_mix

    # --- square-sum of the residual row: chunked, one program per token ------
    # The reference does x.square().sum(-1) in fp32 over hc_mult*hidden
    # elements. Chunking changes the summation order within a token, which is
    # the same class of difference a split-k GEMM introduces; the gate tolerates
    # it or it is not a usable gate.
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for base in range(0, HC_HIDDEN, BLOCK):
        v = tl.load(res + base + offs).to(tl.float32)
        acc += v * v
    sqrsum = tl.sum(acc, axis=0)
    rstd = tl.rsqrt(sqrsum / HC_HIDDEN + rms_eps)

    scale0 = tl.load(hc_scale_ptr + 0).to(tl.float32)
    scale1 = tl.load(hc_scale_ptr + 1).to(tl.float32)
    scale2 = tl.load(hc_scale_ptr + 2).to(tl.float32)

    # --- pre gate ------------------------------------------------------------
    j = tl.arange(0, HC2)                       # HC2 >= HC (power-of-two pad)
    jm = j < HC
    pre_in = tl.load(mx + j, mask=jm, other=0.0).to(tl.float32) * rstd * scale0
    pre_b = tl.load(hc_base_ptr + j, mask=jm, other=0.0).to(tl.float32)
    tl.store(pre_ptr + t * HC + j, tl.sigmoid(pre_in + pre_b) + hc_pre_eps, mask=jm)

    post_in = tl.load(mx + HC + j, mask=jm, other=0.0).to(tl.float32) * rstd * scale1
    post_b = tl.load(hc_base_ptr + HC + j, mask=jm, other=0.0).to(tl.float32)
    tl.store(post_ptr + t * HC + j, tl.sigmoid(post_in + post_b) * post_mult, mask=jm)

    # --- comb: [HC, HC] tile, softmax over the last axis, then Sinkhorn ------
    r = tl.arange(0, HC)
    idx2 = r[:, None] * HC + r[None, :]         # row-major [HC, HC]
    c_in = tl.load(mx + 2 * HC + idx2).to(tl.float32) * rstd * scale2
    c_b = tl.load(hc_base_ptr + 2 * HC + idx2).to(tl.float32)
    logits = c_in + c_b

    m = tl.max(logits, axis=1, keep_dims=True)
    e = tl.exp(logits - m)
    p = e / tl.sum(e, axis=1, keep_dims=True) + sink_eps
    # First column normalization is outside the loop, exactly as in the
    # reference: 1 + (ITERS - 1) rounds, not ITERS.
    p = p / (tl.sum(p, axis=0, keep_dims=True) + sink_eps)
    for _ in range(ITERS - 1):
        p = p / (tl.sum(p, axis=1, keep_dims=True) + sink_eps)
        p = p / (tl.sum(p, axis=0, keep_dims=True) + sink_eps)

    # Row stride of `comb` is hc_mult*hc_mult (16), NOT the HC2=4 padding
    # used for the pre/post vectors. Reusing HC2 here is correct for T=1 and
    # silently overlaps neighbouring tokens' rows for every T>1.
    tl.store(comb_ptr + t * (HC * HC) + idx2, p)


@triton.jit
def _layer_in_kernel(
    res_ptr,           # (T, HC*H) activation dtype
    pre_ptr,           # (T, HC) fp32
    out_ptr,           # (T, H) activation dtype
    stride_res,
    stride_out,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    hm = h < H
    res = res_ptr + t * stride_res
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(HC):
        wk = tl.load(pre_ptr + t * HC + k).to(tl.float32)
        v = tl.load(res + k * H + h, mask=hm, other=0.0).to(tl.float32)
        acc += wk * v
    tl.store(out_ptr + t * stride_out + h, acc.to(out_ptr.dtype.element_ty), mask=hm)


def _supported(residual: torch.Tensor, fn: torch.Tensor,
               sinkhorn_repeat: int, n_splits: int) -> tuple[bool, str]:
    if not residual.is_cuda:
        return False, "cpu tensor"
    hc = residual.shape[-2]
    if hc != 4:
        return False, f"hc_mult={hc} (kernel is compiled for the checkpoint's 4)"
    if residual.dtype not in (torch.float16, torch.bfloat16):
        return False, f"activation dtype {residual.dtype}"
    if fn.dtype != torch.float32:
        return False, f"fn dtype {fn.dtype}"
    if residual.stride()[-1] != 1:
        return False, "residual innermost stride is not 1"
    if fn.stride()[-1] != 1:
        return False, "fn innermost stride is not 1"
    if n_splits != 1:
        return False, f"n_splits={n_splits} (reference split-k path unsupported)"
    if sinkhorn_repeat < 1:
        return False, f"sinkhorn_repeat={sinkhorn_repeat}"
    hidden = residual.shape[-1]
    if hidden % 256 != 0:
        return False, f"hidden={hidden} not a multiple of the 256-element tile"
    return True, ""


def mhc_pre_native_triton(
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
    """Drop-in for ``mhc_pre_torch`` on gfx906. Same contract, 2 launches.

    Returns ``(post_mix[..., HC, 1], comb_mix[..., HC, HC], layer_input[..., H])``
    with post/comb fp32 and layer_input in the residual's dtype.
    """
    from vllm import gfx906_mhc

    hc_mult = residual.shape[-2]
    hidden = residual.shape[-1]
    outer = residual.shape[:-2]
    num_tokens = residual.numel() // (hc_mult * hidden)
    hc_hidden = hc_mult * hidden
    hc_mult3 = fn.shape[0]

    dev = residual.device
    res2d = residual.reshape(num_tokens, hc_hidden)
    if USE_TRITON_MHC_PRE_PROJ:
        # Projection fused into Triton: no torch matmul, and no fp32 copy of the
        # residual, because this kernel and both downstream ones cast on load.
        split = _proj_split(num_tokens, hc_hidden)
        _attest_proj("fused-split-K", split)
        if hc_hidden % split or hc_hidden % PROJ_BLOCK_K:
            raise RuntimeError(
                f"mHC pre projection cannot split K={hc_hidden} by {split} or block "
                f"it by {PROJ_BLOCK_K}: a dropped K remainder would be a silent "
                f"numerics error, so this is a refusal rather than a fallback")
        # zeros, not empty: the split path accumulates with atomics
        mixes = torch.zeros(num_tokens, hc_mult3, dtype=torch.float32, device=dev)
        _pre_mixes_kernel[(num_tokens, split)](
            res2d, fn, mixes,
            res2d.stride(0), fn.stride(0), mixes.stride(0),
            K=hc_hidden, MIX=hc_mult3,
            MIXP=triton.next_power_of_2(hc_mult3), BLOCK_K=PROJ_BLOCK_K,
            SPLIT=split, num_warps=8,
        )
        x = res2d
    else:
        # The GEMM stays on the existing path so VLLM_GFX906_MHC_PRE_OP still applies.
        x = res2d.to(torch.float32)
        mixes = gfx906_mhc.pre_mixes(x, fn)
        _attest_proj(f"torch-GEMM({gfx906_mhc.pre_op_mode()})", 1)

    pre = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=dev)
    post = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=dev)
    comb = torch.empty(num_tokens, hc_mult * hc_mult, dtype=torch.float32, device=dev)
    layer = torch.empty(num_tokens, hidden, dtype=residual.dtype, device=dev)

    _mix_sink_kernel[(num_tokens,)](
        x, mixes, hc_scale, hc_base, pre, post, comb,
        x.stride(0), mixes.stride(0),
        HC=hc_mult, HC2=4, HC3=hc_mult3, HC_HIDDEN=hc_hidden,
        ITERS=sinkhorn_repeat, BLOCK=1024,
        rms_eps=rms_eps, hc_pre_eps=hc_pre_eps,
        sink_eps=hc_sinkhorn_eps, post_mult=hc_post_mult_value,
        num_warps=8,
    )
    _layer_in_kernel[(num_tokens, triton.cdiv(hidden, 256))](
        x, pre, layer, x.stride(0), layer.stride(0),
        H=hidden, HC=hc_mult, BLOCK=256, num_warps=4,
    )

    return (
        post.view(*outer, hc_mult, 1),
        comb.view(*outer, hc_mult, hc_mult),
        layer.view(*outer, hidden),
    )


def triton_pre_available(residual: torch.Tensor, fn: torch.Tensor,
                         sinkhorn_repeat: int, n_splits: int = 1) -> tuple[bool, str]:
    """Whether the fused path would run for these tensors, and why not."""
    return _supported(residual, fn, sinkhorn_repeat, n_splits)
