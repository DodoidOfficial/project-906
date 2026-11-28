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

Every figure above is priced at a DECODE row count (T=1..3) and means nothing at
prefill row counts: `reduce` additionally holds a (T, K, M) temporary, so above ~42 rows
it becomes the `tcontig` GEMM rather than OOMing the boot. See
REDUCE_MAX_TRANSIENT_BYTES for the window that found that.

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

# Promoted 2026-11-28 from window 20261128-0337: c=1, 2k, graphed decode, span
# 61.63 -> 44.73 ms (-16.90, predicted -16.84 offline), TPOT 33.36 -> 25.63, acceptance
# flat (2.113 -> 2.116), text identical, and max|dlogp| 0.0338 nats AGAINST A SAME-BOOT
# FLOOR of 0.0528 measured on the byte-identical sparse_cg_drift leg -- i.e. below what
# this harness can resolve, which is as close to "no numerics change" as we can measure.
# `reduce` is NOT promoted: it is faster again (42.91 ms) but its 0.0696 nats is ABOVE
# that floor and its win is shape-conditional -- the byte cap makes it fall back to this
# same GEMM above ~42 rows/step, so as a default it would make numerics a function of
# batch size while the speed win evaporates at concurrency.
_PROMOTED_MODE = "tcontig"
_logged = False

# Why `reduce` needs a cap, and why that cap is not a performance tuning knob.
#
# `reduce` has no GEMM in it, which is exactly why it beats the transposed matmul at
# decode shapes. It also materialises (T, K, M) fp32 -- K*M*4 bytes PER TOKEN, 1.5 MiB
# per token at GLM's (16384, 24). So it costs 4.5 MiB at decode T=3 and 1.5 GiB at the
# T=1024 the memory-profile run hands it, which is how window 20261128-0047 died twice
# on boot with `torch.OutOfMemoryError: Tried to allocate 1.50 GiB` while the same mode
# measured 4.12 ms/step offline at T=3. The comment here used to read "(T, K, M) fp32
# temporary (1.57 MB at T=1)": the mechanism was documented at the only shape anybody
# had priced it at, and nobody multiplied by the T that prefill brings.
#
# So cap it on predicted bytes and fall back to the GEMM above the cap. The win is a
# decode lever, so it keeps the win; prefill keeps the shape it always had. 64 MiB is
# ~42 rows at GLM's shape -- well above any decode batch (c=1 with MTP k=2 is 3 rows)
# and four orders of magnitude below what prefill asks for.
REDUCE_MAX_TRANSIENT_BYTES = 64 << 20
_REDUCE_CAP_DEFAULT = REDUCE_MAX_TRANSIENT_BYTES
_fallback_stats = {"count": 0, "max_bytes": 0, "max_rows": 0}
_warned_cap = False
# Cached (K, M) contiguous copies of `fn`, keyed by tensor identity.
#
# Weights are loaded once and frozen before the first forward, but a loader may
# either copy in place (bumps _version) or swap storage (changes data_ptr), so the
# entry records both and rebuilds when either moves. Keying on id() alone would
# happily serve a stale copy after an id reuse.
_kmajor_cache: dict[int, tuple[int, int, torch.Size, torch.Tensor]] = {}
_attested: set[str] = set()


_LIVE_SEAM: object = None  # lazily resolved; False means "no seam in this build"


def _live_mode() -> str | None:
    """A live override from /dev/shm, if one is configured. None means "no opinion".

    Exists so ONE eager boot can score every pre-op variant against one weight load
    (boot cost is what makes an mHC A/B expensive; scoring three fixed texts takes
    seconds). Like the Sinkhorn-iteration seam in `gfx906_ablate`, it cannot reach a
    captured CUDA graph -- graphs replay without executing Python -- so it can move
    numerics but never a graphed timing number. See `gfx906_ablate.mhc_pre_op_live`.
    """
    global _LIVE_SEAM
    if _LIVE_SEAM is None:
        try:
            from vllm.gfx906_ablate import mhc_pre_op_live as _f
            _LIVE_SEAM = _f
        except Exception:  # pragma: no cover - trimmed build / import cycle
            _LIVE_SEAM = False
    if _LIVE_SEAM is False:
        return None
    try:
        v = _LIVE_SEAM()
    except Exception:  # pragma: no cover - a broken seam must not change numerics
        return None
    return v if v in _MODES else None


def pre_op_mode() -> str:
    """Selected variant, or "" for the reference path (fully inert).

    A live control file wins over the static env var; with no control file the two
    are indistinguishable from the old behaviour.
    """
    live = _live_mode()
    if live is not None:
        return live
    # UNSET means tcontig; an EXPLICIT empty value means the reference GEMM. The two
    # are deliberately distinguishable, because after the promotion the only way to
    # reproduce a pre-promotion measurement -- and every window before 20261128-0337
    # -- is to export VLLM_GFX906_MHC_PRE_OP= and get the old path back on demand.
    raw = os.environ.get("VLLM_GFX906_MHC_PRE_OP")
    mode = _PROMOTED_MODE if raw is None else raw.strip().lower()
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


def reduce_transient_bytes(rows: int, k: int, m: int,
                          elem_size: int = 4) -> int:
    """Predicted bytes of the `reduce` form's (rows, K, M) temporary.

    Pure arithmetic on purpose: a gate can ask this at the real shapes -- 1024 x 16384 x
    24 fp32 = 1.5 GiB -- without allocating 1.5 GiB on a busy box to find out.
    """
    return int(rows) * int(k) * int(m) * int(elem_size)


def reduce_fallback_stats() -> dict:
    """MEASURED fallback state, not the configured cap. Tests and arm notes read this to
    learn whether the mode actually ran, rather than trusting the env var."""
    return dict(_fallback_stats)


def _warn_reduce_cap_once() -> None:
    global _warned_cap
    if _warned_cap:
        return
    _warned_cap = True
    import logging
    log = logging.getLogger("vllm.gfx906_mhc")
    # Ask for warning_once only if it exists: on a plain stdlib logger it raises
    # AttributeError, which is how a fallback warning in kernels/mhc/torch.py hid a
    # crash for three weeks behind six misread test failures.
    warn = getattr(log, "warning_once", log.warning)
    warn("[gfx906-mhc] VLLM_GFX906_MHC_PRE_OP=reduce is running the (K,M)-contiguous "
         "GEMM instead of the reduction: the reduction would need %d MiB of (T,K,M) "
         "temporary against a %d MiB cap (first seen at T=%d, %d fallbacks so far). "
         "This mode is a DECODE-shape lever, so a prefill-heavy run silently stops "
         "exercising it -- read reduce_fallback_stats() before concluding anything about "
         "'reduce'.", _fallback_stats["max_bytes"] >> 20,
         REDUCE_MAX_TRANSIENT_BYTES >> 20, _fallback_stats["max_rows"],
         _fallback_stats["count"])


def pre_mixes(x: torch.Tensor, fn: torch.Tensor,
              mode: str | None = None) -> torch.Tensor:
    """``x @ fn.t()`` computed the way this GPU actually wants.

    ``x`` is ``(T, K)`` fp32 and ``fn`` is ``(M, K)`` fp32; the result is
    ``(T, M)`` fp32 either way, so callers downstream (sigmoid / softmax /
    Sinkhorn) are untouched.
    """
    ambient = mode is None
    mode = pre_op_mode() if ambient else mode
    if ambient and mode not in _attested:
        _attested.add(mode)
        # Attested HERE rather than at the call sites, because the promoted Triton pre
        # (triton_native.py) calls this function without ever calling log_once: through
        # the whole 20261128-0337 A/B the server logs never said which pre-op path ran,
        # and a one-key arm difference was proved by timing alone. Once per distinct
        # mode per process, at warning level so it survives a default log config.
        import logging
        import os as _os
        logging.getLogger("vllm.gfx906_mhc").warning(
            "[gfx906-mhc] pid=%d %s  (ambient path for every mhc_pre in this "
            "process; a caller-supplied mode= is not attested here)",
            _os.getpid(), describe())
    if not mode:
        # Reference path: not one extra operation when the flag is off.
        return torch.matmul(x, fn.t())
    if mode == "tcontig":
        return torch.matmul(x, fn_kmajor(fn))
    # "reduce": no GEMM library at all -- a broadcast multiply and a reduction.
    # Cheapest at decode row counts and the only variant that keeps summation in
    # Triton-visible eager ops, at the cost of a (T, K, M) fp32 temporary. That cost is
    # linear in T and prefill brings a big T, so the size is checked before the op runs,
    # not after the OOM.
    fnk = fn_kmajor(fn)
    need = reduce_transient_bytes(x.shape[0], fnk.shape[0], fnk.shape[1],
                                  x.element_size())
    if need > REDUCE_MAX_TRANSIENT_BYTES:
        _fallback_stats["count"] += 1
        _fallback_stats["max_bytes"] = max(_fallback_stats["max_bytes"], need)
        _fallback_stats["max_rows"] = max(_fallback_stats["max_rows"],
                                          int(x.shape[0]))
        _warn_reduce_cap_once()
        # Same (K,M)-contiguous operand the `tcontig` mode uses, so the fallback is not
        # a third summation order -- it is the other shipped variant.
        return torch.matmul(x, fnk)
    return (fnk * x.unsqueeze(-1)).sum(1)


def describe() -> str:
    """One line saying WHICH pre-op path is live, safe to paste as evidence.

    Names the mode explicitly: the old string described the tcontig path without
    ever containing the word "tcontig", so a reader of a server log had to already
    know the mapping to learn anything from it. With a live control file in play the
    mode can differ from VLLM_GFX906_MHC_PRE_OP, so this is also the only line that
    reports what is actually running.
    """
    mode = pre_op_mode()
    return f"mhc_pre_op={mode or '<default: reference GEMM>'} :: " + {
        "": "reference matmul(x, fn.t()) -- 240 us/call on MI50",
        "tcontig": "weight cached (K,M) contiguous -- 51 us/call, 4.7x",
        "reduce": ("elementwise multiply + reduction -- 25 us/call, 9.7x, DECODE SHAPES "
                   "ONLY (becomes the tcontig GEMM above "
                   f"{REDUCE_MAX_TRANSIENT_BYTES >> 20} MiB of temporary)"),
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
    """Test hook. Resets ALL module state, including the cap.

    It used to leave REDUCE_MAX_TRANSIENT_BYTES alone, and that was not hypothetical: an
    exploratory check in this session set the cap to 1<<60 to prove the guard fires,
    reset_cache() "cleaned" between cases, and the next two cases then ran with the guard
    disabled while being read as shipped-cap cases. A reset that restores some state and
    not all turns a passing check into a lying one.
    """
    global _logged, _warned_cap, REDUCE_MAX_TRANSIENT_BYTES
    _kmajor_cache.clear()
    _logged = False
    _warned_cap = False
    REDUCE_MAX_TRANSIENT_BYTES = _REDUCE_CAP_DEFAULT
    for key in _fallback_stats:
        _fallback_stats[key] = 0
