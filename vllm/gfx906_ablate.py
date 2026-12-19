# SPDX-License-Identifier: Apache-2.0
"""Marginal-cost ablation seams for the gfx906 decode step.

WHY THIS EXISTS
    The graphed GLM-5.3-Flash decode step is ~122 ms/token and nobody had ever
    attributed it. The fork's existing attribution tool is a CUDA-event
    forward-hook plugin (``docs/gfx906/DEVLOG-profiling-tooling.md``,
    ``phase_profile_results.md``), and for THIS workload that tool is not merely
    noisy, it is structurally incapable of the job: under FULL-graph replay the
    Python ``forward`` of every module is *never called* -- the captured graph
    replays kernels and the host does nothing. An eager-mode hook ledger
    therefore measures a different program. That is exactly how "MoE is 76 % of
    the step" was produced and then quoted for three rounds: the R5 artifact
    (an eager-mode profile capture, boot log with ``enforce_eager=True``) sums its buckets to 420.4 ms/step
    against a 257.5 ms wall step in the *same* boot, counts 121.8 MoE calls per
    step where serving runs 44, and prices a MoE call at 2 330 us against the
    ~110 us the kernels actually need (measured, graph-replayed,
    ``docs/gfx906/glm53-flash.md``). See also
    ``PROFILE-k4-step-ledger.md``: "the ledger's relative breakdown is
    trustworthy ... its absolute per-bucket numbers overstate eager-only costs".

    The same argument kills any *runtime* toggle of a seam: whether a kernel
    runs is decided at capture time, so the mask is parsed ONCE, at import, and
    each arm needs its own boot + capture. an external per-arm boot driver
    already boots one server per arm, so arms cost ~10 min each and there is no
    cheaper honest option.

METHOD
    Delete a subsystem's GPU work, keep every shape, re-measure ms/step. The
    difference is that subsystem's marginal cost in the production graph --
    collectives included on both sides unless the seam is itself a collective
    arm. Numbers come out of ``VLLM_GFX906_STEP_TIMER`` (wall ms/step,
    ``vllm/gfx906_step_timer.py``), never tokens/s: ablating anything changes
    the logits, hence the accept length, hence tokens-per-step, so t/s confounds
    exactly what is being measured. ms/step is robust because the verify width
    (M = 1 + N) and the draft-pass count are fixed per step regardless of
    acceptance.

ARMS (``VLLM_GFX906_ABLATE``, comma-separated, default unset = no seams = a
byte-identical production run)

    moe_kernels  routed-expert kernels only (align, gemm1, act, gemm2) in
                 Gfx906WNA16Experts.apply(). Gate, shared expert, MoE
                 all-reduce and prepare/finalize all still run.
    moe          the whole Glm5NextMoE: gate, routed experts, shared expert and
                 the MoE's own all-reduce.
    mlp          Glm5NextMLP (dense layers + shared experts when unfused).
    attn_mla     Glm5NextMLAAttention.forward -- Q projection, the sparse
                 indexer, the FA decode kernel, o projection, its all-reduce.
    attn_kda     Glm5NextLinearAttention.forward (the GDN/KDA hybrid layers).
    attn_sparse_decode
                 ONLY the sparse-MLA decode attention kernel
                 (Gfx906MLASparseImpl.forward_mqa -> decode_attention_fwd), replaced by
                 the zeros it would have written. Everything around it -- the top-k gather
                 that produces the compact KV, the indexer, the prologue epilogue -- still
                 runs, because the disputed quantity is the kernel alone. Added because a
                 standalone bench put this kernel at 20.8 ms/step at 32k, the served split-K
                 A/B then moved the step by 3.5 ms instead of the predicted ~18 ms, and
                 inverting that says ~4 ms/step. A 5x gap between a bench and a served delta
                 is not resolvable by arguing about the bench: this seam ends the argument.
                 Note it is NOT "attention": attn_mla is attention-with-its-memory-traffic,
                 this is the math term with the gather still running.
    draft        Glm5NextMultiTokenPredictorLayer: the MTP block, keeping the
                 proposer loop, the draft head and the M=3 verify shape intact
                 so the step structure does not change under the measurement.
    lmhead       the vocab-parallel logits GEMM + gather (target and draft
                 heads alike). The per-token fp16 mass here is ~2.4 GiB.
    gdp_mixer / sparse_mixer / gdp_kernel / sparse_kernel / dense_mlp
                 Mistral Large 5's two mixer families and its dense blocks. The
                 model has no frozen seam names to inherit from GLM's MoE/MLA
                 layout, and the mixer is the whole per-layer non-FFN cost:
                 gdp_mixer is GDP's qkv + decay/beta/gate preps + the FLA
                 recurrent kernel + o_proj; gdp_kernel is that recurrent kernel
                 alone (preps and projections kept), because a Triton recurrent
                 kernel is the kind of thing whose standalone bench and served
                 delta disagree by an integer factor. sparse_mixer/sparse_kernel
                 are the same split for the DSA layers (the kernel-only arm
                 still runs the indexer and the top-k gather). dense_mlp covers
                 the model's four dense blocks. The `moe` and `draft` arms carry
                 over to this model: `moe` seams the non-overlapped serving
                 path only, so a run with routed-MoE overlap enabled must not
                 use it.
    mhc          the whole mHC hyper-connection block (hc_pre / hc_post /
                 hc_fused_post_pre), replaced by shape-correct zeros. On gfx906
                 these ops fall through AITER and TileLang to the PyTorch
                 reference (layers/mhc.py::forward_hip -> forward_native,
                 "no fused kernel available"), which per layer runs an fp32
                 matmul over hc_mult*hidden = 16384 elements/token, an fp32 cast
                 of that residual, the sigmoid/softmax mixes and a
                 hc_sinkhorn_iters=20 Sinkhorn loop. Two seams are provided
                 because those parts are priced very differently.
    mhc_sinkhorn same ops, but Sinkhorn forced to ONE iteration: deletes the
                 19-iteration loop (~76 tiny dependent reductions/divisions per
                 layer, 45 layers => ~3.4k serialized kernels per step) while
                 keeping the pre GEMM, the fp32 cast and the mixes. The delta vs
                 baseline is therefore the loop's marginal cost and a LOWER
                 bound on it; `mhc` minus `mhc_sinkhorn` prices the GEMM+casts.
    mhc_pre_gemm the fp32 GEMM `x @ fn.T` over hc_mult*hidden, WITH the fp32
                 residual cast and the sqrsum/rsqrt that exist only to feed it
                 (they are not separable; pricing the GEMM alone would strand the
                 cast's cost). Mixes, Sinkhorn, layer_input and post all still run,
                 on a constant `mixes`.
    mhc_mixes    the slice/scale/bias + sigmoid x2 + softmax that turn `mixes` into
                 pre/post/comb. The Sinkhorn loop still runs on constants, so this
                 prices the mixes ALONE; pass `mhc_mixes,mhc_sinkhorn` for both.
    mhc_layer_in the hc_mult-way residual mix that produces the layer input. The
                 replacement is a VIEW (residual lane 0), i.e. zero kernels, so the
                 delta is the deleted cast + scale + reduction and is not offset by
                 a replacement allocation.
    mhc_post     the post block: the hc_mult x hc_mult einsum over the residual
                 stack plus the post-mix outer-product add. Replacement is a memset,
                 so this one is a LOWER bound (the memset is inside the measurement).

    ARITHMETIC CHECK: baseline - mhc_pre_gemm - mhc_mixes - (loop, via
    mhc_sinkhorn) - mhc_layer_in - mhc_post should come back near baseline - mhc,
    i.e. the block should price additively. If it does not, some region is being
    attributed twice or a region is missing, and the fused-kernel target is not yet
    trustworthy.
    ar           tensor-parallel all-reduce, replaced by a memcpy. The clone is
                 NOT an optimisation: returning ``input_`` itself would let the
                 caller's in-place bias add scribble on a graph-static buffer.
                 Consequence: this arm measures "collectives minus a ~24 KB
                 copy", i.e. it UNDERSTATES the collective cost slightly.

RULES FOR A SEAM HERE
    * Off by default. ``on()`` returns False unless the arm is named.
    * The replacement must be shape-correct and allocation-only (``zeros_like``
      / ``clone``): capture-safe, no host sync, no D2H.
    * Ablated output is garbage but finite. Never read a token diff from an
     ablated arm; only ms/step.
    * A seam that silently changes the *shape* of the step (draft pass count,
      verify width, number of collectives) invalidates the comparison -- say so
      in the arm's comment if it does.

Not registered in ``vllm/envs.py``: every other ``VLLM_GFX906_*`` knob is read
straight from ``os.environ`` (``gfx906_step_timer._flag``), and this one must be
readable before ``vllm.envs`` is importable from the low-level modules that
carry seams (``vllm.distributed.communication_op``).
"""

from __future__ import annotations

import os
import sys
import time

ARMS: tuple[str, ...] = (
    "no_rccl",          # drop the RCCL-routed collectives (NOT the pull path): see cuda_communicator
    "moe_kernels",
    "moe",
    "mlp",
    "attn_mla",
    "attn_kda",
    "attn_sparse_decode",
    "draft",
    "lmhead",
    "gdp_mixer",         # Mistral Large 5: whole GDP mixer (qkv, preps, recurrent, o_proj)
    "gdp_kernel",        # Mistral Large 5: the FLA recurrent kernel alone
    "sparse_mixer",      # Mistral Large 5: whole sparse-MQA DSA mixer (indexer, kernel, o_proj)
    "sparse_kernel",     # Mistral Large 5: the paged MQA kernel alone, gather kept
    "moe",               # Mistral Large 5 as well: the whole latent MoE as zeros
    "moe_experts",       # Mistral Large 5: the routed MXFP4 expert kernels alone
    "dense_mlp",         # Mistral Large 5: the dense (non-MoE) feed-forward blocks
    "ar",
    "mhc",
    "mhc_sinkhorn",
    # Sub-region seams inside mHC, added because `mhc` (136 ms) and `mhc_sinkhorn`
    # (119 ms) do not reconcile with the standalone microbench's ~47 ms projection for
    # the same loop. Until these four plus the loop price the block additively, the
    # fused-kernel target is a guess.
    "mhc_pre_gemm",
    "mhc_mixes",
    "mhc_layer_in",
    "mhc_post",
)

_RAW = os.environ.get("VLLM_GFX906_ABLATE", "") or ""


def _parse(raw: str) -> frozenset[str]:
    names = {n.strip() for n in raw.replace(";", ",").split(",") if n.strip()}
    return frozenset(names)


#: Parsed at import on purpose: capture freezes what runs, so a mask that can
#: change later would be a lie.
MASK = _parse(_RAW)
KNOWN = frozenset(ARMS)
_logged: set[str] = set()


def active() -> bool:
    """True if any arm is requested (including an unknown name)."""
    return bool(MASK)


def on(arm: str) -> bool:
    """True iff `arm` is a known arm and is requested. Logs once per process.

    Unknown names are False by construction: a typo in VLLM_GFX906_ABLATE must
    read as "that seam never fired", never as a seam that quietly does nothing
    while the table claims a measurement. `banner()` reports the typos.

    The log line is the audit trail: any serve log containing it must have its
    numbers labelled as ablation numbers, not production numbers. It goes to
    stderr so stdout stays machine-readable.
    """
    if arm not in MASK or arm not in KNOWN:
        return False
    if arm not in _logged:
        _logged.add(arm)
        # print(), not the vllm logger: seams live in modules imported before
        # logging is configured, and this line must survive into server.log.
        print(
            f"[gfx906-ablate] seam {arm!r} ACTIVE -- this run measures marginal "
            f"cost, not production (VLLM_GFX906_ABLATE={_RAW!r}). Metric: "
            f"steptimer ms/step, never t/s.",
            file=sys.stderr,
            flush=True,
        )
    return True


def unknown() -> list[str]:
    """Requested names that no seam implements (typo guard)."""
    return sorted(MASK - KNOWN)


_HC_LIVE: dict = {"path": None, "checked": 0.0, "value": None, "seen": set()}



_MHC_PRE_LIVE: dict = {"path": None, "checked": 0.0, "value": None, "seen": set()}


def mhc_pre_op_live(ttl: float = 0.5) -> str | None:
    """Test-only live `mhc_pre` op-mode override, so ONE boot can A/B the layouts.

    `VLLM_GFX906_MHC_PRE_OP_FILE` names a small file (put it in /dev/shm) holding one
    of `tcontig`, `reduce`, or an empty line for the default transposed-view GEMM. It
    is polled at most every `ttl` seconds, which lets a scoring driver walk one boot
    through every pre op instead of paying a ~10 minute weight load per variant --
    boot cost, not scoring cost, is what makes these A/Bs expensive.

    Same guarantee as `hc_iters_live`: a captured CUDA graph replays without executing
    Python, so this can only ever reach EAGER execution. That is fine for numerics and
    meaningless for timing, and a driver that uses it must boot --enforce-eager.

    A missing, half-written or unrecognised control file returns the previous value, so
    a torn write cannot silently switch the numerics of a scoring pass. Unset in
    production, where this costs one env lookup.
    """
    path = os.environ.get("VLLM_GFX906_MHC_PRE_OP_FILE", "")
    if not path:
        return None
    st = _MHC_PRE_LIVE
    now = time.monotonic()
    if st["path"] == path and now - st["checked"] < ttl:
        return st["value"]
    st["path"], st["checked"] = path, now
    try:
        with open(path) as f:
            raw = f.read().strip()
    except OSError:
        return st["value"]
    val = raw if raw in ("", "tcontig", "reduce") else None
    if val is None:
        return st["value"]
    if val != st["value"]:
        st["value"] = val
        # Same audit trail as the iteration seam: a mode that cannot be seen in the
        # server log is a mode that has to be taken on faith. Printed to stderr, not
        # the vllm logger -- this module is imported before logging is configured,
        # and `logger` does not even exist here (a NameError in this line made the
        # seam silently inert until a test asserted on the mode, not the flag).
        if val not in st["seen"]:
            st["seen"].add(val)
            print(
                f"[gfx906-mhc-pre] live mHC pre op -> {val!r} "
                f"(VLLM_GFX906_MHC_PRE_OP_FILE={path!r}): NUMERICS CHANGED, "
                f"affects eager/scoring paths only",
                file=sys.stderr,
                flush=True,
            )
    return val

def hc_iters_live(ttl: float = 0.5) -> int | None:
    """Test-only live Sinkhorn-iteration override, so one boot can sweep them all.

    `VLLM_GFX906_HC_ITERS_FILE` names a small file (put it in /dev/shm) containing
    an integer. The layer consults it at most every `ttl` seconds, which lets a
    scoring driver walk ONE boot through 20/16/8/4 iterations instead of paying a
    ~10 minute weight load per configuration. Boot cost, not scoring cost, is what
    makes iteration sweeps expensive: scoring three fixed texts takes seconds.

    Why this cannot quietly corrupt a graphed measurement: a captured CUDA graph
    replays without executing any Python, so the override can only ever reach
    EAGER execution -- which is what prompt_logprobs scoring is. Timing under
    --enforce-eager is not comparable to graphed decode and nobody should pretend
    otherwise; numerics are comparable, and that is all this is for.

    Unset in production, where this costs a dict lookup, an env compare and a
    float subtract.
    """
    path = os.environ.get("VLLM_GFX906_HC_ITERS_FILE", "")
    if not path:
        return None
    st = _HC_LIVE
    now = time.monotonic()
    if st["path"] == path and now - st["checked"] < ttl:
        return st["value"]
    st["path"], st["checked"] = path, now
    try:
        with open(path) as f:
            raw = f.read().strip()
        val = int(raw) if raw.isdigit() else None
    except (OSError, ValueError):
        # A missing or half-written control file must not change numerics.
        val = None
    if val != st["value"]:
        st["value"] = val
        # Audit trail per distinct value per process: an arm whose override cannot
        # be seen in the log is an arm that has to be taken on faith, which has
        # already cost us one window.
        if val is not None and val not in st["seen"]:
            st["seen"].add(val)
            print(
                f"[gfx906-hc] live Sinkhorn iterations -> {val} "
                f"(VLLM_GFX906_HC_ITERS_FILE={path!r}): NUMERICS CHANGED, "
                f"affects eager/scoring paths only",
                file=sys.stderr,
                flush=True,
            )
    return val


def banner() -> str:
    """One-line summary for the serve log, emitted right before graph capture."""
    live = sorted(MASK & KNOWN)
    if live:
        line = (
            f"[gfx906-ablate] ACTIVE ARMS {live} -- this boot measures "
            f"marginal cost, not production; read ms/step, never t/s "
            f"(VLLM_GFX906_ABLATE={_RAW!r})"
        )
    else:
        line = (
            f"[gfx906-ablate] no known arm active (VLLM_GFX906_ABLATE={_RAW!r}) "
            f"-- this boot is production"
        )
    bad = unknown()
    if bad:
        line += f"  |  UNKNOWN ARMS IGNORED: {bad}; known: {', '.join(ARMS)}"
    live_file = os.environ.get("VLLM_GFX906_HC_ITERS_FILE", "")
    if live_file:
        line += (
            f"  |  LIVE HC_ITERS override armed via {live_file!r}: eager/scoring "
            f"only, graphed decode ignores it -- do not read ms/step from this boot"
        )
    return line
