"""Offline gate for the paged indexer-logits kernel (VLLM_GFX906_PAGED_MQA_TILED).

This kernel exists because of one specific failure, and the tests are shaped by it.
On gfx906 the paged dispatcher has no route except `fp8_paged_mqa_logits_torch`:
the Triton branch is gated `(_ON_GFX950 or _ON_GFX942)` and AITER is absent, so
every indexer score call ran a Python loop containing

    seq_len = int(context_lens[i].item())     # rocm_aiter_mla_sparse.py:465

which is a host sync. Under CUDA-graph capture that is
`hipErrorStreamCaptureUnsupported` -- the exact death of window
20261124-0632/03_dsa_cg -- and even eagerly it is slow.

So the tests are:

* correctness against a **float64 reference built from the raw cache bytes**, not
  against the torch fallback -- the reference here has to define the byte layout,
  because the layout (fp8 values, then per-token fp32 scales in the page tail) is
  the thing most likely to be got wrong;
* dedicated tests for the **scale offset** and for **block-table indirection**,
  because a kernel that ignored the table or read scales from the wrong byte would
  still return plausible-looking numbers;
* a **CUDA-graph capture + replay test**, because capture is the bug, and a kernel
  that is capturable but drifts on replay is worse than one that refuses to capture;
* ragged context lengths including 0 and non-multiples of the page, because the
  `-inf` outside each row's context is what the top-k consumer reads;
* dispatch tests, because the default must stay the path every historical window
  was measured on, and an unsupported shape must raise rather than fall back to the
  host-syncing reference while a graph is being captured.

Needs a GPU; skips cleanly without one. No engine, no window, no server.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm import envs  # noqa: E402
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")

E4M3 = torch.float8_e4m3fn
D = 128   # index_head_dim, from the checkpoint config
H = 32    # index_n_heads


@pytest.fixture(scope="module")
def ws():
    from vllm.v1.worker.workspace import (
        init_workspace_manager, is_workspace_manager_initialized,
        reset_workspace_manager)
    if is_workspace_manager_initialized():
        yield
        return
    init_workspace_manager(torch.device("cuda"))
    try:
        yield
    finally:
        reset_workspace_manager()


def _preshuffle_index(block_size: int, head_dim: int, device) -> torch.Tensor:
    """Flat cache position of logical (token, dim) under the 16x16 tile shuffle.

    This is the convention `kpool_compress._cache_k_offset` writes and
    `_mqa_logits_paged_tiled_kernel` reads when `PRESHUFFLE` is on, which the
    kernel selects whenever `block_size > 1`:

        off = (t//16)*16*head_dim + (d//16)*16*16 + (t%16)*16 + (d%16)

    Added 2026-11-30: the reference below is written in LOGICAL (token, dim)
    order, so the packing has to carry the layout convention. Without this the
    gate compares a flat write against a preshuffled read and fails with ~400 %
    relative error on every case, which is a property of the test, not of the
    kernel (commit 4e5fa35a60 turned `use_preshuffle = block_size > 1` on and
    this gate never learned about it).
    """
    t = torch.arange(block_size, device=device)[:, None]
    d = torch.arange(head_dim, device=device)[None, :]
    return ((t // 16) * 16 * head_dim + (d // 16) * 16 * 16
            + (t % 16) * 16 + (d % 16))


def _pack(vals_e4m3: torch.Tensor, scales: torch.Tensor,
          block_size: int, preshuffle: bool = True) -> torch.Tensor:
    """Build the packed cache the real path uses: per page, block_size*D fp8 value
    bytes, then block_size*4 scale bytes -- reinterpreted as
    [num_blocks, block_size, 1, D+4] uint8.

    `preshuffle` defaults to True because that is what the kernel does for every
    block_size > 1 (the shipped config uses 128). See `_preshuffle_index`.
    """
    nb = vals_e4m3.shape[0]
    page = torch.empty(nb, block_size * (D + 4), dtype=torch.uint8,
                       device=vals_e4m3.device)
    vals_u8 = (vals_e4m3.reshape(nb, block_size * D).view(torch.uint8))
    if preshuffle:
        perm = (_preshuffle_index(block_size, D, vals_e4m3.device)
                .reshape(1, -1).expand(nb, -1))
        laid_out = torch.empty_like(vals_u8)
        laid_out.scatter_(1, perm, vals_u8)
        page[:, : block_size * D] = laid_out
    else:
        page[:, : block_size * D] = vals_u8
    page[:, block_size * D:] = (scales.contiguous().view(torch.uint8)
                                .reshape(nb, block_size * 4))
    return page.reshape(nb, block_size, 1, D + 4)


def _make(block_size: int, next_n: int, B: int, seed: int = 0, ctx=None,
          pages_per_seq: int = 6):
    """Random cache + identity-ish block table. Returns everything the reference
    needs in logical (pre-gather) form so nothing is shared with the kernel."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = B * pages_per_seq
    vals = (torch.randn(nb, block_size, D, generator=g, device="cuda")
            * 0.4).to(torch.float32).to(E4M3)
    scales = (torch.rand(nb, block_size, generator=g, device="cuda")
              * 0.5 + 0.5).to(torch.float32)
    max_len = pages_per_seq * block_size
    if ctx is None:
        ctx = torch.full((B, next_n), max_len, dtype=torch.int32, device="cuda")
    bt = (torch.arange(nb, dtype=torch.int32, device="cuda")
          .reshape(B, pages_per_seq))
    return _pack(vals, scales, block_size), vals, scales, ctx, bt, max_len


def _q_w(B: int, next_n: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed + 7)
    q = (torch.randn(B, next_n, H, D, generator=g, device="cuda")
         * 0.3).to(torch.float32).to(E4M3)
    w = torch.rand(B * next_n, H, generator=g, device="cuda").to(torch.float32)
    return q, w


def _reference(q, vals, scales, ctx_flat, bt, block_size, max_len, weights):
    """float64: logits[m, n] = sum_h w[m,h] * relu(dot(q[m,h], v[n]*s[n]))."""
    q64 = q.to(torch.float64)
    v64 = vals.to(torch.float64) * scales.to(torch.float64)[..., None]
    B, next_n = q.shape[0], q.shape[1]
    out = torch.full((B * next_n, max_len), float("-inf"),
                     dtype=torch.float64, device=q.device)
    m = 0
    for b in range(B):
        for j in range(next_n):
            n = int(ctx_flat[m])
            if n > 0:
                pages = bt[b, : (n + block_size - 1) // block_size].long()
                tok = v64[pages].reshape(-1, D)[:n]           # [n, D]
                s = torch.relu(q64[b, j] @ tok.T)             # [H, n]
                w = weights[m].to(torch.float64)              # [H]
                out[m, :n] = (s * w[:, None]).sum(dim=0)
            m += 1
    return out


def _check(got, ref, tag=""):
    assert got.shape == ref.shape, f"{tag}: shape {got.shape} vs {ref.shape}"
    fin = torch.isfinite(ref)
    assert fin.sum() > 0, f"{tag}: reference is all -inf, the test is broken"
    err = (got.double() - ref).abs()[fin]
    rel = (err / ref.abs()[fin].clamp_min(1.0)).max().item()
    assert rel < 2e-2, f"{tag}: max rel err {rel:.3e}"
    assert torch.isneginf(got[~fin]).all(), f"{tag}: out-of-context must be -inf"


# --------------------------------------------------------------------------- #

@needs_cuda
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize("B", [1, 3])
def test_matches_float64_reference(ws, block_size, next_n, B):
    cache, vals, scales, ctx, bt, max_len = _make(block_size, next_n, B)
    q, w = _q_w(B, next_n)
    got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, block_size, max_len, w)
    _check(got, ref, f"bs={block_size} next_n={next_n} B={B}")


@needs_cuda
def test_ragged_context_lengths_and_zero_rows(ws):
    bs, next_n, B = 64, 1, 5
    lens = [0, 1, bs - 1, bs, bs + 1][:B]
    ctx = torch.tensor([lens], dtype=torch.int32, device="cuda")
    cache, vals, scales, ctx, bt, max_len = _make(bs, next_n, B, ctx=ctx)
    q, w = _q_w(B, next_n)
    got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, bs, max_len, w)
    _check(got, ref, "ragged")
    for i, n in enumerate(lens):
        finite = torch.isfinite(got[i]).nonzero().flatten()
        assert finite.numel() == n, (
            f"row {i} (ctx={n}): {finite.numel()} finite entries; "
            f"span {finite.min().item() if finite.numel() else '-'}..{finite.max().item() if finite.numel() else '-'}")


@needs_cuda
def test_only_the_last_rows_window_is_finite(ws):
    """next_n>1 means several query rows share a sequence; each row's window is
    its own context length, and a kernel that wrote row j's mask from row 0 would
    still look finite."""
    bs, next_n, B = 64, 2, 2
    ctx = torch.tensor([[bs, 2 * bs], [3 * bs, bs // 2]], dtype=torch.int32,
                       device="cuda").reshape(-1, 1).repeat(1, 1).reshape(B, next_n)
    cache, vals, scales, ctx, bt, max_len = _make(bs, next_n, B, ctx=ctx)
    q, w = _q_w(B, next_n)
    got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, bs, max_len, w)
    _check(got, ref, "per-row windows")


@needs_cuda
def test_block_table_indirection_is_real(ws):
    """A kernel that walked the cache linearly instead of through the table would
    still return finite, plausible numbers. Permute the physical pages, point the
    table at the new homes, and require the logits to be unmoved."""
    bs, next_n, B = 64, 1, 2
    cache_a, vals, scales, ctx, bt_a, max_len = _make(bs, next_n, B)
    q, w = _q_w(B, next_n)
    # clone: the result is workspace-owned and the next call overwrites it, which
    # test_result_is_workspace_owned below pins down.
    got_a = R.fp8_paged_mqa_logits_tiled(q, cache_a, w, ctx, bt_a, max_len).clone()

    nb = vals.shape[0]
    perm = torch.randperm(nb, device="cuda")
    cache_b = _pack(vals[perm], scales[perm], bs)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(nb, device="cuda")
    bt_b = inv[bt_a.long()].to(torch.int32)
    got_b = R.fp8_paged_mqa_logits_tiled(q, cache_b, w, ctx, bt_b, max_len).clone()

    fin = torch.isfinite(got_a)
    assert fin.sum() > 0
    err = (got_a.double() - got_b.double()).abs()[fin].max().item()
    assert err < 1e-3, f"permuting physical pages moved logits by {err:.3e}"


@needs_cuda
def test_scale_and_weight_are_applied_where_they_belong(ws):
    """The likeliest layout bug: reading the fp32 scale from the wrong byte offset
    in the page tail. Zero weights must zero the scores; doubling every scale must
    double them."""
    bs, next_n, B = 64, 1, 2
    cache, vals, scales, ctx, bt, max_len = _make(bs, next_n, B)
    q, w = _q_w(B, next_n)
    base = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len).clone()

    zeroed = R.fp8_paged_mqa_logits_tiled(q, cache, torch.zeros_like(w),
                                          ctx, bt, max_len).clone()
    fin = torch.isfinite(zeroed)
    assert zeroed[fin].abs().max().item() < 1e-6, "zero weights must give zero"

    cache2 = _pack(vals, scales * 2.0, bs)
    doubled = R.fp8_paged_mqa_logits_tiled(q, cache2, w, ctx, bt, max_len).clone()
    fin = torch.isfinite(base)
    ratio = (doubled.double()[fin] / base.double()[fin].clamp(1e-3)).max().item()
    assert 1.9 < ratio < 2.1, f"doubling every scale scaled logits by {ratio:.3f}"


@needs_cuda
def test_cuda_graph_capture_and_replay(ws):
    """The bug being fixed. A kernel that pulls a length onto the host cannot be
    captured at all; one that captures but drifts across replays is worse, because
    graphed decode is the only thing that runs in production."""
    bs, next_n, B = 64, 2, 3
    cache, vals, scales, ctx, bt, max_len = _make(bs, next_n, B)
    q, w = _q_w(B, next_n)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, bs, max_len, w)

    R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)  # JIT warm-up
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.cuda.graph(g):
            out = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    except RuntimeError as e:
        pytest.fail(f"paged indexer logits is not capture-safe: {e}")
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    _check(out.clone(), ref, "after graph replay")


@needs_cuda
def test_mtp_rows_use_the_documented_definition(ws):
    """next_n > 1 is the MTP case, and it is where the two implementations part.

    With per-MTP-row context lengths (64 and 192 here), the tiled kernel matches
    the float64 definition of the documented formula -- row j scores tokens
    [0, ctx_j) with weights[j]. The torch fallback does not: measured on this box
    it returns values around 1e-12 where the definition gives ~5-8, and marks 189
    columns finite where the definition marks 192. It never applies the in-page
    fp8 dequant scale on that branch and its broadcast matmul is shaped against a
    different layout. See docs/gfx906/FINDINGS-indexer-logits-mtp-reference-wrong.md.

    This test asserts the tiled kernel against the definition only. It deliberately
    does NOT assert the fallback stays broken: if upstream fixes it, this test keeps
    passing and the findings doc is what needs revisiting.
    """
    bs, B, nn = 64, 1, 2
    cache, vals, scales, ctx, bt, max_len = _make(
        bs, nn, B, ctx=torch.tensor([[bs, 3 * bs]], dtype=torch.int32,
                                    device="cuda"))
    q, w = _q_w(B, nn)
    assert int(ctx[0, 0]) != int(ctx[0, 1]), "rows must differ or the test is vacuous"
    got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    v64 = vals.to(torch.float64) * scales.to(torch.float64)[..., None]
    for j in range(nn):
        n = int(ctx[0, j])
        pages = bt[0, : (n + bs - 1) // bs].long()
        tok = v64[pages].reshape(-1, D)[:n]
        want = (torch.relu(q[0, j].to(torch.float64) @ tok.T)
                * w[j].to(torch.float64)[:, None]).sum(0)
        row = got[j].double()
        assert torch.isfinite(row[:n]).all(), f"MTP row {j}: finite span wrong"
        assert torch.isneginf(row[n:]).all(), f"MTP row {j}: leaked past its context"
        rel = ((row[:n] - want).abs() / want.abs().clamp_min(1.0)).max().item()
        assert rel < 2e-2, f"MTP row {j}: max rel err {rel:.3e}"


@needs_cuda
def test_result_is_workspace_owned_and_reused(ws):
    """Not a wish, a contract: logits come from the workspace manager, so the next
    call in the same step overwrites the previous result. The gfx942/gfx950 path
    already behaves this way and the top-k consumer relies on it by reading the
    logits immediately. If anyone later "fixes" this into a fresh allocation,
    sparse decode regains a per-step, per-layer [M, max_model_len] allocation --
    the exact shape that OOMd a 32k window (20261124-0042)."""
    bs, B = 64, 2
    cache, vals, scales, ctx, bt, max_len = _make(bs, 1, B)
    q, w = _q_w(B, 1)
    first = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    first_id, first_val = first.data_ptr(), first.clone()
    second = R.fp8_paged_mqa_logits_tiled(q, cache, w * 3.0, ctx, bt, max_len)
    assert second.data_ptr() == first_id, (
        "workspace buffer changed identity -- either this stopped using the "
        "workspace (per-step allocation, see docstring) or the lane changed")
    assert not torch.equal(first, first_val), (
        "the second call did not overwrite the first; if that changed on purpose, "
        "delete this test and say why in the commit message")


@needs_cuda
def test_long_context_matches_float64_reference(ws):
    """The served regime, not just the toy one: ~13 K tokens of context.

    The other cases use 384-token contexts, which verifies the layout but says
    nothing about addresses at the depth the serving bug appears in. 210 pages *
    64 = 13,440 tokens, i.e. the size of the 16 K binding probe's prompt, where
    this kernel is the one scoring the decode steps that answer the question.
    """
    block_size = 64
    pages = 210
    cache, vals, scales, ctx, bt, max_len = _make(
        block_size, 1, 1, pages_per_seq=pages)
    q, w = _q_w(1, 1)
    got = R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, block_size, max_len, w)
    _check(got, ref, f"long ctx {max_len} bs={block_size}")
    assert int(torch.isfinite(got).sum()) == max_len, (
        f"{int(torch.isfinite(got).sum())} finite scores, expected {max_len}")


@needs_cuda
def test_dispatch_uses_tiled_on_gfx906_and_guard_names_the_flag(
        ws, monkeypatch):
    bs, next_n, B = 64, 1, 2
    cache, vals, scales, ctx, bt, max_len = _make(bs, next_n, B)
    q, w = _q_w(B, next_n)
    monkeypatch.setattr(R, "_ON_GFX906", True)

    monkeypatch.setattr(envs, "VLLM_GFX906_PAGED_MQA_TILED", True)
    got = R.rocm_fp8_paged_mqa_logits(q, cache, w, ctx, bt, None, max_len)
    ref = _reference(q, vals, scales, ctx.reshape(-1), bt, bs, max_len, w)
    _check(got, ref, "dispatched through rocm_fp8_paged_mqa_logits")

    # Flag off + capturing: the old path would sync and die with a cryptic HIP
    # error. It must instead name the flag.
    monkeypatch.setattr(envs, "VLLM_GFX906_PAGED_MQA_TILED", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="VLLM_GFX906_PAGED_MQA_TILED"):
        R.rocm_fp8_paged_mqa_logits(q, cache, w, ctx, bt, None, max_len)


@needs_cuda
def test_unsupported_head_dim_raises_instead_of_degrading(ws, monkeypatch):
    """Silently falling back to the host-syncing reference mid-capture is how this
    was missed, so an unsupported shape raises with the reason."""
    bs, B = 16, 1
    cache, vals, scales, ctx, bt, max_len = _make(bs, 1, B)
    q_bad = torch.zeros(1, 1, H, 64, device="cuda", dtype=torch.uint8).view(E4M3)
    w = torch.rand(1, H, device="cuda")
    monkeypatch.setattr(R, "_ON_GFX906", True)
    monkeypatch.setattr(envs, "VLLM_GFX906_PAGED_MQA_TILED", True)
    with pytest.raises(RuntimeError, match="index_head_dim=128"):
        R.rocm_fp8_paged_mqa_logits(q_bad, cache, w, ctx, bt, None, max_len)


@needs_cuda
def test_default_off_leaves_the_historical_path_alone(ws, monkeypatch):
    """Every prior window ran the torch reference on gfx906. The default must not
    move underneath the existing tables -- and with the flag off and no capture
    underway, the reference must still be the thing that runs."""
    bs, B = 16, 1
    cache, vals, scales, ctx, bt, max_len = _make(bs, 1, B)
    q, w = _q_w(B, 1)
    monkeypatch.setattr(envs, "VLLM_GFX906_PAGED_MQA_TILED", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    called = {}

    def fake_torch(*a, **k):
        called["hit"] = True
        return torch.zeros(1, max_len, dtype=torch.float32, device="cuda")

    monkeypatch.setattr(R, "fp8_paged_mqa_logits_torch", fake_torch)
    # AITER absent -> reference branch.
    got = R.rocm_fp8_paged_mqa_logits(q, cache, w, ctx, bt, None, max_len)
    assert called.get("hit"), "default path changed under the historical tables"
    assert got.shape == (1, max_len)
