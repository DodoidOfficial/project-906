"""Offline gates for the tiled-top-k prefill path (gfx906).

These validate the TILED path against the DENSE path that production uses
today: the same logits kernel, but fed one column tile at a time so that no
dense [M, N] fp32 matrix is ever materialised.

Run standalone (the repo conftest imports tblib, which is not installed):

    source tools/gfx906_debian/env.sh
    .venv/bin/pytest -q --noconftest tests/gfx906_tiled_topk.py
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from vllm import _custom_ops  # noqa: E402,F401
from vllm.models.glm5next.amd.tiled_topk import (  # noqa: E402
    _dense_topk_reference,
    tiled_mqa_topk,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (  # noqa: E402
    fp8_mqa_logits_tiled,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEV = "cuda"


def _make(M, H, D, N, seed=0, starts=None, ends=None):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((M, H, D), generator=g, device=DEV, dtype=torch.float16)
    k = torch.randn((N, D), generator=g, device=DEV, dtype=torch.float16)
    scale = (torch.rand(N, generator=g, device=DEV, dtype=torch.float32) + 0.25)
    weights = torch.randn((M, H), generator=g, device=DEV, dtype=torch.float32)
    if starts is None:
        starts = torch.zeros(M, device=DEV, dtype=torch.int32)
    if ends is None:
        ends = torch.full((M,), N, device=DEV, dtype=torch.int32)
    return q, k, scale, weights, starts.to(DEV), ends.to(DEV)


def _logits_fn(q, kv, weights, rs, re):
    return fp8_mqa_logits_tiled(q, kv, weights, rs, re)


def _dense_path(q, k, scale, weights, starts, ends, topk):
    """What production does today: full [M,N] logits, then native top-k."""
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    out = torch.full((q.shape[0], topk), -1, dtype=torch.int32, device=DEV)
    torch.ops._C.top_k_per_row_prefill(
        logits, starts, ends, out, q.shape[0],
        logits.stride(0), logits.stride(1), topk)
    return out


def _assert_same_selection(got, dense, logits, starts, ends, topk, label):
    """The tiled path and the dense path must select the same token SET with
    the same values. The ORDER differs (both are unsorted and neither is
    canonical), so equality is checked on the set and on the sorted values."""
    rows = got.shape[0]
    for r in range(rows):
        lo, hi = int(starts[r]), int(ends[r])
        take = min(topk, max(0, hi - lo))
        g = set(got[r, :take].tolist())
        d = set(dense[r, :take].tolist())
        assert g == d, f"{label} row {r}: selection differs, " \
                       f"only_dense={sorted(d - g)[:8]} only_tiled={sorted(g - d)[:8]}"
        if take:
            gv = sorted(logits[r, got[r, :take].clamp(min=0)].tolist(), reverse=True)
            dv = sorted(logits[r, dense[r, :take].clamp(min=0)].tolist(), reverse=True)
            assert gv == dv, f"{label} row {r}: selected values differ"
        # Every slot past the row's valid length must be -1 in BOTH paths.
        assert int(got[r, take:].max()) == -1 if take < topk else True, \
            f"{label} row {r}: padding is not -1"


@needs_gpu
def test_tiled_matches_dense_native_topk_uniform():
    M, H, D, N, K = 8, 16, 128, 4096, 64
    q, k, scale, weights, starts, ends = _make(M, H, D, N, seed=21)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=1024)
    dense = _dense_path(q, k, scale, weights, starts, ends, K)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, K, "uniform")


@needs_gpu
def test_tiled_matches_dense_native_topk_ragged():
    M, H, D, N, K = 8, 16, 128, 4096, 64
    starts = torch.tensor([0, 7, 100, 999, 2048, 3000, 4095, 0],
                          device=DEV, dtype=torch.int32)
    ends = torch.tensor([4096, 4096, 4096, 2000, 4096, 4096, 4096, 0],
                        device=DEV, dtype=torch.int32)
    q, k, scale, weights, _, _ = _make(M, H, D, N, seed=22)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=1024)
    dense = _dense_path(q, k, scale, weights, starts, ends, K)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, K, "ragged")


@needs_gpu
def test_tiled_selection_matches_reference_scores():
    """Independent check: the tiled path must select the same token SET as an
    fp32 reference, not merely agree with the dense path."""
    M, H, D, N, K = 6, 8, 64, 2048, 32
    starts = torch.tensor([0, 13, 500, 1000, 1500, 2000],
                          device=DEV, dtype=torch.int32)
    ends = torch.tensor([2048, 2048, 2048, 2048, 2048, 2048],
                        device=DEV, dtype=torch.int32)
    q, k, scale, weights, _, _ = _make(M, H, D, N, seed=23)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=512)

    dense_logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    for r in range(M):
        lo, hi = int(starts[r]), int(ends[r])
        if hi <= lo:
            continue
        take = min(K, hi - lo)
        ref = torch.topk(dense_logits[r, lo:hi], take, sorted=False).indices
        got = tiled[r, :take].to(torch.int64)
        assert set(got.tolist()) == set(ref.tolist()), f"row {r} selected differently"


@needs_gpu
def test_tiled_peak_allocation_is_independent_of_context_length():
    """The whole point: peak allocation must be bounded by the TILE, not by N.

    Tested as "peak does not grow when N grows", because an absolute bound
    depends on the logits kernel's own scratch and would be arbitrary.
    """
    M, H, D, K = 64, 16, 128, 128
    tile = 4096
    peaks = {}
    for N in (8192, 32768, 65536):
        q, k, scale, weights, starts, ends = _make(M, H, D, N, seed=24)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K,
                               _logits_fn, tile=tile)
        torch.cuda.synchronize()
        peaks[N] = torch.cuda.max_memory_allocated() - base
        assert tiled.shape == (M, K)
        del q, k, scale, weights, starts, ends, tiled
        torch.cuda.empty_cache()

    # Doubling N must not double the peak. This is the invariant.
    assert peaks[32768] <= peaks[8192] * 1.25, peaks
    assert peaks[65536] <= peaks[8192] * 1.25, peaks
    # The peak must be dominated by the TILE buffer [M, tile] fp32, not by the
    # dense [M, N] buffer it avoids. Allow 4x the tile for the candidate state
    # and the logits kernel's own scratch.
    tile_bytes = M * tile * 4
    assert peaks[32768] < 4 * tile_bytes, (peaks, tile_bytes)
    # Sanity: the dense buffer it replaces is 8x the tile buffer at N=32768.
    dense_bytes = M * 32768 * 4
    assert dense_bytes > 4 * tile_bytes


@needs_gpu
def test_tiled_peak_below_dense_path():
    M, H, D, N, K = 64, 16, 128, 32768, 128
    q, k, scale, weights, starts, ends = _make(M, H, D, N, seed=24)
    tile = 4096

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    dense = _dense_path(q, k, scale, weights, starts, ends, K)
    torch.cuda.synchronize()
    dense_peak = torch.cuda.max_memory_allocated() - base
    del dense
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=tile)
    torch.cuda.synchronize()
    tiled_peak = torch.cuda.max_memory_allocated() - base

    assert tiled.shape == (M, K)
    assert tiled_peak < dense_peak, (tiled_peak, dense_peak)


@needs_gpu
def test_tiled_handles_topk_larger_than_tile():
    M, H, D, N, K = 4, 8, 64, 512, 600
    q, k, scale, weights, starts, ends = _make(M, H, D, N, seed=25)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=128)
    dense = _dense_path(q, k, scale, weights, starts, ends, K)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, K, "bigk")


@needs_gpu
def test_tiled_handles_empty_rows():
    M, H, D, N, K = 3, 8, 64, 256, 16
    starts = torch.tensor([0, 10, 10], device=DEV, dtype=torch.int32)
    ends = torch.tensor([256, 10, 10], device=DEV, dtype=torch.int32)
    q, k, scale, weights, _, _ = _make(M, H, D, N, seed=26)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, K, _logits_fn,
                           tile=64)
    dense = _dense_path(q, k, scale, weights, starts, ends, K)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, K, "empty")
    assert int(tiled[1].max()) == -1
    assert int(tiled[2].max()) == -1


@needs_gpu
def test_tiled_dense_reference_helper_agrees_with_native():
    """The helper that documents the native op's convention must itself agree
    with the native op, otherwise the convention could drift silently."""
    M, H, D, N, K = 5, 8, 64, 1024, 16
    starts = torch.tensor([0, 3, 100, 500, 900], device=DEV, dtype=torch.int32)
    ends = torch.tensor([N, N, N, N, N], device=DEV, dtype=torch.int32)
    q, k, scale, weights, _, _ = _make(M, H, D, N, seed=27)
    dense_logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    native = _dense_path(q, k, scale, weights, starts, ends, K)
    helper = _dense_topk_reference(dense_logits, starts, ends, K)
    for r in range(M):
        lo, hi = int(starts[r]), int(ends[r])
        take = min(K, hi - lo)
        assert set(native[r, :take].tolist()) == set(helper[r, :take].tolist())


@needs_gpu
def test_tiled_kpool_select_width_feeds_pool_expansion():
    """GLM uses index_kpool=4, so the top-k width is select_k = topk_tokens // 4
    (512 for topk_tokens=2048) and the selected ids are POOL ids that are then
    expanded to tokens. This exercises that composition: the tiled path must
    yield pool ids that expand to the same token set as the dense path."""
    from vllm.models.glm5next.amd.ops import kpool_compress as kpool_ops

    M, H, D, N = 4, 16, 128, 2048
    index_kpool = 4
    topk_tokens = 2048
    select_k = topk_tokens // index_kpool  # 512
    # The kpool cache is pool-granular, so the "tokens" here are pools.
    num_pools = N // index_kpool
    q, k, scale, weights, starts, ends = _make(M, H, D, num_pools, seed=31)
    starts = torch.zeros(M, device=DEV, dtype=torch.int32)
    ends = torch.full((M,), num_pools, device=DEV, dtype=torch.int32)

    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, select_k,
                           _logits_fn, tile=512)
    dense = _dense_path(q, k, scale, weights, starts, ends, select_k)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, select_k, "kpool")

    # Pool ids expand to token ids; both paths must expand to the same tokens.
    for r in range(M):
        valid_t = tiled[r] >= 0
        valid_d = dense[r] >= 0
        exp_t = kpool_ops.expand_pools_to_tokens(
            tiled[r][None, :valid_t.sum()].to(torch.int64),
            valid_t[None, :valid_t.sum()],
            valid_t.sum().item() * index_kpool,
            index_kpool,
        )
        exp_d = kpool_ops.expand_pools_to_tokens(
            dense[r][None, :valid_d.sum()].to(torch.int64),
            valid_d[None, :valid_d.sum()],
            valid_d.sum().item() * index_kpool,
            index_kpool,
        )
        assert set(exp_t.flatten().tolist()) == set(exp_d.flatten().tolist()), \
            f"row {r}: expanded token sets differ"


@needs_gpu
def test_tiled_matches_dense_at_glm_production_shapes():
    """GLM production shape for the sparse indexer prefill: local heads 16,
    dim 128, topk_tokens 2048 -> select_k 512, kpool 4."""
    M, H, D = 32, 16, 128
    select_k = 512
    num_pools = 8192
    q, k, scale, weights, starts, ends = _make(M, H, D, num_pools, seed=32)
    starts = torch.zeros(M, device=DEV, dtype=torch.int32)
    ends = torch.full((M,), num_pools, device=DEV, dtype=torch.int32)
    tiled = tiled_mqa_topk(q, k, scale, weights, starts, ends, select_k,
                           _logits_fn, tile=2048)
    dense = _dense_path(q, k, scale, weights, starts, ends, select_k)
    logits = fp8_mqa_logits_tiled(q, (k, scale), weights, starts, ends)
    _assert_same_selection(tiled, dense, logits, starts, ends, select_k,
                           "glm-shapes")


# ---------------------------------------------------------------------------
# The auto threshold: a blanket flag is the wrong shape, because the tiled path
# is a memory trade that costs ~3% in time. These gates pin the decision.
# ---------------------------------------------------------------------------

def test_mode_defaults_to_auto_when_unset(monkeypatch):
    """Unset must mean "auto", not "off": a missing variable must not quietly
    disable the only path that can serve a >190K-column request."""
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.delenv("VLLM_GFX906_TILED_TOPK", raising=False)
    assert tt.tiled_topk_mode() == "auto"
    # And auto must be dense for every context this config serves today:
    # max_model_len 65536 -> 65536/4 = 16384 columns.
    assert tt.should_use_tiled_topk(16_384, 2048) is False


def test_mode_parsing(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt

    cases = {
        "1": "on", "on": "on", "true": "on", "ALWAYS": "on",
        "0": "off", "off": "off", "false": "off", "never": "off",
        "auto": "auto", "": "auto", "banana": "auto",
    }
    for raw, want in cases.items():
        monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", raw)
        assert tt.tiled_topk_mode() == want, (raw, tt.tiled_topk_mode())


def test_auto_is_dense_below_the_threshold(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "auto")
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK_MIN_CTX", "131072")
    # Today's production shape: max_model_len 65536, so cols <= 65536.
    assert tt.should_use_tiled_topk(65_536, 2048) is False
    assert tt.should_use_tiled_topk(131_072, 2048) is False  # not ABOVE it
    assert tt.should_use_tiled_topk(131_073, 2048) is True


def test_forcing_on_and_off_overrides_the_threshold(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK_MIN_CTX", "131072")
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "1")
    assert tt.should_use_tiled_topk(1024, 2048) is True
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "0")
    assert tt.should_use_tiled_topk(1_048_576, 2048) is False


def test_fp4_and_capture_always_take_dense(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "1")
    assert tt.should_use_tiled_topk(1_048_576, 2048, use_fp4_cache=True) is False
    assert tt.should_use_tiled_topk(1_048_576, 2048, capturing=True) is False


def test_unparseable_threshold_falls_back_to_the_default(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK_MIN_CTX", "not-a-number")
    assert tt.min_ctx_columns() == tt.DEFAULT_MIN_CTX_COLUMNS


def test_auto_threshold_keeps_the_dense_buffer_modest():
    """Pin the default so a future bump cannot silently consume the budget.

    Dense buffer = rows x cols x 4 B and the activation budget is ~1.46 GiB,
    of which ~1.0 GiB is the MLA chunked-prefill workspace. Keep the dense
    buffer at or below 256 MiB (0.25 GiB) so the two stay inside the
    reservation.
    """
    from vllm.models.glm5next.amd import tiled_topk as tt
    dense_gib = tt.DEFAULT_MIN_CTX_COLUMNS * 2048 * 4 / (1024 ** 3)
    assert dense_gib <= 0.25 + 1e-9, dense_gib
    # ~128K context, i.e. twice today's max_model_len -- not a production change.
    assert tt.DEFAULT_MIN_CTX_COLUMNS == 32_768


def test_columns_are_context_over_the_kpool_ratio():
    """cols = context / index_kpool, measured served, not assumed.

    Assuming cols == context over-estimates the dense buffer by 4x, which is
    exactly the error that made the first version of this threshold 4x too
    high.
    """
    import json
    cfg = json.load(open(os.path.join(os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP"), "config.json")))
    kpool = (cfg.get("text_config") or cfg).get("index_kpool", 4)
    for ctx, measured_cols in ((14_094, 3_523), (21_445, 5_361)):
        assert abs(ctx / kpool - measured_cols) / measured_cols < 0.01


def test_default_is_dense_for_todays_production_context(monkeypatch):
    """max_model_len 65536 -> 16384 cols -> far below the default threshold."""
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "auto")
    monkeypatch.delenv("VLLM_GFX906_TILED_TOPK_MIN_CTX", raising=False)
    assert tt.should_use_tiled_topk(16_384, 2048) is False
    # and long context does cross over
    assert tt.should_use_tiled_topk(131_072, 2048) is True   # ~512K context
    assert tt.should_use_tiled_topk(262_144, 2048) is True   # ~1M context


def test_describe_decision_reports_path_and_buffer(monkeypatch):
    from vllm.models.glm5next.amd import tiled_topk as tt
    monkeypatch.setenv("VLLM_GFX906_TILED_TOPK", "auto")
    d = tt.describe_decision(65536, 2048, False)
    assert "path=dense" in d and "mode=auto" in d
    assert "dense_buffer=512.0MiB" in d
