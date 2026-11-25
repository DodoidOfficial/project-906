# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Capture gate for the gfx906 sparse MLA DECODE path.

Why this exists before a boot instead of after one: the window that proved sparse works at
32k (20261124-1637) also logged why it is slow, in three lines --

    CUDAGraphMode.FULL_AND_PIECEWISE is not supported with Gfx906MLASparseBackend
        backend (support: AttentionCGSupport.NEVER); setting cudagraph_mode=PIECEWISE
    Cudagraph mode PIECEWISE requires piecewise capture, but the loaded model provides
        neither a compiled submodule nor breakable CUDA graphs. Overriding to NONE.
    Attention backend(s) GFX906_MLA_SPARSE cannot update draft decode metadata in place;
        falling back to rebuilding attention metadata eagerly.

So the trained sparse path runs FULLY EAGER, and `VLLM_GFX906_SPARSE_CG` (which raises the
declaration to UNIFORM_BATCH, gfx906_mla_sparse.py:119) was off. Measured per-step kernel
work at 32k adds up to ~53 ms against a ~214 ms step, which is what eager dispatch and
per-step metadata rebuilds are expected to account for. Turning the flag on is the biggest
single lever available, and a capability declaration is a promise: if anything in the
captured region syncs the host, the boot dies at capture. A boot is 5 minutes of eight
GPUs, so the cheap version of that question is asked here first.

What this can and cannot prove:
  * CAN: the sparse decode region -- index conversion, top-k gather and cast, the decode
    attention, and the tiled indexer logits -- captures into a CUDA graph, replays with the
    buffers mutated in place (which is what the engine does between steps: same tensors, new
    contents), and still produces the eager answer.
  * CANNOT: prove the whole engine captures. Metadata building, the indexer's prefill branch
    and the MTP speculator live outside this region, and `VLLM_GFX906_SPARSE_FUSED_DRAFT`
    captures a different region again. A PASS here removes "the attention path cannot be
    captured" from the list; it does not license setting the flag and skipping the boot.

Run: .venv/bin/python -m pytest -q --noconftest tests/gfx906_sparse_decode_capture.py
"""
from __future__ import annotations

import math

import pytest
import torch

D = 512          # kv_lora_rank from the checkpoint (qk_rope_head_dim = 0)
H = 8            # per-TP-rank heads: num_attention_heads 64 / TP 8
TOPK = 2048      # index_topk
BLOCK = 128
CTX = 32768      # the context the degradation was measured at
REPLAYS = 20


def _impl(topk_tokens: int, device) -> object:
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import Gfx906MLASparseImpl

    impl = object.__new__(Gfx906MLASparseImpl)
    impl.kv_lora_rank = D
    impl.scale = 1.0 / math.sqrt(D)
    impl.topk_indices_buffer = torch.zeros((8, topk_tokens), dtype=torch.int32,
                                           device=device)
    impl._split_logged = True
    return impl


def _build(rows: int, ctx: int, device):
    from tests.gfx906_sparse_mla_decode import _metadata

    pages = max(1, (ctx + BLOCK - 1) // BLOCK)
    kv = torch.randn(pages, BLOCK, D, dtype=torch.float16, device=device)
    q = torch.randn(rows, H, D, dtype=torch.float16, device=device)
    # Every row maps ALL pages: a table built with arange(pages).view(rows, -1) would deal
    # pages out between rows and make every tiling change look like a numerics bug.
    bt = (torch.arange(pages, dtype=torch.int32, device=device)
          .unsqueeze(0).expand(rows, pages).contiguous())
    md = _metadata(rows, TOPK, bt, device)
    md.block_size = BLOCK
    md.max_seq_len = ctx
    sel = torch.randint(0, ctx, (H * 0 + 8, TOPK), dtype=torch.int32,
                        device=device)  # 8 buffer rows, first `rows` get used
    return kv, q, bt, md, sel


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="CUDA graph capture needs a GPU")


@needs_cuda
@pytest.mark.parametrize("rows", [1, 3])
def test_sparse_decode_region_captures_and_replays(rows):
    """Capture forward_mqa, mutate inputs in place between replays, compare to eager.

    Mutation is the point. A capture that replays the same constants proves the launch
    sequence is recordable and nothing else; the engine keeps the tensors and replaces their
    contents every step, so the gate has to do the same.
    """
    from vllm.models.glm5next.amd.ops.third_party.kda.kernels import fused_recurrent_kda  # noqa: F401

    dev = torch.device("cuda")
    torch.manual_seed(11)
    kv, q, bt, md, sel = _build(rows, CTX, dev)
    impl = _impl(TOPK, dev)
    impl.topk_indices_buffer[:rows] = sel[:rows]

    # Eager reference on the CURRENT buffer contents.
    ref_e, _ = impl.forward_mqa(q, kv, md, None)
    ref = ref_e.clone()

    # Warm up the allocator on a side stream, then capture. torch requires this order;
    # skipping the warmup makes the capture fail on first-touch allocations, which is a
    # torch requirement and not evidence about the backend.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        impl.forward_mqa(q, kv, md, None)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            out, _ = impl.forward_mqa(q, kv, md, None)
    except Exception as exc:  # a capture failure must be named, not swallowed
        pytest.fail(f"sparse decode region is not capturable: {type(exc).__name__}: "
                    f"{str(exc)[:300]}")
    assert graph is not None

    graph.replay()
    torch.cuda.synchronize()
    assert out.shape == ref.shape
    assert torch.isfinite(out.float()).all(), "captured replay produced non-finite output"
    assert (out.float() - ref.float()).abs().max().item() < 5e-3, (
        "first replay disagrees with eager: the captured region read something other than "
        "the buffers it was handed")

    # Mutate q and the top-k selection IN PLACE, then replay: the answer must follow.
    for i in range(REPLAYS):
        q.normal_()
        impl.topk_indices_buffer[:rows] = torch.randint(
            0, CTX, (rows, TOPK), dtype=torch.int32, device=dev)
        graph.replay()
        torch.cuda.synchronize()
        eager, _ = impl.forward_mqa(q, kv, md, None)
        d = (out.float() - eager.float()).abs().max().item()
        assert torch.isfinite(out.float()).all(), f"replay {i} produced non-finite output"
        assert d < 5e-3, (f"replay {i} stale or wrong vs eager: max|diff|={d:.3e} "
                          f"(a captured region that caches a host-side copy of the "
                          f"selection would fail exactly here)")

    # And the graph must actually be doing something: a replay that silently fell back to
    # eager dispatch would not be much faster, and "captured" would be a label only.
    def timeit(fn, n=10):
        fn(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(n):
            fn()
        e1.record(); torch.cuda.synchronize()
        return e0.elapsed_time(e1) / n

    t_graph = timeit(graph.replay)
    t_eager = timeit(lambda: impl.forward_mqa(q, kv, md, None))
    assert t_graph < t_eager, (
        f"graph replay {t_graph:.3f} ms is not faster than eager {t_eager:.3f} ms: the "
        f"'capture' bought nothing, so the CG declaration would not buy it either")
    print(f"\n  rows={rows}: capture OK, {REPLAYS} mutated replays agree with eager; "
          f"graph {t_graph:.3f} ms vs eager {t_eager:.3f} ms per call")


@pytest.fixture(autouse=True)
def _workspace():
    """The tiled indexer kernel allocates from vLLM's workspace manager, which must be
    initialised BEFORE capture -- a workspace allocation attempted inside a capture fails
    the same way the k_scale copy used to."""
    from vllm.v1.worker.workspace import (
        init_workspace_manager, is_workspace_manager_initialized,
        reset_workspace_manager)
    had = is_workspace_manager_initialized()
    if not had:
        init_workspace_manager(torch.device("cuda"))
    yield
    if not had:
        reset_workspace_manager()


@needs_cuda
def test_tiled_indexer_logits_captures_and_replays():
    """The indexer logits kernel shares the captured region, so it gets its own gate.

    Deliberately NOT skipped on a shape mismatch: this test was silently skipping for a
    whole round because it guessed the call signature, and a skip on a capability gate
    reads as a pass to whoever is deciding whether to boot. It reuses the real suite's
    builders for exactly that reason.
    """
    import tests.gfx906_paged_mqa_tiled as T
    import vllm.v1.attention.ops.rocm_aiter_mla_sparse as R

    dev = torch.device("cuda")
    cache, vals, scales, ctx, bt, max_len = T._make(64, 2, 1, seed=5)
    q, w = T._q_w(1, 2)

    def call():
        return R.fp8_paged_mqa_logits_tiled(q, cache, w, ctx, bt, max_len)

    ref = call()                      # must work: no skip path, a failure here is a failure
    assert torch.isfinite(ref.float()).sum() > 0

    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            out = call()
    except Exception as exc:
        pytest.fail(f"tiled indexer logits are not capturable: "
                    f"{type(exc).__name__}: {str(exc)[:300]}")
    graph.replay(); torch.cuda.synchronize()
    assert out.shape == ref.shape
    assert torch.isfinite(out.float()).sum() > 0, "captured replay is all -inf/NaN"

    # Mutate the query in place and replay: the logits must follow, and out-of-context
    # columns must still be -inf (a stale cached scan would keep the old row live).
    q.copy_(torch.randn_like(q.float()).to(q.dtype))
    graph.replay(); torch.cuda.synchronize()
    fresh = call()
    d = (out.double() - fresh.double()).abs()
    fin = torch.isfinite(fresh.double())
    if (~fin).any():  # this shape may have no padding at all; an empty check proves nothing
        assert torch.isneginf(out[~fin]).all(), "padding columns lost -inf after replay"
    assert d[fin].max().item() < 5e-2, f"replay stale vs fresh: max|diff|={d[fin].max():.3e}"
    print("\n  tiled indexer logits: capture OK, mutated replay agrees with a fresh call")
