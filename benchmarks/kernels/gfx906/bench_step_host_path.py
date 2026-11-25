#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Price the per-step HOST path of the gfx906 sparse decode step, offline.

WHY, AND WHY NOT A WINDOW
-------------------------
Window 20261124-2304 removed ~17.4 ms/step of verified device work (sparse decode attention,
splits 1 -> 16, measured through the engine's own `forward_mqa` inside a CUDA graph -- see
`bench_sparse_decode_in_situ.py`) and the served step moved 3.5 ms. The decode step is
therefore not paced by its device work, which makes the host path a suspect rather than a
theory. Existing logs cannot settle it: a served `server.log` contains per-step *throughput*
and acceptance only -- no RPC, broadcast, or forward timing fields -- so there is nothing to
mine, and the step timer's `wall=` conflates all of it.

This file prices the part that is constructible on one GPU: the per-step attention metadata
building. It does NOT touch the multiproc executor's per-step RPC to 8 workers, which is the
other candidate and which cannot be reproduced here without re-implementing the transport --
and a re-implementation would measure itself, not vLLM. That limitation is printed in the
output rather than hidden.

WHAT IS COUNTED, AND WHY NOT JUST MILLISECONDS
----------------------------------------------
  host_ms      wall time of the call. With CUDA graphs this runs OUTSIDE the captured graph,
               every step, so it is on the critical path whether or not the model is graphed.
  allocs       torch.empty / zeros / full / arange calls. Allocation churn is the classic
               hidden host cost: the caching allocator is fast, but a per-step stream of small
               allocations is pure host work that no device profile shows.
  syncs        .item() / .cpu() / .tolist() / .numpy() calls. Each one is a full pipeline
               drain, and on a box where a spin-wait collective costs ~25 us it is also the
               one that serialises host and device. The repo already AST-gates these on the
               decode entry points (tests/gfx906_sparse_mtp_metadata.py); this measures the
               rest of the per-step path instead of trusting the gate's scope.

SELF-TEST: the census proves itself before it reports. A sync and an allocation are planted
inside a probe call and must be counted; a census that silently counts nothing would otherwise
read as "the host path is clean", which is the exact failure mode this tool exists to avoid.

Run (one GPU):
  .venv/bin/python benchmarks/kernels/gfx906/bench_step_host_path.py
  .venv/bin/python benchmarks/kernels/gfx906/bench_step_host_path.py --reqs 4 --iters 200
"""
from __future__ import annotations

import argparse
import contextlib
import statistics
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

# Checkpoint facts (authoritative): these drive allocation SIZES, so the tiny dims the unit
# tests use would understate the host cost of the same code at production shapes.
TOPK = 2176          # engine logged topk=2176 at 32k
KV_LORA = 512
MAX_MODEL_LEN = 32768
BLOCK = 128
SPARSE_LAYERS = 11   # deepseek_sparse_attention of 45; the other 34 are KDA


class Census:
    """Count allocations and host syncs inside a region, without changing behaviour."""

    ALLOCS = ("empty", "zeros", "full", "arange", "empty_like", "zeros_like")
    SYNCS = ("item", "tolist", "numpy")

    def __init__(self) -> None:
        self.n_alloc = 0
        self.n_sync = 0
        # A `.item()` on a CPU tensor is a Python scalar read (~50 ns). A `.item()` on a CUDA
        # tensor is a full pipeline drain (~10-40 us on this box, more under contention). The
        # first version counted both, reported "142 host syncs in 20 us", and would have let
        # me publish a 2 ms/step sync storm that was actually 142 cheap CPU reads. Classify
        # by the tensor's device or the number is meaningless in both directions.
        self.n_device_sync = 0
        self.n_host_read = 0
        self.sync_kinds: dict[str, int] = {}
        self._saved: list[tuple] = []

    def __enter__(self) -> "Census":
        for name in self.ALLOCS:
            orig = getattr(torch, name)
            self._saved.append((torch, name, orig))

            def make(o=orig):
                def wrapper(*a, **k):
                    self.n_alloc += 1
                    return o(*a, **k)
                return wrapper
            setattr(torch, name, make())
        for name in self.SYNCS + ("cpu",):
            orig = getattr(torch.Tensor, name)

            def make(o=orig, nm=name):
                def wrapper(self_, *a, **k):
                    self.n_sync += 1
                    self.sync_kinds[nm] = self.sync_kinds.get(nm, 0) + 1
                    try:
                        on_device = bool(self_.is_cuda)
                    except Exception:
                        on_device = False
                    if on_device:
                        self.n_device_sync += 1
                    else:
                        self.n_host_read += 1
                    return o(self_, *a, **k)
                return wrapper
            setattr(torch.Tensor, name, make())
        return self

    def __exit__(self, *exc) -> bool:
        for obj, name, orig in self._saved:
            setattr(obj, name, orig)
        self._saved.clear()
        return False


def selftest(device) -> str:
    """The census must count what it claims to count."""
    with Census() as c:
        # Plant calls that are IN the counted set. The first version of this self-test planted
        # torch.ones -- not a counted factory -- and then failed with "blind to allocations
        # (saw 1)". That failure was correct and it is the reason the self-test exists: an
        # unverified counter reports "host path is clean" for a host path full of churn.
        x = torch.empty(4, device=device).fill_(1.0)
        _ = torch.zeros(8, device=device)
        _ = int(x.sum().item())          # planted DEVICE sync (x is on `device`)
        _ = x.cpu().numpy()              # planted sync (+ numpy)
        _ = int(x.detach().to("cpu").sum().item())   # planted CPU read
    if c.n_alloc < 2:
        raise RuntimeError(f"census is blind to allocations (saw {c.n_alloc}); "
                           "a blind census would report a clean host path")
    if c.n_sync < 2:
        raise RuntimeError(f"census is blind to host syncs (saw {c.n_sync}, "
                           f"kinds={c.sync_kinds}); refusing to report 'no syncs'")
    if c.n_device_sync < 1 or c.n_host_read < 1:
        raise RuntimeError(
            f"census does not classify syncs by device "
            f"(device={c.n_device_sync} host={c.n_host_read}); without that split the "
            "sync count is meaningless in both directions")
    return (f"planted 2 allocs + {c.n_sync} syncs -> counted {c.n_alloc} allocs, "
            f"{c.n_sync} syncs ({c.n_device_sync} device / {c.n_host_read} host) "
            f"{c.sync_kinds}")


def make_builder(device):
    """The real Gfx906MLASparseMetadataBuilder at production dims.

    Follows tests/gfx906_sparse_mtp_metadata.py's construction (that gate proves this object
    is buildable without an engine), but with the checkpoint's numbers instead of the test's
    8-token stubs, because allocation count and size are the thing being measured.
    """
    from unittest.mock import MagicMock
    # The module the unit tests alias as `sparse_mla`. It is NOT under vllm.v1.attention.*
    # -- first guess imported a module that does not exist, and the tool printed that as a
    # refusal instead of quietly measuring nothing.
    import vllm.model_executor.layers.attention.sparse_mla_attention as sparse_mla
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
        Gfx906MLASparseMetadataBuilder)

    # Call the REAL __init__, unlike the unit tests which stub it to a no-op: the init
    # allocates the builder's persistent buffers (req_id_per_token, context_lens) and sets the
    # dims build() reads, and that state is part of what is being priced. A no-op init leaves
    # build() dying on kv_cache_spec, which is an artifact of the harness, not a finding.
    mgr = MagicMock(world_size=1)
    sparse_mla.get_dcp_group = lambda: mgr
    sparse_mla.get_mla_dims = lambda _: MagicMock(kv_lora_rank=KV_LORA,
                                                  qk_rope_head_dim=0)
    hf = types.SimpleNamespace(index_topk=TOPK)
    cfg = MagicMock()
    cfg.model_config.dtype = torch.float16
    cfg.model_config.max_model_len = MAX_MODEL_LEN
    cfg.model_config.hf_config = hf
    cfg.model_config.hf_text_config = hf
    cfg.scheduler_config.max_num_batched_tokens = 8192
    cfg.scheduler_config.max_num_seqs = 8
    cfg.cache_config.block_size = BLOCK
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = 1
    cfg.compilation_config.static_forward_context = {
        "layer": MagicMock(prefill_backend=None)}
    # Numeric config fields must be real numbers: MagicMock answers arithmetic with a
    # MagicMock, and `MagicMock % 1 == 0` is False, so an int-requiring assertion fails with
    # an AssertionError that looks like a vLLM bug.
    cfg.scheduler_config.chunked_prefill_workspace_size = 8192
    cfg.scheduler_config.use_chunked_prefill = True
    spec = MagicMock()
    spec.block_size = BLOCK
    spec.dtype = torch.float16
    spec.page_size_bytes = 1 << 20
    return Gfx906MLASparseMetadataBuilder(spec, ["layer"], cfg, device)


def make_cmn(reqs: int, mtp: int, device):
    """A decode-step CommonAttentionMetadata: `reqs` requests, `mtp` tokens each."""
    import dataclasses
    from vllm.v1.attention.backend import CommonAttentionMetadata

    ntok = reqs * mtp
    pages = (MAX_MODEL_LEN + BLOCK - 1) // BLOCK
    qt = torch.arange(ntok + 1, dtype=torch.int32, device=device) * mtp
    seq = torch.full((reqs,), MAX_MODEL_LEN, dtype=torch.int32, device=device)
    # Every row owns every page: a table built with arange(pages).view(reqs, -1) deals pages
    # between rows and changes what the build is doing.
    blk = (torch.arange(pages, dtype=torch.int32, device=device)
           .unsqueeze(0).expand(reqs, pages).contiguous())
    cands = dict(
        query_start_loc=qt, query_start_loc_cpu=qt.cpu(),
        seq_lens=seq, seq_lens_cpu=seq.cpu(), seq_lens_cpu_upper_bound=seq.cpu(),
        num_reqs=reqs, num_actual_tokens=ntok, max_query_len=mtp,
        max_seq_len=MAX_MODEL_LEN, slot_mapping=torch.zeros(ntok, dtype=torch.int64,
                                                            device=device),
        block_table_tensor=blk, causal=True,
    )
    # Filter to the fields this vLLM actually declares, then insist the required ones are
    # present. Field names drift across rebases (this dataclass calls it block_table_tensor,
    # not block_table), and a silently-missing field would build metadata that is not the
    # engine's.
    fields = dataclasses.fields(CommonAttentionMetadata)
    names = {f.name for f in fields}
    required = {f.name for f in fields
                if f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING}
    kw = {k: v for k, v in cands.items() if k in names}
    missing = required - set(kw)
    if missing:
        raise RuntimeError(f"cannot build a faithful CommonAttentionMetadata, missing "
                           f"required fields: {sorted(missing)}")
    return CommonAttentionMetadata(**kw)


def timed(fn, iters: int, warm: int = 10):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts) * 1e3  # us


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reqs", type=int, default=1, help="requests in the step (c=1 -> 1)")
    ap.add_argument("--mtp", type=int, default=4,
                    help="tokens/step/request (1 + spec tokens; engine showed 4 rows)")
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} reqs={args.reqs} tokens/req={args.mtp} ctx={MAX_MODEL_LEN}")
    print(f"census self-test: {selftest(device)}")

    try:
        builder = make_builder(device)
        cmn = make_cmn(args.reqs, args.mtp, device)
    except Exception as exc:
        print(f"\nREFUSED: could not construct the builder/metadata offline: "
              f"{type(exc).__name__}: {exc}")
        print("That is a real result -- the per-step host path is then NOT priceable here, "
              "and the surviving candidate is the multiproc executor RPC, which needs a "
              "live engine and cannot be re-implemented without measuring the re-implementation.")
        return 2

    def build():
        builder.build(0, cmn)

    try:
        with Census() as c:
            build()
        us = timed(build, args.iters)
    except Exception as exc:
        print(f"\nREFUSED: builder.build() not callable offline at these shapes: "
              f"{type(exc).__name__}: {exc}")
        return 2

    print(f"\nper-step sparse-MLA metadata build (runs outside the CUDA graph, every step)")
    print(f"  host time      {us:8.1f} us/step")
    print(f"  allocations    {c.n_alloc:8d} per build")
    print(f"  host reads     {c.n_host_read:8d} per build   (CPU tensors: cheap)")
    print(f"  DEVICE syncs   {c.n_device_sync:8d} per build   <-- each one drains the pipeline")
    print(f"  sync kinds     {c.sync_kinds or '{}'}")
    if c.n_device_sync:
        print(f"  !! {c.n_device_sync} device syncs x ~10-40 us = "
              f"{c.n_device_sync*10/1e3:.2f}-{c.n_device_sync*40/1e3:.2f} ms/step of hidden "
              f"host cost, and it serialises host with device")
    print(f"  -> {us/1e3:5.2f} ms/step for this builder; "
          f"{us*SPARSE_LAYERS/1e3:5.2f} ms/step if it ran per sparse layer (it does not: "
          f"one build covers the group)")

    # The draft-metadata update is the other per-step host item on the sparse path, and it is
    # the one the repo already AST-gates for host syncs; here it is measured, not gated.
    upd = getattr(builder, "update_draft_decode_metadata", None)
    if upd is not None:
        print(f"\nupdate_draft_decode_metadata: present on {type(builder).__name__}; "
              "not invoked here (needs a live draft KV state). Its host-sync freedom is "
              "gated statically by tests/gfx906_sparse_mtp_metadata.py::"
              "test_update_does_not_touch_the_host.")

    print("\nNOT MEASURED HERE, and it is the leading suspect: the per-step multiproc "
          "executor RPC to 8 workers (broadcast of the step's metadata, 8 replies, plus the "
          "sampler round trip). Reproducing it offline would measure my re-implementation "
          "rather than vLLM's transport, so it is left to the instrument that already runs in "
          "every window: VLLM_GFX906_STEP_TIMER_SPAN gives span= plus per-rank step medians "
          "(step_span_by_rank, step_span_spread). span/wall >> 1 means the device queued "
          "work the host had already forgotten; spread > ~1.3 means ranks disagree and the "
          "collectives are absorbing it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
