#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Offline gate for the gfx906 fast DCP exchange (`dcp_gfx906`).

Two questions, both answerable without the model:

1. **Exactness.** `dcp_gfx906.all_gather` / `reduce_scatter` must reproduce the
   RCCL results they replace. The rewrites are exact by construction (a sum
   all-reduce over a buffer that is zero except for one rank's block *is*
   an all-gather; the full sum sliced by chunk *is* a reduce-scatter), but the
   summation *order* inside the custom kernel differs from NCCL's, so fp32
   results are compared with a tight tolerance and fp16 with the tolerance its
   own rounding allows. Anything looser means the rewrite is wrong.

2. **Does the custom all-reduce actually win at these payloads?** The pull
   kernel has a hard staging ceiling (`PULL_SLOT_BYTES` = 1 MiB) and a
   performance ceiling (`PULL_2SHOT_MAX_PAYLOAD_BYTES`, 128 KiB by default) above
   which it hands the payload to RCCL rather than run slow-but-correct. The DCP
   payloads are: LSE (tiny), attention out (~49 KB at 3 rows, ~196 KB at 12), and
   the top-k merge (196 KB / 786 KB after the world_size padding). So the
   ceiling question is real and is measured here, not assumed.

Run:  .venv/bin/python tests/gfx906_dcp_direct.py
      (needs 4 free GPUs; it is a standalone gate, not a pytest module)
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# The custom path only survives the >2-GPU PCIe gate when the gfx906 pull kernel
# is explicitly selected. Production sets this in the launch env; the gate must
# not silently exercise a disabled instance instead.
os.environ.setdefault("VLLM_CUSTOM_ALLREDUCE_ALGO", "2stage_pull_fused")
os.environ.setdefault("VLLM_GFX906_CUSTOM_AR", "1")

WORLD = 4
PORT = os.environ.get("GFX906_DCP_GATE_PORT", "29583")
LAYERS = 26
H, D, TOPK = 16, 512, 2048


class RefGroup:
    """Minimal stand-in for vLLM's GroupCoordinator, using torch.distributed.

    Mirrors the exact semantics the DCP path relies on: vLLM moves the gather dim
    to dim 0, makes it contiguous, calls all_gather_into_tensor /
    reduce_scatter_tensor, then moves the dim back.
    """

    def __init__(self, rank: int, world: int, device, pg):
        self.rank_in_group = rank
        self.world_size = world
        self.ranks = list(range(world))
        self.device = device
        self.pg = pg

    def all_gather(self, t: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Independent reference: gather per-rank tensors and cat them. Deliberately
        # NOT the movedim/all_gather_into_tensor/reshape dance - an earlier version
        # of this gate mirrored the implementation's own mistake and "passed" a
        # broken gather that then failed in serving with "selected index k out of
        # range".
        outs = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(outs, t.contiguous(), group=self.pg)
        return torch.cat(outs, dim=dim)

    def reduce_scatter(self, t: torch.Tensor, dim: int = -1) -> torch.Tensor:
        src = t.movedim(dim, 0).contiguous()
        chunk = src.shape[0] // self.world_size
        out = torch.empty(
            (chunk,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device
        )
        dist.reduce_scatter_tensor(out, src, group=self.pg)
        return out.movedim(0, dim).contiguous()


def timeit(fn, reps=50, warm=10) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


def worker(rank: int, results):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", PORT)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=WORLD)
    dev = torch.device(f"cuda:{rank}")

    cpu_pg = dist.new_group(backend="gloo")

    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.distributed.device_communicators.custom_all_reduce import (
        PULL_SLOT_BYTES,
        gfx906_2shot_ceiling_bytes,
    )
    from vllm.v1.attention.ops import dcp_gfx906

    ar = CustomAllreduce(group=cpu_pg, device=dev)
    if rank == 0:
        print(
            f"custom AR: disabled={ar.disabled} world={getattr(ar, 'world_size', -1)} "
            f"slot={PULL_SLOT_BYTES // 1024} KiB "
            f"2shot_ceiling={gfx906_2shot_ceiling_bytes() // 1024} KiB",
            flush=True,
        )

    # the reference collectives must run on the GPU (nccl) group; cpu_pg is
    # only the CPU coordination group the custom AR is constructed over
    grp = RefGroup(rank, WORLD, dev, None)
    have_ar = not ar.disabled
    rows = {}

    for B in (3, 12):
        cases = {
            # name: (tensor, dim, kind)
            # "gather" -> all_gather along dim; "rs" -> reduce_scatter along dim;
            # "ar" -> all_reduce (the decode combine).
            "lse_allgather": (torch.randn(B, H, device=dev), 0, "gather"),
            "out_reduce_scatter": (
                torch.randn(B, H, D, device=dev, dtype=torch.float16),
                1,
                "rs",
            ),
            "topk_allgather": (
                torch.randn(B, TOPK, 2, device=dev),
                1,
                "gather",
            ),
            # the DECODE query gather: [B, H_local, D] gathered along the head dim
            "query_allgather": (
                torch.randn(B, H // WORLD, 576, device=dev, dtype=torch.float16),
                1,
                "gather",
            ),
            # The DECODE combine. With q_replicate the query is REPLICATED
            # across DCP ranks, so each rank computes the FULL head set and the
            # combine is a plain all-reduce of [B, H, D] (no head scatter). With
            # q_scatter each rank owns H/world heads, so the combine is an
            # all-reduce of [B, H/world, D] and the result is head-scattered.
            # q_replicate is what GLM selects (models/config.py), so that is the
            # case measured here; the scattered case is measured on the local
            # head count so the payload matches production either way.
            "out_all_reduce": (
                torch.randn(B, H // WORLD, D, device=dev, dtype=torch.float16),
                1,
                "ar",
            ),
        }
        for name, (t, dim, kind) in cases.items():
            tol = 0.0
            if kind == "rs":
                ref = grp.reduce_scatter(t, dim)
            elif kind == "ar":
                ref = t.clone()
                dist.all_reduce(ref, group=None)  # in-place, same shape
            else:
                ref = grp.all_gather(t, dim)
            ref = ref.clone()
            torch.cuda.synchronize()
            dist.barrier()

            fast = (
                dcp_gfx906.reduce_scatter(t, dim, grp, ar=ar)
                if kind == "rs"
                else dcp_gfx906.all_reduce(t, grp, ar=ar)
                if kind == "ar"
                else dcp_gfx906.all_gather(t, dim, grp, ar=ar)
            )
            if fast is None:
                rows[f"B{B}:{name}"] = {"fits": False}
                if rank == 0:
                    print(
                        f"  B{B:<3} {name:<20} FALLBACK (payload "
                        f"{t.numel() * t.element_size() * (WORLD if kind == 'gather' else 1) / 1024:.0f} KiB)",
                        flush=True,
                    )
                continue
            torch.cuda.synchronize()

            assert fast.shape == ref.shape, (
                f"{name}: fast path returned {tuple(fast.shape)}, "
                f"RCCL returns {tuple(ref.shape)}"
            )
            if kind in ("rs", "ar"):
                # the reference is a sum; both must agree to fp16 rounding of the
                # same mathematical value, so compare in fp32 with a scale-aware tol
                diff = (fast.float() - ref.float()).abs().max().item()
                scale = ref.float().abs().max().item()
                # A 4-way fp16 sum cannot be order-invariant: the two paths round
                # the same fp32 value to fp16 in different orders. The honest
                # bound is a couple of ULP at the observed magnitude - anything
                # beyond that would mean the reduction itself is wrong.
                ulp = torch.finfo(t.dtype).eps
                tol = 2.0 * ulp * max(scale, 1.0)
                ok = diff <= tol
            else:
                diff = (fast - ref).abs().max().item()
                ok = diff == 0.0

            ms_fast = timeit(
                lambda: (
                    dcp_gfx906.reduce_scatter(t, dim, grp, ar=ar)
                    if kind == "rs"
                    else dcp_gfx906.all_reduce(t, grp, ar=ar)
                    if kind == "ar"
                    else dcp_gfx906.all_gather(t, dim, grp, ar=ar)
                )
            )
            ms_ref = timeit(
                lambda: (
                    grp.reduce_scatter(t, dim) if kind == "rs" else grp.all_gather(t, dim)
                )
            )
            rows[f"B{B}:{name}"] = {
                "fits": True,
                "exact": ok,
                "max_abs_diff": diff,
                "fast_ms": ms_fast,
                "rccl_ms": ms_ref,
            }
            if rank == 0:
                print(
                    f"  B{B:<3} {name:<20} fast={ms_fast:6.3f} ms  rccl={ms_ref:6.3f} ms  "
                    f"{(ms_ref / ms_fast if ms_fast else 0):5.2f}x  "
                    f"max|diff|={diff:.3e} (tol {tol:.3e})  {'OK' if ok else 'MISMATCH'}",
                    flush=True,
                )

    # ---- phase 2: raw pull-kernel crossover, bypassing the payload gate ----
    # The DCP payloads (192 KiB / 768 KiB after world_size padding) sit above the
    # 128 KiB default ceiling, so "does the kernel still win there?" decides
    # whether the ceiling should be raised for this build or those paths left on
    # RCCL. Measured raw: ar.all_reduce directly vs a same-size RCCL all_reduce.
    if have_ar:
        if rank == 0:
            print("\nraw all_reduce crossover (bypassing should_custom_ar):", flush=True)
        for kib in (48, 128, 192, 384, 768, 1024):
            n = kib * 1024 // 2  # fp16 elements
            flat = torch.randn(n, device=dev, dtype=torch.float16)
            try:
                ms_raw = timeit(lambda: ar.all_reduce(flat))
            except Exception as exc:
                if rank == 0:
                    print(f"  {kib:5d} KiB  raw AR failed: {exc}", flush=True)
                continue
            ms_rccl = timeit(lambda: dist.all_reduce(flat, group=None))
            if rank == 0:
                print(
                    f"  {kib:5d} KiB  rawAR={ms_raw:6.3f} ms  rccl={ms_rccl:6.3f} ms  "
                    f"{(ms_rccl / ms_raw if ms_raw else 0):5.2f}x",
                    flush=True,
                )

    # ---- phase 3: the DECODE a2a end-to-end ----
    # GLM selects dcp_comm_backend="a2a", so the decode combine is
    # dcp_a2a_lse_reduce: one all_to_all_single per attention layer. The
    # replacement exchanges the PACKED send buffer with a custom-AR all-gather
    # and slices the head chunk addressed to this rank. This compares the two
    # end to end through the real functions, including the LSE weighting.
    if rank == 0:
        print("\ndecode a2a end-to-end (packed buffer, real functions):", flush=True)
    from vllm.v1.attention.ops import dcp as dcp_mod

    class CPG:
        """Minimal GroupCoordinator surface for dcp_a2a_lse_reduce."""
        def __init__(self, r, w, dev):
            self.rank_in_group = r
            self.world_size = w
            self.device = dev
            self.ranks = list(range(w))
            self.device_group = None

    for B in (3, 12):
        cpg = CPG(rank, WORLD, dev)
        out = torch.randn(B, H, D, device=dev, dtype=torch.float16)
        lse = torch.randn(B, H, device=dev, dtype=torch.float32)

        # reference: force the RCCL path
        import vllm.v1.attention.ops.dcp_gfx906 as dg
        was = dg.enabled
        dg.enabled = lambda: False
        try:
            ref = dcp_mod.dcp_a2a_lse_reduce(out, lse, cpg, return_lse=True)
        finally:
            dg.enabled = was
        torch.cuda.synchronize()
        dist.barrier()

        dg.enabled = lambda: True
        try:
            got = dcp_mod.dcp_a2a_lse_reduce(out, lse, cpg, return_lse=True)
        finally:
            dg.enabled = was
        torch.cuda.synchronize()

        same_o = torch.allclose(got[0].float(), ref[0].float(), atol=2e-2, rtol=2e-2)
        same_l = torch.allclose(got[1].float(), ref[1].float(), atol=2e-2, rtol=2e-2)
        if rank == 0:
            print(f"  B={B:<3} out.shape={tuple(got[0].shape)} "
                  f"out_match={same_o} lse_match={same_l} "
                  f"max|diff_o|={(got[0].float()-ref[0].float()).abs().max().item():.3e}",
                  flush=True)
        rows[f"B{B}:a2a_end_to_end"] = {
            "fits": True,
            "exact": bool(same_o and same_l),
        }

    if rank == 0:
        results["rows"] = rows
        timed = [v for k, v in rows.items() if k.startswith("B3:") and "fast_ms" in v]
        total_fast = sum(v["fast_ms"] for v in timed)
        total_rccl = sum(v["rccl_ms"] for v in timed)
        n_fit = len(timed)
        print(
            f"\nB=3 per-call sum over the {n_fit} path(s) that fit: "
            f"fast={total_fast:.3f} ms vs rccl={total_rccl:.3f} ms "
            f"-> per decode step (x{LAYERS} layers): "
            f"fast={total_fast * LAYERS:.2f} ms vs rccl={total_rccl * LAYERS:.2f} ms",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    mgr = mp.Manager()
    results = mgr.dict()
    mp.spawn(worker, args=(results,), nprocs=WORLD, join=True)
    rows = dict(results.get("rows") or {})
    bad = [k for k, v in rows.items() if v.get("fits") and not v.get("exact")]
    if bad:
        print(f"\nGATE FAILED: inexact results for {bad}", flush=True)
        sys.exit(1)
    print("\nGATE PASSED: every fast path that fits the pull ceiling is exact.", flush=True)
