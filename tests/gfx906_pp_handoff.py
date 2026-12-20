#!/usr/bin/env python3
"""Offline gate for the two-stage IPC pull handoff.

Run on two GPUs (rank 0 = first stage, rank 1 = last stage):

    HIP_VISIBLE_DEVICES=0,4 python3 tests/gfx906_pp_handoff.py

The gate checks the forward hidden-state path and the reverse sampled/draft
path separately and interleaved, with varying decode batch sizes, a bounded
producer/consumer skew that exercises ring reuse, and a mid-run sequence wrap.
Exact equality is checked after a device sync every iteration so a stale slot
or a race cannot pass as a matching zero.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HIDDEN_WIDTH = 9216  # 3072 hidden * 3 wide-residual streams
MAX_FWD_TOKENS = 12  # max_num_reqs(4) * decode_query_len(3)
MAX_REQS = 4
MAX_SAMPLE_LEN = 3
NUM_SPEC = 2


def worker(rank: int, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", rank=rank, world_size=2)

    from vllm.v1.worker.gpu.pp_handoff import PPHandoff

    h = PPHandoff(
        max_forward_tokens=MAX_FWD_TOKENS,
        hidden_width=HIDDEN_WIDTH,
        dtype=torch.float16,
        max_num_reqs=MAX_REQS,
        max_sample_len=MAX_SAMPLE_LEN,
        num_spec_steps=NUM_SPEC,
        device=device,
        cpu_group=dist.group.WORLD,
    )
    if rank == 0:
        print(
            f"PPHandoff initialized: fwd_max={h.fwd_max_bytes} B "
            f"slot={h.slot_bytes} B ring={h.slot_bytes * 4} B",
            flush=True,
        )

    failures = 0
    ack = torch.zeros(1, dtype=torch.int64)
    tag = torch.ones(1, dtype=torch.int64)

    # ---- forward: rank 0 publishes, rank 1 pulls -------------------------
    iters = args.iters
    n_tokens = [1, 3, 6, 9, 12]
    depth = 2
    for i in range(iters):
        n = n_tokens[i % len(n_tokens)]
        val = float(i + 1)
        if rank == 0:
            src = torch.full(
                (n, HIDDEN_WIDTH), val, dtype=torch.float16, device=device
            )
            h.publish_forward(src)
            if i >= depth:
                dist.recv(ack, src=1)
        else:
            dst = torch.empty(
                (n, HIDDEN_WIDTH), dtype=torch.float16, device=device
            )
            h.pull_forward(dst)
            torch.cuda.synchronize()
            ok = bool(torch.equal(dst, torch.full_like(dst, val)))
            if not ok:
                failures += 1
                if failures <= 3:
                    print(
                        f"fwd mismatch iter={i} n={n} shape={tuple(dst.shape)} "
                        f"first={dst.flatten()[0].item()} last={dst.flatten()[-1].item()} "
                        f"nz={int(torch.count_nonzero(dst).item())}",
                        flush=True,
                    )
            if i < iters - depth:
                dist.send(tag, dst=0)
    dist.barrier()

    # ---- reverse: rank 1 publishes, rank 0 pulls -------------------------
    empty_draft = torch.empty(0, dtype=torch.int64, device=device)
    for i in range(iters):
        nreq = (i % MAX_REQS) + 1
        if rank == 1:
            sampled = torch.arange(
                nreq * MAX_SAMPLE_LEN, dtype=torch.int64, device=device
            ).view(nreq, MAX_SAMPLE_LEN) + i * 100
            ns = torch.full((nreq,), (i % 7) + 1, dtype=torch.int32, device=device)
            nr = torch.full((nreq,), i % 3, dtype=torch.int32, device=device)
            draft = torch.arange(
                nreq * NUM_SPEC, dtype=torch.int64, device=device
            ).view(nreq, NUM_SPEC) + i * 1000
            h.publish_reverse(sampled, ns, nr, draft)
            if i >= depth:
                dist.recv(ack, src=0)
        else:
            sampled = torch.empty(
                (nreq, MAX_SAMPLE_LEN), dtype=torch.int64, device=device
            )
            combined = torch.empty(2, nreq, dtype=torch.int32, device=device)
            draft = torch.empty(
                (nreq, NUM_SPEC), dtype=torch.int64, device=device
            )
            h.pull_reverse(sampled, combined[0], combined[1], draft)
            torch.cuda.synchronize()
            exp_sampled = (
                torch.arange(
                    nreq * MAX_SAMPLE_LEN, dtype=torch.int64, device=device
                ).view(nreq, MAX_SAMPLE_LEN)
                + i * 100
            )
            exp_ns = torch.full(
                (nreq,), (i % 7) + 1, dtype=torch.int32, device=device
            )
            exp_nr = torch.full((nreq,), i % 3, dtype=torch.int32, device=device)
            exp_draft = (
                torch.arange(
                    nreq * NUM_SPEC, dtype=torch.int64, device=device
                ).view(nreq, NUM_SPEC)
                + i * 1000
            )
            ok = (
                torch.equal(sampled, exp_sampled)
                and torch.equal(combined[0], exp_ns)
                and torch.equal(combined[1], exp_nr)
                and torch.equal(draft, exp_draft)
            )
            if not ok:
                failures += 1
                if failures <= 3:
                    print(
                        f"rev mismatch iter={i} nreq={nreq} "
                        f"sampled={sampled.flatten()[:4].tolist()} "
                        f"ns={combined[0].tolist()} nr={combined[1].tolist()} "
                        f"draft={draft.flatten()[:4].tolist()}",
                        flush=True,
                    )
            if i < iters - depth:
                dist.send(tag, dst=1)
    dist.barrier()

    # ---- interleaved pipeline loop + latency ----------------------------
    n_tok = 3
    t0 = 0.0
    if rank == 0:
        t0 = time.perf_counter()
    for i in range(args.bench_iters):
        if rank == 0:
            src = torch.full(
                (n_tok, HIDDEN_WIDTH),
                float((i % 100) + 1),
                dtype=torch.float16,
                device=device,
            )
            h.publish_forward(src)
        else:
            dst = torch.empty(
                (n_tok, HIDDEN_WIDTH), dtype=torch.float16, device=device
            )
            h.pull_forward(dst)
            torch.cuda.synchronize()
            if not bool(torch.equal(dst, torch.full_like(dst, float((i % 100) + 1)))):
                failures += 1
            # reverse publish back
            nreq = 1
            sampled = torch.full(
                (nreq, MAX_SAMPLE_LEN), i, dtype=torch.int64, device=device
            )
            ns = torch.ones(nreq, dtype=torch.int32, device=device)
            nr = torch.zeros(nreq, dtype=torch.int32, device=device)
            draft = torch.full(
                (nreq, NUM_SPEC), i + 1, dtype=torch.int64, device=device
            )
            h.publish_reverse(sampled, ns, nr, draft)
        if rank == 0:
            rs = torch.empty(1, MAX_SAMPLE_LEN, dtype=torch.int64, device=device)
            combined = torch.empty(2, 1, dtype=torch.int32, device=device)
            rd = torch.empty(1, NUM_SPEC, dtype=torch.int64, device=device)
            h.pull_reverse(rs, combined[0], combined[1], rd)
            torch.cuda.synchronize()
            if not (
                int(rs[0, 0].item()) == i
                and int(combined[0, 0].item()) == 1
                and int(combined[1, 0].item()) == 0
                and int(rd[0, 0].item()) == i + 1
            ):
                failures += 1
    dist.barrier()
    if rank == 0:
        dt = time.perf_counter() - t0
        print(
            f"interleaved {args.bench_iters} rounds: "
            f"{dt / args.bench_iters * 1e6:.1f} us/round (host+sync)",
            flush=True,
        )

    # ---- empty draft (num_spec==0 path) ---------------------------------
    h0 = PPHandoff(
        max_forward_tokens=MAX_FWD_TOKENS,
        hidden_width=HIDDEN_WIDTH,
        dtype=torch.float16,
        max_num_reqs=MAX_REQS,
        max_sample_len=1,
        num_spec_steps=0,
        device=device,
        cpu_group=dist.group.WORLD,
    )
    empty_draft0 = torch.empty(0, dtype=torch.int64, device=device)
    for i in range(5):
        if rank == 1:
            sampled = torch.full(
                (1, 1), i, dtype=torch.int64, device=device
            )
            ns = torch.ones(1, dtype=torch.int32, device=device)
            nr = torch.zeros(1, dtype=torch.int32, device=device)
            h0.publish_reverse(sampled, ns, nr, empty_draft0)
        else:
            sampled = torch.empty(1, 1, dtype=torch.int64, device=device)
            combined = torch.empty(2, 1, dtype=torch.int32, device=device)
            h0.pull_reverse(sampled, combined[0], combined[1], empty_draft0)
            torch.cuda.synchronize()
            if int(sampled[0, 0].item()) != i:
                failures += 1
        dist.barrier()
    del h0, h

    total = torch.tensor([failures], dtype=torch.int64)
    dist.all_reduce(total)
    if rank == 0:
        print(f"TOTAL failures = {int(total.item())}", flush=True)
    dist.destroy_process_group()
    if int(total.item()) != 0:
        sys.exit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--bench-iters", type=int, default=50)
    ap.add_argument("--port", type=int, default=29731)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("no GPU; skipping")
        return 0
    n = torch.cuda.device_count()
    if n < 2:
        print(f"needs 2 visible GPUs, found {n}; skipping")
        return 0
    import vllm.v1.worker.gpu.pp_handoff  # noqa: F401  (fail early in parent)

    mp.spawn(worker, args=(args,), nprocs=2, join=True)
    print("PP HANDOFF GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
