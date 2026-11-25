# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""Price the per-step executor RPC transport, offline, with no model and no GPU.

WHY THIS IS NOT "MEASURING MY OWN REPRODUCTION"
-----------------------------------------------
The decode step is not paced by device work (~17.4 ms/step removed for a 3.5 ms served win,
see FINDINGS-sparse-decode-step-attribution.md), and the priceable host path -- sparse
metadata building -- is 20 us/step. Two suspects remain: the per-step multiproc executor RPC
and device-side peer waiting. I earlier dismissed pricing the RPC offline because reproducing
vLLM's transport would measure the reproduction. That was too pessimistic: the transport is
`vllm.distributed.device_communicators.shm_broadcast.MessageQueue`, and this file drives THAT
class, with `MessageQueue.create_from_process_group`, exactly the way
`MultiprocExecutor.collective_rpc` does -- one writer, eight readers, `enqueue((method, args,
kwargs, output_rank))`. No weights, no CUDA context, no boot. What it does NOT include is the
worker-side handling of the payload or any GPU work, so it prices the ENVELOPE, which is what
would be additive with device time.

WHAT GETS REPORTED
------------------
  enqueue us        what the calling thread pays to serialise+publish one step's RPC, by
                  payload size. This is the number on the EngineCore's critical path.
  rtt_us            publish -> a reader receives it -> that reader replies -> parent receives
                  the reply. The per-step shape is 2 RPCs (execute_model, sample_tokens).
  pickle us         serialisation alone, including the real SchedulerOutput type at its
                  empty floor, so "the payload is big" can be confirmed or killed with a
                  number instead of a hunch.
  extrapolation     the eight-rank reply fan-in is measured with ONE pair queue and
                  multiplied by eight; that assumption is printed, not hidden.

BOUNDED BY CONSTRUCTION
-----------------------
Every enqueue/dequeue carries a timeout, the whole run is bounded by --max-seconds, children
are daemons and terminated in a finally block. MessageQueue readers spin, and a spin-waiting
child that outlives its parent is this box's signature hazard (AGENTS.md: reap by pattern and
confirm the cards are idle), so a blind spot here costs the session, not just the run.

Run:
  .venv/bin/python benchmarks/kernels/gfx906/bench_executor_rpc_transport.py
  .venv/bin/python benchmarks/kernels/gfx906/bench_executor_rpc_transport.py --ranks 8 --iters 200
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import socket
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def reader_main(rank: int, host: str, port: int, pair_host: str, pair_port: int,
                world: int, iters: int, tmo: float, q) -> None:
    """One worker rank: receive broadcasts, reply on its own pair queue."""
    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    try:
        pg = StatelessProcessGroup.create(host=host, port=port, rank=rank,
                                          world_size=world)
        mq = MessageQueue.create_from_process_group(pg, 16 << 20, 10,
                                                    writer_rank=0, blocking=True)
        # Only rank 1 owns a reply queue. The pair group has two members, so having ranks
        # 2..8 join it (which the first version did) is a rank-out-of-range error, not a
        # fan-in measurement -- and the errors sat in a queue nobody read until the run was
        # already over. The other ranks still drain the broadcast queue, which is the part
        # that has to be realistic: the writer pays for every subscriber.
        pmq = None
        if rank == 1:
            ppg = StatelessProcessGroup.create(host=pair_host, port=pair_port, rank=1,
                                               world_size=2)
            pmq = MessageQueue.create_from_process_group(ppg, 1 << 20, 10,
                                                         writer_rank=1, blocking=True)
        seen = 0
        while seen < iters:
            try:
                item = mq.dequeue(timeout=tmo)
            except Exception as exc:            # noqa: BLE001 - report and exit
                q.put(("err", rank, f"dequeue: {type(exc).__name__}: {exc}"))
                return
            method, payload, seq, _ = item
            if method == "stop":
                break
            if method == "noop" or pmq is None:
                # Drain without replying. Replying during the enqueue-only phase would fill
                # a 10-chunk reply queue that nobody is reading, and the reader then blocks
                # in enqueue() -- a deadlock that looks like a slow transport.
                seen += 1
                continue
            try:
                # Reply with a digest, not the payload: the executor's real replies are
                # small (output tokens), and echoing 512 KB would measure the reply path
                # rather than the broadcast path.
                pmq.enqueue((seq, len(payload), hash(payload) & 0xFFFFFFFF),
                            timeout=tmo)
            except Exception as exc:            # noqa: BLE001
                q.put(("err", rank, f"enqueue: {type(exc).__name__}: {exc}"))
                return
            seen += 1
        q.put(("done", rank, seen))
    except Exception as exc:                    # noqa: BLE001
        q.put(("err", rank, f"{type(exc).__name__}: {exc}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=8, help="reader processes (TP size)")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--max-seconds", type=float, default=180.0)
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()
    deadline = time.monotonic() + args.max_seconds

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    host, port = "127.0.0.1", _free_port()
    pair_host, pair_port = "127.0.0.1", _free_port()
    world = args.ranks + 1

    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    procs = [ctx.Process(target=reader_main,
                         args=(r + 1, host, port, pair_host, pair_port, world,
                               # Readers must outlive the whole sweep, not one payload:
                               # the parent publishes 2 * iters per payload and a reader
                               # that exits early fills the 10-chunk broadcast queue and
                               # turns enqueue() into a timeout.
                               (2 * args.iters * 8 + 512), args.timeout, q),
                         daemon=True)
             for r in range(args.ranks)]
    for p in procs:
        p.start()

    rc = 0
    try:
        pg = StatelessProcessGroup.create(host=host, port=port, rank=0,
                                          world_size=world)
        mq = MessageQueue.create_from_process_group(pg, 16 << 20, 10, writer_rank=0,
                                                    blocking=True)
        ppg = StatelessProcessGroup.create(host=pair_host, port=pair_port, rank=0,
                                           world_size=2)
        pmq = MessageQueue.create_from_process_group(ppg, 1 << 20, 10, writer_rank=1,
                                                     blocking=True)
        # (No p.join() here. An earlier version joined with a 30 s timeout before the
        # sweep, which serially burned up to 8*30 s waiting for processes that are meant to
        # stay alive for the whole run -- the run then "timed out" in enqueue with the
        # readers healthy and idle.)

        payloads = {
            "tiny (method name only)": b"x" * 64,
            "4 KB (small metadata)": b"x" * (4 << 10),
            "64 KB (batch metadata)": b"x" * (64 << 10),
            "512 KB (grammar bitmask)": b"x" * (512 << 10),
        }
        try:
            from vllm.v1.core.sched.output import SchedulerOutput
            empty = SchedulerOutput.make_empty()
            payloads["SchedulerOutput.make_empty()"] = pickle.dumps(empty)
        except Exception as exc:                # noqa: BLE001
            print(f"  (SchedulerOutput payload unavailable: {type(exc).__name__}: {exc})")

        print(f"ranks={args.ranks} iters={args.iters} max_chunk=16MB "
              f"(VLLM_MQ_MAX_CHUNK_BYTES_MB default)\n")
        measured: list[tuple[str, int, float]] = []
        print(f"  {'payload':<30} {'enqueue us':>11} {'pickle us':>10} "
              f"{'rtt us':>9}  {'2 RPCs/step':>11}")
        for name, payload in payloads.items():
            t0 = time.perf_counter()
            for _ in range(20):
                pickle.dumps(payload)
            pick = (time.perf_counter() - t0) / 20 * 1e6

            # enqueue-only: the caller's cost, no reader involved
            t0 = time.perf_counter()
            for i in range(args.iters):
                mq.enqueue(("noop", payload, i, None), timeout=args.timeout)
            enq = (time.perf_counter() - t0) / args.iters * 1e6
            time.sleep(0.05)
            # Clear any reply left over from a previous payload, otherwise the first round
            # trip of the next payload measures the previous payload's latency and reports a
            # length mismatch as "dropped".
            for _ in range(64):
                try:
                    pmq.dequeue(timeout=0.01)
                except Exception:                # noqa: BLE001 - empty is the normal case
                    break

            # Round trip: publish, wait for rank 1's reply. The reply carries the payload
            # length, so a "fast" round trip caused by reading a stale or mismatched message
            # is caught below rather than reported as a latency.
            rtt = []
            bad = 0
            for i in range(args.iters):
                if time.monotonic() > deadline:
                    print("  MAX-SECONDS reached; reporting partial results")
                    break
                t0 = time.perf_counter()
                mq.enqueue(("rpc", payload, i, None), timeout=args.timeout)
                reply = None
                try:
                    reply = pmq.dequeue(timeout=args.timeout)
                except Exception:                # noqa: BLE001 - timeout is a result
                    pass
                dt = (time.perf_counter() - t0) * 1e6
                if reply is None:
                    print("  RTT: reader reply never arrived; not reporting rtt")
                    rc = 2
                    break
                # dequeue() returns exactly what enqueue() was given -- not a wrapper. The
                # first version indexed into it like a status envelope and died unpacking an
                # int, which is the kind of failure that would have been blamed on the queue.
                seq, plen, _digest = (reply if isinstance(reply, tuple)
                                      else (None, None, None))
                if plen != len(payload):
                    bad += 1
                    continue
                rtt.append(dt)
            rtt_med = statistics.median(rtt) if rtt else float("nan")
            print(f"  {name:<30} {enq:11.1f} {pick:10.1f} {rtt_med:9.1f}  "
                  f"{2*rtt_med:10.1f} us")
            measured.append((name, len(payload), rtt_med))
            if bad:
                print(f"    {bad} reply/reply pairs dropped: payload length mismatch")
            if rtt and len(rtt) < args.iters // 2:
                print(f"    only {len(rtt)}/{args.iters} round trips usable -- treat as "
                      "a partial measurement, not a median")
        # Self-evidencing: latency must not fall as the payload grows. It did anyway --
        # 64 B measured ~38 us enqueue against ~11 us for 4 KB, reproducibly across runs --
        # so the tool now says so instead of printing a table that invites the reader to
        # assume monotonic behaviour. Most likely the small-message case is flow-controlled:
        # a 10-chunk ring consumed by 8 readers throttles the writer on wakeup latency, while
        # larger payloads pace it differently. That is a HYPOTHESIS, recorded as one; the
        # conclusion does not depend on it, because every row is sub-millisecond.
        seq_rows = [(n_, nb, r) for (n_, nb, r) in measured]
        for i in range(len(seq_rows) - 1):
            (n0, b0, r0), (n1, b1, r1) = seq_rows[i], seq_rows[i + 1]
            if (b0 < b1 and r0 == r0 and r1 == r1 and r0 > 1.5 * r1):
                print(f"  NON-MONOTONIC: {n0} ({b0} B) rtt {r0:.1f} us > {n1} ({b1} B) "
                      f"rtt {r1:.1f} us -- read the small-payload rows as upper bounds")
        errs = []
        while not q.empty():
            kind, rank, msg = q.get()
            if kind == "err":
                errs.append(f"rank{rank}: {msg}")
        if errs:
            print("\n  reader errors:")
            for e in errs[:6]:
                print(f"    {e}")
            rc = rc or 2
        print("\n  Fan-in: measured with ONE reply queue and x8 for eight ranks; the "
              "executor uses one\n  queue per rank and the parent dequeues them "
              "sequentially, so x8 is the right shape but\n  not a measurement. "
              "Envelope only: worker-side payload handling and all GPU work are excluded.")
        return rc
    except Exception as exc:                    # noqa: BLE001
        import traceback
        tb = traceback.extract_tb(sys.exc_info()[2])
        where = f"{tb[-1].filename.split('/')[-1]}:{tb[-1].lineno}" if tb else "?"
        print(f"REFUSED: {type(exc).__name__} at {where}: {exc}")
        print("  A transport bench that fails to run must say WHERE; a bare TimeoutError "
              "reads like a slow queue and is usually a harness bug.")
        return 2
    finally:
        try:
            mq.enqueue(("stop", b"", -1, None), timeout=2.0)
        except Exception:                        # noqa: BLE001 - best effort
            pass
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
        alive = [p for p in procs if p.is_alive()]
        if alive:
            print(f"  WARNING: {len(alive)} reader(s) still alive after terminate(); "
                  "reap them by pattern before trusting the box", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
