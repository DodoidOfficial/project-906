#!/usr/bin/env python3
"""Does a collective cost what it costs because of the PROTOCOL, or because of the WORK around it?

THE QUESTION
------------
In situ a TP all-reduce appears to cost ~0.5 ms. Offline, back-to-back, the same two-shot costs ~25 us.
Two explanations, and they lead to different code:

  (P) protocol / handshake: the two-shot itself is ~0.5 ms when the queue is not already saturated,
      regardless of what else is running. Fix = cheaper handshake, fewer round trips.
  (W) peer work and jitter: the wait is other ranks' kernels draining, amplified because a spin-wait
      kernel blocks the stream, so every barrier re-exposes the arrival spread and it never heals.
      Fix = fewer BARRIERS per step (the multiplier is ~90), not a faster spin loop.

ARMS
----
  work_only   the dummy work, no collective at all. Baseline for "what the work alone costs".
  pipelined   collectives back to back with no work between: the condition every offline AR bench has
              ever run, ranks already parked at the barrier. This is where 25 us comes from.
  equal_work  identical work between every collective on every rank, so there is no skew. If cost is
              still ~0.5 ms per collective, the protocol is guilty on its own. If it is work + small
              epsilon, the protocol is innocent and the in-situ cost must come from imbalance.
  jitter      work per barrier is W +- delta per rank with the groups SWAPPING each barrier, so EVERY
              RANK'S TOTAL WORK IS IDENTICAL and only the arrival spread changes. Any growth in
              step time as delta grows is therefore amplification, not extra work. This is the arm
              that decides it, and its slope (ms/step per us of spread) is the number to report.

SAFETY
------
The consumer SPINS, so a wedged rank holds its GPU and starves the serving model on that card. Every loop
checks a wall clock, every rank runs a hang-guard thread, and the parent caps total runtime. Children are
joined, not abandoned. Run only when the box is otherwise idle.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("VLLM_CUSTOM_ALLREDUCE_ALGO", "2stage_pull")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import threading  # noqa: E402


def hang_guard(rank: int, minutes: float) -> threading.Thread:
    """Exit this rank if it exceeds a wall-clock limit, so a spin-wait cannot hold a GPU forever.

    The first version of this function SLEPT NOT AT ALL: it printed "fired after 11.0 min" and called
    os._exit within microseconds of being armed, killing every rank at startup while claiming a duration
    it had merely been configured with. Two rules come out of that:
      * the guard must actually wait, and
      * it may only report MEASURED elapsed time, never the threshold as though it were an observation.
    Both are asserted below rather than trusted.
    """
    limit = minutes * 60.0
    t_arm = time.monotonic()

    def fire():
        time.sleep(limit)
        elapsed = time.monotonic() - t_arm
        if elapsed < limit * 0.95:  # cannot happen unless this function regresses; say so loudly
            print(f"[rank{rank}] HANG GUARD BUG: fired at {elapsed:.1f}s, before its {limit:.0f}s "
                  f"limit -- results from this run are void", flush=True)
        else:
            print(f"[rank{rank}] HANG GUARD: {elapsed:.0f}s elapsed, limit {limit:.0f}s -- exiting "
                  f"this rank so it does not hold the GPU spinning", flush=True)
        os._exit(97)

    t = threading.Thread(target=fire, daemon=True)
    t.start()
    return t


def unit_cost_us(hidden: int, device) -> float:
    """Cost of one unit matmul, measured. The unit must be SMALL enough that the work quantum is
    far below the deltas we intend to inject: with a 2048x2048 matmul as the unit, a request for
    "delta = 0 us" rounded up to one whole matmul (~600 us), every jitter arm was identical, and the
    resulting 'spread does not matter' verdict was an artifact of the harness, not a measurement."""
    a = torch.randn(hidden, hidden, device=device, dtype=torch.float16)
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        a @ a
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 100 * 1e6


def reps_for(target_us: float, unit_us: float) -> int:
    """Reps of the unit op for a requested duration. ZERO means zero -- no floor of one rep."""
    if target_us <= 0 or unit_us <= 0:
        return 0
    return int(round(target_us / unit_us))


def run_arm(ca, rank, world, device, arm, *, barriers, steps, work_reps, hidden, delta_reps,
            max_seconds, log):
    """Return (us_per_collective, ms_per_step, accepted, declined)."""
    inp = torch.zeros(1, 4096, device=device, dtype=torch.float16)   # real c=1 decode payload: 8 KiB
    a = torch.randn(hidden, hidden, device=device, dtype=torch.float16)
    accepted = declined = 0
    t_start = time.perf_counter()

    def work(reps: int):
        for _ in range(reps):
            a @ a

    def collective():
        nonlocal accepted, declined
        out = ca.custom_all_reduce(inp) if ca is not None else None
        if out is None:
            declined += 1
            dist.all_reduce(inp)          # never silently measure nothing
        else:
            accepted += 1

    # Warm the path once so the timing does not include first-call setup.
    collective()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for s in range(steps):
        for i in range(barriers):
            if max_seconds and time.perf_counter() - t_start > max_seconds:
                log(f"rank{rank} {arm}: WALL CLOCK STOP after "
                    f"{time.perf_counter() - t_start:.0f}s -- partial timing discarded")
                return None
            if arm == "pipelined":
                pass
            elif arm == "work_only":
                work(work_reps)
                continue
            elif arm == "equal_work":
                work(work_reps)
            elif arm == "jitter":
                # Half the ranks are late on this barrier, the other half on the next one, so every
                # rank's TOTAL work over the step is identical and only the spread changes.
                late = ((rank + i) % 2) == 0
                work(work_reps + (delta_reps if late else 0))
            collective()
        torch.cuda.synchronize()
        dist.barrier()
    dt = time.perf_counter() - t0
    total = steps * barriers
    return dt / total * 1e6, dt / steps * 1e3, accepted, declined


def worker(rank, world, args, q):
    ok = False
    # env:// rendezvous needs BOTH of these in the child's environment. setdefault was not enough:
    # the parent never had MASTER_PORT either, so eight ranks died on a missing variable.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    log = lambda *a: print(f"[r{rank}]", *a, flush=True)
    # The guard must outlive ALL arms, not one arm, or it fires mid-run and the parent
    # collects nothing while the children exit 97.
    guard = hang_guard(rank, args.max_seconds * len(args.arm_list) / 60.0 + 5.0)
    try:
        try:
            dist.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=world)
        except Exception:
            dist.init_process_group("nccl", rank=rank, world_size=world)
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
        ca = CustomAllreduce(group=dist.group.WORLD, device=rank)
        if ca.disabled:
            log("custom allreduce DISABLED -- the arms would measure RCCL, not the pull two-shot")
            q.put((rank, "disabled", None))
            return
        unit = unit_cost_us(args.unit_hidden, device)
        work_reps = reps_for(args.work_us, unit)
        if rank == 0:
            print(f"[cfg] unit matmul {args.unit_hidden}x{args.unit_hidden} = {unit:.1f} us; "
                  f"work {args.work_us} us -> {work_reps} reps; "
                  f"barriers/step={args.barriers} steps={args.steps}; deltas={args.delta_us}",
                  flush=True)
        # One warm-up pass: the first timed pass on this box runs at idle clocks and has already
        # produced one bogus 1.75x reading. Nothing here may be compared across a cold/warm boundary.
        run_arm(ca, rank, world, device, "pipelined", barriers=20, steps=1, work_reps=0,
                hidden=args.unit_hidden, delta_reps=0, max_seconds=args.max_seconds, log=log)
        dist.barrier()
        for d_us in args.delta_us:
            delta_reps = reps_for(d_us, unit)
            for arm in args.arm_list:
                r = run_arm(ca, rank, world, device, arm, barriers=args.barriers, steps=args.steps,
                            work_reps=work_reps, hidden=args.unit_hidden, delta_reps=delta_reps,
                            max_seconds=args.max_seconds, log=log)
                if rank == 0:
                    q.put((( arm, d_us), r))
                dist.barrier()
        ok = True
    except BaseException as e:  # noqa: BLE001 -- a silent child is worse than a loud one
        import traceback
        traceback.print_exc()
        log(f"FAILED: {type(e).__name__}: {e}")
        try:
            q.put((f"error_rank{rank}", f"{type(e).__name__}: {str(e)[:200]}"))
        except Exception:
            pass
    finally:
        # os._exit inside a finally suppresses the traceback Python would print, which is exactly how
        # this harness managed to fail eight times in silence. Only exit quietly when we succeeded.
        os._exit(0 if ok else 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--barriers", type=int, default=90, help="collectives per step (2 per layer x 45)")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--work-us", type=float, default=100.0, help="dummy work per barrier, us")
    ap.add_argument("--delta-us", type=float, nargs="+", default=[0.0, 100.0, 300.0],
                    help="half-rank extra work per barrier (arrival spread); totals stay equal")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--unit-hidden", type=int, default=512,
                    help="edge of the unit matmul; must stay well under the deltas")
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--arms", default="work_only,pipelined,equal_work,jitter")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()
    a.arm_list = a.arms.split(",")

    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        a.port = sock.getsockname()[1]
    print(f"[ar-isolation] world={a.world} port={a.port} barriers/step={a.barriers} steps={a.steps} "
          f"work={a.work_us} us  max_seconds={a.max_seconds}")
    print("[ar-isolation] this SPINS on all 8 GPUs: expect the serving model to stall while it runs")

    results = {}
    # ONE process group serves every delta. Spawning per delta put each ladder rung behind its own
    # cold start, and the first rung of the first spawn read 1.75x slower than identical later work --
    # that is a DVFS artifact being reported as a measurement.
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    procs = []
    for r in range(a.world):
        p = ctx.Process(target=worker, args=(r, a.world, a, q))
        p.start()
        procs.append(p)
    deadline = time.time() + a.max_seconds * len(a.arm_list) * max(1, len(a.delta_us)) + 420
    while any(p.is_alive() for p in procs) and time.time() < deadline:
        time.sleep(1.0)
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            print(f"[ar-isolation] rank pid={p.pid} still alive -- terminating; VERIFY rocm-smi "
                  f"reads 0% before leaving this box")
            p.terminate()
    codes = [p.exitcode for p in procs]
    if any(c not in (0, None) for c in codes):
        print(f"[ar-isolation] WARNING child exit codes {codes} -- a rank died; "
              f"its traceback above is the answer, not this table")
    n_seen = 0
    while not q.empty():
        k, v = q.get()
        if isinstance(k, tuple):
            results[k] = v
            n_seen += 1
        elif isinstance(k, str) and k.startswith("error_rank"):
            print(f"[ar-isolation] {k}: {v}")
    want = len(a.arm_list) * len(a.delta_us)
    print(f"[ar-isolation] arms completed {n_seen} of {want} "
          f"({'complete' if n_seen == want else 'INCOMPLETE -- table is partial'})")

    print(f"\n{'arm':>12} {'delta_us':>9} {'us/collective':>14} {'ms/step':>10} {'accepted':>9}"
          f" {'declined':>9}")
    for (arm, d), v in sorted(results.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if v is None:
            print(f"{arm:>12} {d:>9.0f}  TIMED OUT (no number)")
            continue
        upc, msp, acc, dec = v
        print(f"{arm:>12} {d:>9.0f} {upc:>14.1f} {msp:>10.2f} {acc:>9} {dec:>9}")

    eq = results.get(("equal_work", a.delta_us[0] if a.delta_us else 0.0))
    jo = [results.get(("jitter", d)) for d in a.delta_us]
    if eq and all(j is not None for j in jo) and len(jo) >= 2:
        base = jo[0]
        top = jo[-1]
        spread = a.delta_us[-1] - a.delta_us[0]
        slope = (top[1] - base[1]) / spread if spread else float("nan")
        print(f"\nVERDICT INPUTS")
        print(f"  equal-work, no skew      : {eq[1]:.2f} ms/step ({eq[0]:.1f} us/collective)")
        print(f"  spread 0 -> {a.delta_us[-1]:.0f} us : {base[1]:.2f} -> {top[1]:.2f} ms/step")
        print(f"  slope of step vs arrival spread: {slope:.3f} ms per us of spread")
        print(f"  pure barrier amplification would give slope ~ barriers x (spread/2) / spread "
              f"= {a.barriers / 2 / 1000.0:.3f} ms per us")
        if slope > 0.5 * a.barriers / 2 / 1000.0:
            print("  => JITTER AMPLIFICATION (work model): the wait is peer arrival, paid once per "
                  "barrier. Fix the barrier COUNT, not the spin loop.")
        elif slope < 0.1 * a.barriers / 2 / 1000.0:
            print("  => step time is insensitive to spread: barriers are not amplifying here. "
                  "The in-situ cost must live in the protocol or in work this harness does not model.")
        else:
            print("  => PARTIAL amplification. Report the slope; do not pick a side on this run alone.")
    else:
        print("\nVERDICT: NOT COMPUTED -- missing arms. A missing arm is not a null result; rerun it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
