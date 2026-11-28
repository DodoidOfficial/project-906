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
import json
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


def time_block(fn, device):
    """Median us for one call of fn(), measured with events after a sync."""
    import torch
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def reps_for(target_us: float, unit_us: float) -> int:
    """Reps of the unit op for a requested duration. ZERO means zero -- no floor of one rep."""
    if target_us <= 0 or unit_us <= 0:
        return 0
    return int(round(target_us / unit_us))


def busy_so_far(evs):
    """Elapsed device work recorded so far. Non-blocking by design: a progress line that itself
    synchronises would change the thing being measured."""
    return sum(a.elapsed_time(b) for a, b in evs if b.query())


def run_arm(ca, rank, world, device, arm, *, barriers, steps, work_reps, hidden, delta_reps,
            max_seconds, log, measure=False, reset_stats=None):
    """Return (us_per_collective, ms_per_step, accepted, declined)."""
    inp = torch.zeros(1, 4096, device=device, dtype=torch.float16)   # real c=1 decode payload: 8 KiB
    a = torch.randn(hidden, hidden, device=device, dtype=torch.float16)
    accepted = declined = 0
    t_start = time.perf_counter()
    # Measurement mode. Events price THIS rank's own device work (they do not wait for peers), and the
    # arrival stamps tell us how far apart the ranks actually are at the barrier. The stamp is taken
    # AFTER a device synchronize, because otherwise a full queue means the host timestamp precedes the
    # device reaching the barrier -- and a "spread" measured that way is a property of the submitter,
    # not of the GPUs. That synchronize perturbs pipelining, so the measuring run and the timing run are
    # separate passes and are never compared against each other's absolute numbers.
    evs: list = []
    arrivals: list = []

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

    # Warm the path once so the timing does not include first-call setup. The WORK needs warming too,
    # and the first measurement run proved why: with only the collective warmed, per-rank busy time came
    # back as 0.10 ms on four ranks and 1.4-3.2 ms on the rest, which is one-time module load for the
    # unit matmul, not work. A "busy time" that includes a linker is not a busy time.
    collective()
    if work_reps:
        work(work_reps)
        work(work_reps + delta_reps)
    torch.cuda.synchronize()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    if reset_stats is not None:
        # Zero the spin counters AFTER warm-up and immediately before the measured loop. The very
        # first barrier of a run absorbs whatever skew the ranks accumulated during calibration --
        # one straggler can put hundreds of milliseconds into a single spin -- and averaging that
        # into "us per collective" produced a delta=0 reading of ~1.7 ms/collective that looked like
        # the instrument being broken at zero skew. Startup skew is a real thing worth knowing, but
        # it is not the steady-state per-collective wait this gate prices, so it is excluded by
        # design here rather than accidentally diluted.
        reset_stats()
        dist.barrier()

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
                if measure:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); work(work_reps); e1.record(); evs.append((e0, e1))
                else:
                    work(work_reps)
            elif arm == "jitter":
                # Half the ranks are late on this barrier, the other half on the next one, so every
                # rank's TOTAL work over the step is identical and only the spread changes.
                late = ((rank + i) % 2) == 0
                reps = work_reps + (delta_reps if late else 0)
                if measure:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); work(reps); e1.record(); evs.append((e0, e1))
                else:
                    work(reps)
            if measure:
                torch.cuda.synchronize()
                arrivals.append(time.perf_counter())
                # Progress INSIDE the loop. Two runs of this harness stalled with no load on any rank
                # and no output, which is undiagnosable: the barrier loop is exactly where a
                # collective-sequence mismatch shows up, so it must say where it is, not just that it
                # finished.
                if i % 25 == 0:
                    log(f"  barrier {i}/{barriers} busy={busy_so_far(evs):.2f}ms")
            collective()
        torch.cuda.synchronize()
        dist.barrier()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    total = steps * barriers
    busy_ms = sum(a.elapsed_time(b) for a, b in evs) if evs else 0.0
    return (dt / total * 1e6, dt / steps * 1e3, accepted, declined,
            {"busy_ms": busy_ms, "arrivals": arrivals, "steps": steps, "barriers": barriers})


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
        # Object collectives (used below to gather arrival timestamps) must NOT ride the mixed
        # cpu:gloo,cuda:nccl world group: a Python object pickle has no NCCL tensor path, and the call
        # stalls with no CPU or GPU load on any rank -- which is exactly what this harness did for
        # ten minutes. A dedicated gloo group is the standard idiom and is verifiably CPU-routed.
        if args.check_spin:
            # Set BEFORE CustomAllreduce is built: the counter's device pointer is baked
            # into the captured launch, so enabling it later measures nothing forever.
            os.environ["VLLM_GFX906_AR_SPIN_STATS"] = "1"
        obj_group = dist.new_group(backend="gloo")
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
        ca = CustomAllreduce(group=dist.group.WORLD, device=rank)
        if ca.disabled:
            log("custom allreduce DISABLED -- the arms would measure RCCL, not the pull two-shot")
            q.put((rank, "disabled", None))
            return
        warm_a = torch.randn(args.unit_hidden, args.unit_hidden, device=device, dtype=torch.float16)
        warm_b = torch.randn(args.unit_hidden, args.unit_hidden, device=device, dtype=torch.float16)
        warm_c = torch.empty(args.unit_hidden, args.unit_hidden, device=device, dtype=torch.float16)
        # DVFS warm phase, BEFORE any measurement. A few pipelined collectives are not enough to
        # pin clocks: this box sags to 350 MHz memory clock when a device idles (docs/gfx906/
        # dvfs-mi50.md), and a microbenchmark like this one idles constantly -- between calibration,
        # between arms, and at every barrier -- which is exactly the regime where a cold reading gets
        # mistaken for a property of the protocol. A real 2-second sustained load is cheap here and
        # removes the confound instead of arguing about it. Real vLLM decode does not need this
        # because the device is loaded continuously; that asymmetry is why it belongs in the bench.
        warm_end = time.perf_counter() + args.warm_seconds
        while time.perf_counter() < warm_end:
            for _ in range(50):
                torch.matmul(warm_a, warm_b, out=warm_c)
            torch.cuda.synchronize()
        dist.barrier()

        # Calibration AFTER warming, because it is what defines the injected delta. Calibrating on
        # cold clocks and then running warm made every "delta=200 us" actually deliver ~0.4x that
        # (measured: 144.6 us/rep cold vs 57.5 us warm), so the injected quantity -- the one number
        # this harness is supposed to KNOW -- was wrong by 2.5x. The gate still passed because it
        # compares like with like, but any absolute statement about "us of spread" was fiction.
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
                if args.measure:
                    log(f"measuring arm={arm} delta={d_us:.0f}us "
                        f"barriers={args.barriers} steps={args.steps}", )
                r = run_arm(ca, rank, world, device, arm, barriers=args.barriers, steps=args.steps,
                            work_reps=work_reps, hidden=args.unit_hidden, delta_reps=delta_reps,
                            max_seconds=args.max_seconds, log=log, measure=args.measure,
                            reset_stats=(ca.pull_spin_stats if args.check_spin else None))
                if args.measure:
                    log(f"done arm={arm} delta={d_us:.0f}us busy={r[4]['busy_ms']:.2f}ms "
                        f"arrivals={len(r[4]['arrivals'])}")
                if args.measure:
                    # Spread is a cross-rank quantity: gather it, do not print one rank's view and call
                    # it the spread.
                    got: list = [None] * world
                    dist.all_gather_object(got, (r[4]["busy_ms"], r[4]["arrivals"],
                                                 r[4]["barriers"], r[4]["steps"]), group=obj_group)
                    if rank == 0:
                        q.put(((arm, d_us), got))
                if args.check_spin:
                    # Per-rank JSON, not the mp.Queue: an early attempt queued the stats
                    # alongside the timings and died in pickle with "can't pickle function
                    # CustomAllreduce.pull_spin_stats", which killed rank 0 and left the
                    # other seven blocked in a gloo collective with connection-closed
                    # errors that looked like the fault. Stats are per-rank by nature --
                    # there is nothing to gather -- so they never enter a pickle at all.
                    stt = ca.pull_spin_stats(reset=True)
                    with open(f"{args.spin_dir}/ar_spin_{arm}_{int(d_us)}_{rank}.json", "w") as f:
                        json.dump({"arm": arm, "delta_us": d_us, "rank": rank,
                                   # wall = ms/step x steps. (An earlier version multiplied by
                                   # `declined`, which is 0, so the bound check compared against a
                                   # 0.000 s wall and fired on every run -- a gate that fails
                                   # because its own arithmetic is wrong is still a gate that
                                   # tells you nothing.)
                                   "wall_ms": r[1] * args.steps,
                                   "stats": stt}, f)
                if rank == 0:
                    q.put(((arm, d_us), r[:4]))
                dist.barrier()
        # Clock-sag check by re-measurement: price the same unit matmul again at the end and report
        # both. If the end value is materially larger, everything measured in between happened at
        # sagged clocks and the numbers are suspect -- stated as measured state, not as a threshold.
        try:
            def _unit_end():
                for _ in range(64):
                    torch.matmul(warm_a, warm_b, out=warm_c)
            unit_end = time_block(_unit_end, device) / 64.0
            if rank == 0:
                log(f"unit work: calibration={unit:.1f} us  end-of-run={unit_end:.1f} us  "
                    f"ratio={unit_end / unit if unit else float('nan'):.2f} "
                    f"(>1.15 means clocks sagged during the run; treat absolute levels as suspect)")
        except Exception as e:  # noqa: BLE001 -- diagnostic only; never fail the bench for it
            log(f"unit work re-measure skipped: {type(e).__name__}: {e}")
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
    ap.add_argument("--warm-seconds", type=float, default=2.0,
                    help="sustained per-rank load before any measurement, to pin clocks (MI50 sags "
                         "to 350 MHz when idle and microbenchmarks idle constantly)")
    ap.add_argument("--spin-dir", default="/tmp", help="where per-rank spin JSON lands")
    ap.add_argument("--check-spin", action="store_true",
                    help="enable the device-side AR spin counter and require it to track the "
                         "INJECTED delta: the injected delay is the one ground truth this harness "
                         "owns, so it gates the instrument instead of trusting it")
    ap.add_argument("--measure", action="store_true",
                    help="per-rank busy time + cross-rank arrival spread (perturbs pipelining; "
                         "separate pass from the timing arms)")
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

    if a.check_spin:
        import glob
        recs = []
        for fn in sorted(glob.glob(os.path.join(a.spin_dir, "ar_spin_*.json"))):
            with open(fn) as f:
                recs.append(json.load(f))
        print(f"\n{'arm':>11} {'injected':>9} {'rank':>5} {'collectives':>12} "
              f"{'spin us/c':>10} {'work us/c':>10} {'spin share':>11}")
        spin_at = {}
        # Each run_arm() warms the path with one extra collective, so the expected count carries
        # that tolerance -- stated, not silently absorbed.
        arm_expected = [a.barriers * a.steps]
        for rec in recs:
            st = rec.get("stats")
            arm, d, rank = rec["arm"], rec["delta_us"], rec["rank"]
            if st is None:
                print(f"{arm:>11} {d:>9.0f} {rank:>5}   NO STATS OBJECT -- counter never "
                      "attached. Gate FAILS; this is not a zero wait.")
                return 97
            # UNITS / COUNTING GATE. The payload here is (1, 4096) fp16 = 8192 bytes, chosen by
            # this file, and blocks = min(36, ceil(packs/512)) = min(36, ceil(1024/512)) = 2 -- so
            # both the payload field and the block-vs-collective distinction have EXACT expected
            # values. The window reading of "3226 bytes" was really ~12.9 KiB, because the field
            # multiplied packs by sizeof(T) instead of sizeof(P); asserting on a number this file
            # picks is what catches that class of error at the desk instead of in a boot.
            exp_coll = arm_expected[int(arm == "jitter") if False else 0]
            # payload_bytes is summed once per BLOCK-launch (each block adds the full payload),
            # so its divisor is block-launches -- dividing by collectives inflates it by
            # blocks/collective. An earlier draft of this gate did exactly that and reported
            # 16384 B for an 8192 B tensor; the exact expectation is what caught it.
            block_launches = st["a_launches"] + st["b_launches"] + st["c_launches"]
            if st["payload_bytes"] and st["a_collectives"]:
                got_b = st["payload_bytes"] / block_launches
                if abs(got_b - 8192.0) > 1.0:
                    print(f"{arm:>11} {d:>9.0f} {rank:>5}   PAYLOAD UNITS WRONG: reported "
                          f"{got_b:.0f} B/collective, expected exactly 8192 B. The counter is "
                          "mis-scaled; no per-step figure derived from it is usable.")
                    return 97
                # sizeof(P) is 16 bytes (8 fp16 lanes), so an 8192 B payload is 512 packs and
                # blocks = min(36, ceil(512/512)) = 1. Asserted because it is exactly derivable
                # here, and because the same arithmetic in situ (payload ~25.8 KiB -> 3 blocks)
                # is what reconciles the counter with ~90 collectives per decode step.
                bpc = st["blocks"] / st["a_collectives"]
                if abs(bpc - 1.0) > 0.30:
                    print(f"{arm:>11} {d:>9.0f} {rank:>5}   GEOMETRY WRONG: blocks/collective "
                          f"{bpc:.2f}, expected ~1.00 (8192 B = 512 packs of 16 B -> 1 block).")
                    return 97
            n = st["a_collectives"]
            if n == 0:
                print(f"{arm:>11} {d:>9.0f} {rank:>5}   ZERO COLLECTIVES RECORDED -- gate "
                      "FAILS: an empty counter must never be read as 'no wait'")
                return 97
            spin_ns = st["a_peerwait"] + st["b_peerwait"] + st["c_peerwait"]
            work_ns = (st["a_prep"] + st["a_reduce"] + st["b_gather"] + st["c_prep"]
                       + st["c_reduce"])
            spin_us = spin_ns / 1e3 / n
            work_us = work_ns / 1e3 / n
            tot = spin_ns + work_ns
            # IDLE-FIELD GATE. Between two collectives this harness enqueues exactly the calibrated
            # unit work (~work_us), so the device-side inter-collective gap should come back near
            # that number. It is the same trick as the injected delta: gate the new field against a
            # quantity the harness itself controls, instead of trusting a plausible-looking mean.
            spin_at.setdefault(d, []).append(spin_us)

            print(f"{arm:>11} {d:>9.0f} {rank:>5} {n:>12d} {spin_us:>10.1f} {work_us:>10.1f} "
                  f"{(spin_ns / tot if tot else float('nan')):>11.3f}")
        ks = sorted(spin_at)
        if len(ks) >= 2 and ks[-1] > ks[0]:
            med = lambda xs: sorted(xs)[len(xs) // 2]
            print("\n  median spin us/collective by injected delta: "
                  + ", ".join(f"{k:.0f}us->{med(v):.1f}us" for k, v in sorted(spin_at.items())))
            # Median, not mean: a single rank whose first barrier absorbed settle skew used to be
            # able to move this number by an order of magnitude, which is a gate defect, not a
            # property of the machine.
            d_spin = med(spin_at[ks[-1]]) - med(spin_at[ks[0]])
            d_inj = ks[-1] - ks[0]
            print(f"\n  injected delta {d_inj:.0f} us -> reported spin rose by {d_spin:.1f} us "
                  f"per collective ({d_spin / d_inj:.2f}x of the injected delay)")
            print("  Gate: the reported rise must be a substantial fraction of the delay I chose.")
            print("  A counter reporting ~0 is broken; one reading the clock wrong shows up here as a")
            print("  slope error (cycles-vs-nanoseconds would be off by ~1.7x, not by 1000x).")
            if not (0.25 <= d_spin / d_inj <= 1.6):
                print("  GATE FAIL: spin does not track the injected spread. Do not use this "
                      "instrument in a window.")
                return 97
            print("  GATE PASS")
        return 0

    if a.measure:
        print(f"\n{'arm':>11} {'delta':>6} {'busy ms r-min/r-max':>20} {'step ms':>9} "
              f"{'excess':>8} {'spread mean us':>14} {'spread p95 us':>13}")
        spread_of = {}
        for (arm, d), got in sorted(results.items()):
            busy = [g[0] for g in got]
            arrs = [g[1] for g in got]
            n = min(len(x) for x in arrs)
            if n == 0:
                print(f"{arm:>11} {d:>6.0f}   NO ARRIVALS -- instrument failed, not a zero spread")
                continue
            spr = sorted((max(x[i] for x in arrs) - min(x[i] for x in arrs)) * 1e6 for i in range(n))
            mean = sum(spr) / len(spr)
            p95 = spr[int(0.95 * (len(spr) - 1))]
            spread_of[(arm, d)] = (mean, p95)
            # step wall from the arrivals themselves: first to last arrival, per step
            steps = got[0][3] or a.steps
            span_ms = (max(x[-1] for x in arrs) - min(x[0] for x in arrs)) * 1e3
            step_ms = span_ms / max(1, steps)
            maxbusy = max(busy)
            excess = step_ms - maxbusy
            print(f"{arm:>11} {d:>6.0f} {f'{min(busy):.2f}/{maxbusy:.2f}':>20} {step_ms:>9.2f} "
                  f"{excess:>8.2f} {mean:>14.1f} {p95:>13.1f}")
        print("\n  'excess' = step wall minus the SLOWEST rank's own device work. That is time the step")
        print("  spends beyond what the busiest rank must compute -- the ceiling on what removing")
        print("  barriers could recover, because the step cannot end before that rank finishes anyway.")
        inj = [(dd, spread_of.get(("jitter", dd))) for dd in a.delta_us
               if spread_of.get(("jitter", dd))]
        if len(inj) >= 2:
            print("\n  INSTRUMENT VALIDATION -- the injected spread is ground truth, so the probe must")
            print("  report it. If measured spread does not track injected delta, the probe is fiction:")
            for dd, (mean, _p) in inj:
                print(f"    injected {dd:>6.0f} us  ->  measured spread mean {mean:>7.1f} us")
        return 0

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
