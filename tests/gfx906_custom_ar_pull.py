"""Offline gate for the gfx906 pull-model one-shot all-reduce.

This is the gate that the two earlier attempts skipped, and the reason they were
skipped is that the failure is invisible to any test that only looks at speed:

  * the generic 1-stage kernel silently declines on a non-fully-connected mesh and
    the low-level all_reduce() discards its status, so a microbench here once
    reported **4.8 us per collective (79x faster than RCCL) while returning
    all-zero sums**;
  * the first fused attempt here failed **61 of 24000** reductions, i.e. roughly
    one bad sum in 400, which no functional test and no serving smoke test would
    ever surface -- it shows up as one corrupted logit in ~10^5 tokens.

So everything here is built around *counting wrong sums*, and around sums that are
wrong by being stale rather than zero:

  analytic      every rank contributes k*(rank+1) for a shared random k, so the
                exact answer is known locally. Compared with torch.equal: an fp32
                ascending-rank accumulation on the GPU must match bit for bit, and
                a slot read one step early or late gives a different value, not a
                zero.
  determinism   all ranks must produce bitwise identical output (the 1-stage kernel
                documents this property; a pull kernel that read peers in a
                rank-dependent order would break it silently).
  skew          one rank deliberately falls behind, which is what exercises the
                parity double-buffer. Without skew the WAR race between step N and
                N+1 never opens up and the test proves nothing.
  graph         capture the collective in a CUDA graph and replay it 50 times with
                new inputs, because the sequence number has to come from a
                device-resident counter -- arguments are frozen at capture, so a
                host-supplied seq would replay as a constant and the first rank to
                get ahead would wedge the mesh.
  capacity      a payload above the staging slot must be declined, not corrupted.
  long stress   the analytic check, tens of thousands of times, violations counted.

Co-tenancy warning: the consumer SPINS, so this locks step with anything else on
these GPUs -- and the llama.cpp server that answers for this project is tensor-split
across ALL EIGHT of them, so there is no idle GPU to borrow here. A token from that
server needs every device to finish, and a spinning rank holds the device it is on:
measured cost of a 200k-iteration stress alongside a serving model was ~128 ms per
iteration (against 251 us on a quiet box) and minutes per token for the co-resident
inference. Both sides lose and the measurement means nothing afterwards. Keep
--max-seconds; run long stresses only when nothing is serving.

Run (all 8 GPUs):

    python3 tests/gfx906_custom_ar_pull.py                      # ~1 minute
    python3 tests/gfx906_custom_ar_pull.py --stress 200000      # long fence race hunt

Exit code is nonzero if any check fails. A hang is also a failure: the spin in the
kernel is deliberately unbounded, so a stuck run means the protocol deadlocked and
the last printed iteration says where.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Both switches, before anything imports vllm. The gates read the env at call
# time, but platform init is cheap to get right rather than clever.
os.environ["VLLM_GFX906_CUSTOM_AR"] = "1"
# Algo-agnostic gate: run it once per algo you intend to ship. setdefault so the
# value the parent chose with --algo survives into the spawned workers.
os.environ.setdefault("VLLM_CUSTOM_ALLREDUCE_ALGO", "2stage_pull")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import threading  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

W = 8
TRIAD = W * (W + 1) // 2  # sum of (rank+1) = the analytic multiplier


def _mk(shape, dtype, generator, device):
    return torch.rand(shape, generator=generator, device=device,
                      dtype=torch.float32).to(dtype)


def check_analytic(ca, rank, device, iters, skew_every, log, max_seconds=0,
                   progress=None):
    """Each rank contributes k*(rank+1) for a shared k: expected = k * TRIAD.

    fp32 so the check is exact. Ascending-rank accumulation in fp32 is the same
    order torch uses below, so a correct kernel matches bit for bit; anything
    stale, skipped, or double counted does not.

    max_seconds is a real safety limit, not politeness. The consumer SPINS, so the
    mesh locks step with any other workload sharing these GPUs -- and this box's own
    inference server spans all eight of them. A 200k-iteration run alongside a serving
    model took over 30 minutes (measured ~128 ms per iteration against 251 us on a
    quiet box) and cut that inference to minutes per token. Both the stress and the
    co-tenant suffer, and the stress number stops meaning anything. Bound it, or run
    when nothing is serving.
    """
    """Each rank contributes k*(rank+1) for a shared k: expected = k * TRIAD.

    fp32 so the check is exact. Ascending-rank accumulation in fp32 is the same
    order torch uses below, so a correct kernel matches bit for bit; anything
    stale, skipped, or double counted does not.
    """
    g = torch.Generator(device=device).manual_seed(0xC0FFEE)
    shape = (2, 4096)  # 32 KiB fp32: at the ceiling, so production uses this path
    bad = 0
    worst = 0.0
    t_start = time.perf_counter()
    for i in range(iters):
        if max_seconds and i and i % 256 == 0 and time.perf_counter() - t_start > max_seconds:
            log(f"rank{rank} analytic STOPPED EARLY at {i}/{iters} after "
                f"{time.perf_counter() - t_start:.0f}s (max-seconds); bad={bad}")
            break
        k = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
        inp = k * (rank + 1)
        out = ca.all_reduce(inp)
        if progress is not None:
            progress["t"] = time.perf_counter()
            progress["phase"] = "analytic"
            progress["iter"] = i
        if i == 0 and not ca.should_custom_ar(inp):
            log(f"rank{rank} analytic payload declined by should_custom_ar -- "
                f"this would only exercise the kernel, not the served route")
            return 1, 0.0
        if skew_every and (i + 1) % skew_every == 0 and rank == 0:
            # Deliberately let the other ranks run ahead, so they arrive at
            # step i+1 while this rank still holds step i's slot. This is the
            # only thing that exercises parity double buffering.
            torch.cuda.synchronize()
            time.sleep(0.002)
        want = torch.zeros_like(k)
        for r in range(W):
            want += k * (r + 1)
        if not torch.equal(out, want):
            bad += 1
            worst = max(worst, (out - want).abs().max().item())
            if bad <= 3:
                log(f"rank{rank} iter {i}: MISMATCH maxabs={worst:.3e} "
                    f"n_diff={int((out != want).sum())}")
        if (i + 1) % 2000 == 0:
            log(f"rank{rank} analytic {i + 1}/{iters} bad={bad}")
    return bad, worst


def check_dtypes(ca, rank, device, log, progress=None):
    """Against RCCL, across the payload shapes decode actually uses, plus the
    cross-rank bitwise requirement. Also catches the silent-zero landmine."""
    fails = 0
    g = torch.Generator(device=device).manual_seed(7)
    cases = [(t, h, dt) for t, h in ((1, 4096), (2, 4096), (8, 4096), (32, 4096))
             for dt in (torch.float16, torch.bfloat16, torch.float32)]
    for tokens, hidden, dt in cases:
        inp = _mk((tokens, hidden), dt, g, device) * 4
        ref = inp.clone()
        dist.all_reduce(ref)  # RCCL is the oracle here, not the thing under test
        got = ca.all_reduce(inp)
        if progress is not None:
            progress["t"] = time.perf_counter()
            progress["phase"] = f"dtypes {tokens}x{hidden} {dt}"
        # not the zero / not-the-input landmine, explicitly
        if torch.equal(got, torch.zeros_like(got)):
            log(f"rank{rank} {tokens}x{hidden} {dt}: ALL ZEROS (kernel declined)")
            fails += 1
            continue
        if torch.equal(got, inp) and W > 1:
            log(f"rank{rank} {tokens}x{hidden} {dt}: returned input unchanged")
            fails += 1
            continue
        # The gate is bitwise equality against the kernel's documented semantics:
        # fp32 accumulation in ascending rank order, then ONE downcast. RCCL is
        # only reported, never gated -- it reduces in a different order, so it
        # legitimately differs by an ulp, and gating on it would either fail on a
        # correct kernel or, with a loose tolerance, pass a wrong one.
        parts = [torch.empty_like(inp) for _ in range(W)]
        dist.all_gather(parts, inp)
        acc = torch.zeros(inp.shape, dtype=torch.float32, device=device)
        for part in parts:
            acc += part.float()
        want = acc.to(dt)
        if not torch.equal(got, want):
            log(f"rank{rank} {tokens}x{hidden} {dt}: NOT fp32-ascending-exact "
                f"n_diff={int((got != want).sum())} "
                f"maxabs={(got.float() - want.float()).abs().max().item():.3e}")
            fails += 1
        d = (got.float() - ref.float()).abs().max().item()
        ulp = float(torch.finfo(dt).eps) * max(1e-6, ref.abs().max().item())
        if d > 4 * ulp:
            log(f"rank{rank} {tokens}x{hidden} {dt}: {d:.3e} vs RCCL exceeds "
                f"4 ulp ({4 * ulp:.3e}) -- not just accumulation order")
            fails += 1
        # every rank must hold bitwise identical bytes
        mine = got.reshape(-1)[:64].contiguous()
        gathered = [torch.empty_like(mine) for _ in range(W)]
        dist.all_gather(gathered, mine)
        if not all(torch.equal(mine, other) for other in gathered):
            log(f"rank{rank} {tokens}x{hidden} {dt}: ranks disagree bitwise")
            fails += 1
    return fails


def check_graph(ca, rank, device, log, replays=50, progress=None):
    """The sequence number must be device-resident. Capture once, then replay with
    fresh inputs: a frozen seq gives a wedge (hang) or a stale slot (wrong sum)."""
    g = torch.Generator(device=device).manual_seed(11)
    shape = (2, 4096)  # 32 KiB fp32; above the ceiling custom_all_reduce()
    # returns None and the capture path would be silently untested.
    k = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
    inp = (k * (rank + 1)).contiguous()
    out = ca.all_reduce(inp)  # warm the path outside capture
    torch.cuda.synchronize()
    dist.barrier()
    cg = torch.cuda.CUDAGraph()
    try:
        with ca.capture():
            with torch.cuda.graph(cg):
                out = ca.custom_all_reduce(inp)
                if out is None:
                    raise AssertionError(
                        "custom_all_reduce() declined the payload inside capture "
                        "(should_custom_ar false): the graph path is untested")
    except Exception as e:  # capture itself refused
        log(f"rank{rank} graph capture FAILED: {type(e).__name__}: {e}")
        return 1
    dist.barrier()
    bad = 0
    for i in range(replays):
        k = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
        inp.copy_(k * (rank + 1))
        cg.replay()
        torch.cuda.synchronize()
        if progress is not None:
            progress["t"] = time.perf_counter()
            progress["phase"] = "graph replay"
            progress["iter"] = i
        want = torch.zeros_like(k)
        for r in range(W):
            want += k * (r + 1)
        if not torch.equal(out, want):
            bad += 1
            if bad <= 2:
                log(f"rank{rank} graph replay {i}: MISMATCH "
                    f"maxabs={(out - want).abs().max().item():.3e}")
    if bad == 0:
        log(f"rank{rank} graph: captured, {replays} replays, 0 mismatches")
    return bad


def check_capacity(ca, rank, device, log):
    from vllm.distributed.device_communicators.custom_all_reduce import (
        PULL_SLOT_BYTES)
    fails = 0
    # The payloads decode actually produces at hidden=4096 in fp16: M=1 (8 kB)
    # and M=2 with MTP (16 kB). Both must be accepted.
    for tokens in (1, 2):
        inp = torch.zeros(tokens, 4096, device=device, dtype=torch.float16)
        if not ca.should_custom_ar(inp):
            log(f"rank{rank} should_custom_ar declined the real M={tokens} "
                f"decode payload")
            fails += 1
    # The performance ceiling, not the memory ceiling: a payload above it is a
    # correct but slower pull, and accepting it would be a silent regression. The
    # ceiling is per-algo because the two kernels move different amounts of data --
    # 32 kB for the one-shot (its measured crossover), 128 kB for the two-shot (the
    # largest payload measured to win). PULL_SLOT_BYTES is still the memory ceiling
    # for both, which is why it stays in the list above: the kernel would walk out of
    # its staging area, so it must decline there no matter which algo is selected.
    from vllm.distributed.device_communicators.custom_all_reduce import (
        PULL_2SHOT_ALGOS, PULL_2SHOT_MAX_PAYLOAD_BYTES, PULL_MAX_PAYLOAD_BYTES)
    CAP = (
        PULL_2SHOT_MAX_PAYLOAD_BYTES
        if os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", "") in PULL_2SHOT_ALGOS
        else PULL_MAX_PAYLOAD_BYTES
    )
    for nbytes in (8 * 1024, CAP, CAP + 2, 2 * CAP, PULL_SLOT_BYTES):
        t_ = torch.zeros(nbytes // 2, device=device, dtype=torch.float16)
        want = nbytes <= CAP
        if ca.should_custom_ar(t_) != want:
            log(f"rank{rank} should_custom_ar({nbytes} B) = "
                f"{ca.should_custom_ar(t_)} (expected {want})")
            fails += 1
    return fails


def bench(ca, rank, device, log, iters):
    """Steady-state cost per collective, against RCCL on the same payload.

    Timed with CUDA events around a back-to-back loop, so the queue stays full
    and this measures throughput per collective the way a decode step pays for it.
    The verification in check_analytic dominates any wall-clock timing there, which
    is why this exists separately: the same shape measured 634 us/call there and
    is far cheaper here.

    Three columns on purpose. `eager` pays the input->staging copy the unregistered
    path does; `graph` is what a captured decode step actually runs; `rccl` is the
    incumbent. Only the graph-vs-rccl pair decides whether this path is worth a
    serving boot.
    """
    if rank == 0:
        log(f"{'payload':>10} {'rccl':>9} {'pull eager':>11} {'pull graph':>11} "
            f"{'1stage':>9}")
    # Timing-only comparison against the generic kernel. cross_device_reduce_1stage
    # reads peers' REGISTERED (cached) tensors across the link, while the pull
    # kernel reads its staging area, which comes from hipExtMallocWithFlags(...,
    # hipDeviceMallocUncached) -- upstream's flag for *signals* on MI200. Same 7
    # peer reads, different memory class, so the gap between the 1stage and pull
    # columns is evidence about the allocation flag rather than about the
    # algorithm. It is NOT a correctness reference: 1stage syncs with the
    # push-shaped mesh this fabric cannot order, which is why it is last and why
    # nothing here gates on it.
    algo_saved = os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", "")
    for elems in (4096, 8192, 12288, 32768, 65536, 131072,
                      262144):  # 8 KiB .. 512 KiB fp16
        inp = torch.randn(elems, generator=torch.Generator(device=device)
                          .manual_seed(3), device=device).half()
        out = torch.empty_like(inp)

        def timeit(fn):
            for _ in range(100):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters):
                fn()
            b.record()
            torch.cuda.synchronize()
            return a.elapsed_time(b) / iters * 1e3

        t_rccl = timeit(lambda: dist.all_reduce(inp))
        t_eager = timeit(lambda: ca.all_reduce(inp, out=out))
        os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = "1stage"
        try:
            t_generic = timeit(lambda: ca.all_reduce(inp, out=out))
        except Exception:
            t_generic = float("nan")
        os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = algo_saved
        cg = torch.cuda.CUDAGraph()
        t_graph = float("nan")
        try:
            with ca.capture():
                with torch.cuda.graph(cg):
                    captured = ca.custom_all_reduce(inp)
                # Above the payload ceiling custom_all_reduce() declines, so the
                # graph captures NOTHING and replaying it measures the empty graph
                # at ~0.6 us -- which looks like a spectacular result and means
                # nothing. Report it as capped instead.
                if captured is None:
                    raise AssertionError("declined")
            for _ in range(100):
                cg.replay()
            torch.cuda.synchronize()
            dist.barrier()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(iters):
                cg.replay()
            b.record()
            torch.cuda.synchronize()
            t_graph = a.elapsed_time(b) / iters * 1e3
        except AssertionError:
            t_graph = float("nan")
            if rank == 0:
                log(f"   ({elems * 2 / 1024:.0f} kB: above the ceiling, pull "
                    f"declines -> no graph to time)")
        except Exception as e:
            t_graph = float("nan")
            if rank == 0:
                log(f"graph bench skipped: {type(e).__name__}: {e}")
        if rank == 0:
            log(f"{elems * 2 / 1024:>8.0f}kB {t_rccl:>8.1f}us {t_eager:>9.1f}us "
                f"{t_graph:>9.1f}us {t_generic:>8.1f}us")
        del inp, out
        torch.cuda.empty_cache()


def hang_guard(rank, seconds, progress):
    """Hard-exit this rank if the kernels stop making progress.

    Not politeness -- survival. The consumer SPINS, so a protocol bug does not
    return an error, it wedges the device: the kernel never retires, and
    # Chosen here rather than at import so the gate can speak for either kernel;
    `timeout` on the parent does NOT reap mp.spawn children, so eight processes go
    on spinning on eight GPUs until someone notices minutes later (this happened
    once while writing this gate). A Python watchdog cannot interrupt a running
    kernel, but it can kill the process, which retires the work.
    """
    def watch():
        while True:
            time.sleep(5.0)
            if time.perf_counter() - progress["t"] > seconds:
                print(f"rank{rank} HANG GUARD: no progress for {seconds}s at "
                      f"phase={progress['phase']} iter={progress['iter']} -- "
                      f"exiting to retire the spinning kernel", flush=True)
                os._exit(97)

    th = threading.Thread(target=watch, daemon=True, name=f"hangguard{rank}")
    th.start()


def worker(rank, world, args, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=world)

    def log(msg):
        print(msg, flush=True)

    progress = {"t": time.perf_counter(), "phase": "init", "iter": 0}
    if args.hang_guard:
        hang_guard(rank, args.hang_guard, progress)

    from vllm.distributed.device_communicators.custom_all_reduce import (
        PULL_REGIONS, PULL_SLOT_BYTES, CustomAllreduce, gfx906_pull_ar_selected)

    if not gfx906_pull_ar_selected():
        log(f"rank{rank} gates did not engage; check env")
        sys.exit(2)

    ca = CustomAllreduce(group=dist.group.WORLD, device=rank)
    if ca.disabled:
        log(f"rank{rank} CustomAllreduce disabled -- the PCIe gate still fired")
        sys.exit(2)
    if ca.pull_buffer_ptrs is None:
        log(f"rank{rank} pull payload buffers were never registered")
        sys.exit(2)
    if len(set(ca.pull_buffer_ptrs)) != world:
        log(f"rank{rank} pull payload buffers are not {world} distinct "
            f"IPC allocations")
        sys.exit(2)
    if PULL_REGIONS * PULL_SLOT_BYTES > ca.max_size:
        log(f"rank{rank} staging area {ca.max_size} B cannot hold two "
            f"{PULL_SLOT_BYTES} B slots")
        sys.exit(2)
    if rank == 0:
        log(f"custom AR active: algo="
            f"{os.environ.get('VLLM_CUSTOM_ALLREDUCE_ALGO')} "
            f"max_size={ca.max_size} slot={PULL_SLOT_BYTES} "
            f"fully_connected={ca.fully_connected} world={world}")

    if args.bench:
        bench(ca, rank, device, log, args.bench)
        dist.destroy_process_group()
        return

    results = {}
    results["dtypes"] = check_dtypes(ca, rank, device, log, progress)
    dist.barrier()
    results["graph"] = check_graph(ca, rank, device, log, 50, progress)
    dist.barrier()
    results["capacity"] = check_capacity(ca, rank, device, log)
    dist.barrier()
    t0 = time.perf_counter()
    bad, worst = check_analytic(ca, rank, device, args.stress, args.skew_every,
                                log, args.max_seconds, progress)
    dt = time.perf_counter() - t0
    results["analytic"] = bad
    if rank == 0 and args.stress:
        log(f"rank0 analytic: {args.stress} collectives in {dt:.1f} s "
            f"({dt / args.stress * 1e6:.2f} us/call), bad={bad}, "
            f"worst={worst:.3e}")
    dist.barrier()

    # Aggregate every rank's failure counts so one bad rank fails the run.
    vec = torch.tensor([results["dtypes"], results["graph"],
                        results["capacity"], results["analytic"]],
                       dtype=torch.int64, device=device)
    dist.all_reduce(vec)
    if rank == 0:
        log(f"TOTAL failures (dtypes, graph, capacity, analytic) = "
            f"{vec.tolist()}")
    dist.destroy_process_group()
    if int(vec.sum().item()) != 0:
        sys.exit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hang-guard", type=int, default=120,
                    help="seconds without progress before a rank hard-exits to "
                         "retire a spinning kernel (0 disables; see hang_guard)")
    ap.add_argument("--max-seconds", type=int, default=180,
                    help="wall-clock budget for the analytic stress (0 = "
                         "unbounded; see check_analytic's co-tenancy note)")
    ap.add_argument("--stress", type=int, default=20000,
                    help="analytic check iterations (0 skips the long stress)")
    ap.add_argument("--skew-every", type=int, default=64,
                    help="rank 0 falls behind every N iterations (0 disables)")
    ap.add_argument("--algo", default="2stage_pull",
                    choices=("1stage_pull", "pull", "2stage_pull", "2stage_pull_fused"),
                    help="which pull kernel to gate/bench; the two-shot is a "
                         "separate launch pair and needs its own verdict")
    ap.add_argument("--world", type=int, default=W)
    ap.add_argument("--port", type=int, default=29671)
    ap.add_argument("--bench", type=int, default=0,
                    help="bench steady-state cost per collective instead of "
                         "gating (iterations per shape)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no GPU; skipping")
        return 0
    n = torch.cuda.device_count()
    if n < a.world:
        print(f"needs {a.world} GPUs, found {n}; skipping")
        return 0
    # Selected here, in the parent, before the children exist: the C++ side reads
    # this per call, and the workers inherit the parent environment. Getting this
    # wrong is silent -- the gate then measures the other kernel and still prints
    # PASS, which is exactly what it did once while this was being written. The
    # rank's own init line echoes the algo for that reason.
    os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = a.algo
    mp.spawn(worker, args=(a.world, a, a.port), nprocs=a.world, join=True)
    print("PULL-AR GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
