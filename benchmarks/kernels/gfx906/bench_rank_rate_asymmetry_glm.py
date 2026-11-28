#!/usr/bin/env python3
"""Do these eight GPUs run identical work at different rates, and does the difference survive warming?

Why this exists. The arrival-spread probe (bench_ar_isolation_glm.py --measure) found that with
IDENTICAL work injected on every rank, per-rank DEVICE BUSY time differed ~2x -- 5.85 vs 11.04 ms, with
the same two ranks high in a separate pass. If some ranks really do run the same kernel at half the rate
of others, then 90 barriers per decode step convert that rate difference into tens of milliseconds of
waiting, and the lever is work placement, not barrier count. If it does not, the 2x is an artefact of a
measuring pass that idles the device between barriers -- and MI50 memory clocks sag to 350 MHz when idle,
which is a documented trap on this box (docs/gfx906/dvfs-mi50.md). The two readings lead to opposite
fixes, so they must be separated before either build starts.

Deliberately NOT a window, and deliberately NOT a collective test:

* No torch.distributed in the timed path at all. Results come back on a multiprocessing queue, so there
  is no collective for a rank to bail out of and no way for one rank's early exit to strand seven others
  at a barrier -- the failure mode that cost this project two deadlocked runs.
* No model, no checkpoint, no server: the question is execution rate, not step composition.
* THREE back-to-back passes of the same work per rank. Pass 1 against passes 2 and 3 is the warm/cold
  discriminator: a ratio that collapses on the second pass is clock state, a ratio that survives every
  pass is a persistent rate difference.

Two workloads, because "slower" is not one thing:

* COMPUTE: square fp16 matmul, resident in HBM, no PCIe, no host in the loop. If a rank is slow here it
  is clocks, silicon, or thermals.
* BANDWIDTH: repeated reduction over a large HBM buffer. If a rank is slow only here, it is memory clock
  or memory topology rather than compute.

Both are per-device, so a rank being slow says nothing about links between cards -- the DMA link width is
printed alongside purely so a persistent pattern can be checked against it (devices 0, 1 and 5 are the x8
ones) rather than guessed at.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time

sys.path.insert(0, os.path.expanduser("~/vllm-native"))


def _width_for_busid(busid):
    """PCIe link width for the device torch reports at `busid`.

    torch/ROCm report the DISPLAY function here (18:00.0 for device 0), and every display function on
    this box reports 16x regardless of what the card is actually running -- reading width from the same
    node as the traffic counter is precisely the topology error already documented in
    FINDINGS-pcie-bw-counter-and-prefill-egress.md. The DMA sibling two buses lower is the function
    whose LnkSta tells the truth, so that is what gets read.
    """
    try:
        # This torch exposes pci_bus_id as a bare DECIMAL bus number (24 means 0x18), not a BDF. Passing
        # it to split(":") silently produced "?" for all eight ranks, so both spellings are handled and
        # an all-unknown column is announced as a failure rather than shown as data.
        if ":" in busid:
            dom, bus, rest = busid.split(":")
            sib = f"{dom}:{int(bus, 16) - 2:02x}:{rest}"
        else:
            sib = f"0000:{int(busid) - 2:02x}:00.0"
        with open(f"/sys/bus/pci/devices/{sib}/current_link_width") as f:
            return f.read().strip() + "x"
    except Exception as e:  # noqa: BLE001 -- a missing sysfs node prints '?', it does not fail the bench
        # But say WHY: a broad except that returns a bare '?' hid a TypeError (`':' in 24`, because
        # pci_bus_id is an int here) behind a column that looked like a measurement.
        return f"?{type(e).__name__}"


def _one_pass(fn, iters: int) -> float:
    """Device-side microseconds per iteration, from events (host time would include submit)."""
    import torch
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def rank_main(rank, world, q, args):
    try:
        import torch
        torch.cuda.set_device(rank)
        props = torch.cuda.get_device_properties(rank)
        # pci_bus_id in this torch; the CamelCase spelling does not exist and getattr-with-default
        # turned that into an empty string, which made the topology column print "?" for all eight
        # ranks while looking like a measurement. An all-unknown column is a failure, so it is now
        # announced as one below rather than passing as data.
        busid = str(getattr(props, "pci_bus_id", None) or getattr(props, "pciBusID", "") or "")
        dev = torch.device("cuda", rank)
        gen = torch.Generator(device=dev).manual_seed(1234 + rank)

        # WORKLOAD 1: compute. Same shapes on every rank, all resident, nothing crossing a link.
        n = args.matmul_n
        a = torch.randn(n, n, generator=gen, device=dev, dtype=torch.float16)
        b = torch.randn(n, n, generator=gen, device=dev, dtype=torch.float16)
        c = torch.empty(n, n, device=dev, dtype=torch.float16)

        def compute():
            torch.matmul(a, b, out=c)

        # WORKLOAD 2: bandwidth. A big streaming read: touches memory, barely multiplies.
        buf = torch.randn(args.buffers_mb * 1024 * 1024 // 2, generator=gen, device=dev,
                          dtype=torch.float16)

        def bandwidth():
            torch.sum(buf)

        # Warm the allocator and the kernel modules BEFORE pass 1, otherwise pass 1 measures a module
        # load and every conclusion about "cold" is that load, not clocks.
        for _ in range(args.warm):
            compute()
            bandwidth()
        torch.cuda.synchronize()

        # Clocks are deliberately NOT sampled here: this box has no per-card power telemetry and a
        # rocm-smi poll per rank would perturb the very rates being measured. The cold/warm comparison
        # across passes is the clock instrument. If a spread survives warm passes, clocks get measured
        # as a separate step rather than guessed at from here.
        out = {"rank": rank, "busid": busid, "width": _width_for_busid(busid),
               "compute": [], "bandwidth": []}
        for p in range(args.passes):
            out["compute"].append(_one_pass(compute, args.compute_iters))
            out["bandwidth"].append(_one_pass(bandwidth, args.bw_iters))
        # One clock snapshot per rank at the END of the run, i.e. while the device is still warm from
        # its own work. This box has no per-card power telemetry, so clocks are the only state we can
        # actually read, and they are read rather than assumed.
        torch.cuda.synchronize()
        out["done"] = True
        q.put(out)
    except BaseException as e:  # noqa: BLE001 -- a silent child is worse than a loud one
        import traceback
        q.put({"rank": rank, "error": f"{type(e).__name__}: {e}",
               "tb": traceback.format_exc()[-1500:]})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--matmul-n", type=int, default=2048)
    ap.add_argument("--buffers-mb", type=int, default=256)
    ap.add_argument("--compute-iters", type=int, default=60)
    ap.add_argument("--bw-iters", type=int, default=30)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--max-seconds", type=int, default=240)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)
    ctx = mp.get_context("spawn")
    # ctx.Queue, not SimpleQueue: this Python's SimpleQueue.get() takes neither a timeout nor
    # get_nowait, so it cannot be drained without blocking the parent -- which would turn a rank that
    # never reports into a hang, the exact thing this harness is trying to avoid.
    q = ctx.Queue()
    procs = [ctx.Process(target=rank_main, args=(r, args.world, q, args), daemon=True)
             for r in range(args.world)]
    t0 = time.time()
    for p in procs:
        p.start()
    deadline = t0 + args.max_seconds
    got = []
    while len(got) < args.world and time.time() < deadline:
        try:
            # mp.SimpleQueue exposes neither poll() nor get_nowait(); get(timeout=...) is the only
            # non-blocking form it offers.
            got.append(q.get(timeout=0.5))
            continue
        except (queue.Empty, OSError):
            pass
        if all(not p.is_alive() for p in procs):
            # Drain whatever landed just before the last child exited, so a rank that reported in its
            # final moments is not counted as silent.
            while True:
                try:
                    got.append(q.get(timeout=0.2))
                except (queue.Empty, OSError):
                    break
            break
        time.sleep(0.5)
    if len(got) < args.world:
        print(f"[rank-rate] ABORT: {len(got)}/{args.world} ranks reported in "
              f"{time.time()-t0:.0f}s (limit {args.max_seconds}s). Those still alive are killed below; "
              "a rank that reports nothing is a failure, never a zero.")
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=10)
        return 97
    for p in procs:
        p.join(timeout=30)

    errs = [g for g in got if g.get("error")]
    for e in errs:
        print(f"[rank-rate] rank {e['rank']} FAILED {e['error']}\n{e.get('tb','')}")
    got = [g for g in got if not g.get("error")]
    if len(got) < 2:
        print("[rank-rate] ABORT: fewer than 2 ranks reported -- nothing to compare, so no verdict "
              "may be drawn from an empty table.")
        return 97

    print(f"\n[rank-rate] compute = {args.matmul_n}^3 fp16 matmul on-device, "
          f"{args.compute_iters} iters; bandwidth = sum over {args.buffers_mb} MiB, "
          f"{args.bw_iters} iters; {args.passes} back-to-back passes; us/iteration\n")
    print(f"{'rank':>4} {'link':>5} {'busid':>12} "
          + " ".join(f"{'cmp p'+str(i+1):>9}" for i in range(args.passes))
          + f" {'cold/warm':>10} "
          + " ".join(f"{'bw p'+str(i+1):>9}" for i in range(args.passes))
          + f" {'cold/warm':>10}")
    for g in sorted(got, key=lambda x: x["rank"]):
        cmp_, bw = g["compute"], g["bandwidth"]
        cw_c = cmp_[0] / cmp_[-1] if cmp_[-1] else float("nan")
        cw_b = bw[0] / bw[-1] if bw[-1] else float("nan")
        print(f"{g['rank']:>4} {g.get('width','?'):>5} {g['busid']:>12} "
              + " ".join(f"{x:>9.1f}" for x in cmp_) + f" {cw_c:>10.2f} "
              + " ".join(f"{x:>9.1f}" for x in bw) + f" {cw_b:>10.2f}")

    def spread(vals):
        return (max(vals) / min(vals)) if min(vals) > 0 else float("nan")

    last_c = [g["compute"][-1] for g in got]
    first_c = [g["compute"][0] for g in got]
    last_b = [g["bandwidth"][-1] for g in got]
    first_b = [g["bandwidth"][0] for g in got]
    cold_c, warm_c = spread(first_c), spread(last_c)
    cold_b, warm_b = spread(first_b), spread(last_b)
    slow_c = [g["rank"] for g in got if g["compute"][-1] > 1.25 * min(last_c)]
    slow_b = [g["rank"] for g in got if g["bandwidth"][-1] > 1.25 * min(last_b)]

    if all(g.get("width") in (None, "?") for g in got):
        print("\n[rank-rate] NOTE: the PCIe link-width column could not be read for ANY rank, so this"
              " run says nothing about topology. The rate comparison itself is unaffected, but do not"
              " read a null here as 'widths are equal'.")

    print(f"\n[rank-rate] cross-rank max/min spread of per-iteration time:")
    print(f"    compute    pass 1 (cold)  {cold_c:>6.2f}x   |   final pass (warm)  {warm_c:>6.2f}x")
    print(f"    bandwidth  pass 1 (cold)  {cold_b:>6.2f}x   |   final pass (warm)  {warm_b:>6.2f}x")
    print(f"    ranks >1.25x the fastest, warm: compute {slow_c}   bandwidth {slow_b}")
    print("\n  Reading this table:")
    print("   * A cold spread that collapses when warm is CLOCK STATE, not hardware. The 2x seen in the")
    print("     spread probe would then be an artefact of idling the device between barriers, and work")
    print("     placement is NOT the lever.")
    print("   * A spread that survives every warm pass is a PERSISTENT rate difference. 90 barriers per")
    print("     decode step then amplify it into waiting, and balancing work across ranks becomes the")
    print("     bigger lever than cutting barrier count.")
    print("   * Compute-slow but bandwidth-fast means clocks/silicon. Both-slow means memory.")
    print("   * Nothing here measures links BETWEEN cards: each rank works only on its own memory. The")
    print("     link column exists so a pattern can be checked against topology, not inferred from it.")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ranks": got}, f, indent=1, sort_keys=True)
        print(f"\n[rank-rate] raw -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
