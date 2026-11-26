#!/usr/bin/env python3
"""Where does the pull two-shot stop beating RCCL? Measure past the software cap.

The shipping ceiling (`PULL_2SHOT_MAX_PAYLOAD_BYTES = 128 KiB`) was set because 128 KiB was the largest
payload ever MEASURED, with the advantage still 2.9x there and monotone below it. The routing census
then found that the most frequent declined payloads are 144 KiB and 192 KiB -- 1.1x and 1.5x past a cap
that was placed where the data stopped, not where the curve turned over. This bench answers the question
the cap is pretending to answer: at what payload does the two-shot actually lose?

It raises the software cap (the staging slot is 1 MiB, so the kernel is not memory-limited here) and
times both implementations at the SAME shapes, so this is a measurement of the crossing point rather
than an extrapolation of the table. The correctness check is not optional: a kernel that quietly
declines returns zeros, and a zeros-fast "win" is exactly the false result this file exists to avoid.

Contended by design -- the resident inference server holds all eight GPUs, which is how the original
table was measured too, so the two columns stay comparable and the crossing point is the part that
transfers.

    torchrun --nproc_per_node=8 --master_port=29629 bench_ar_ceiling.py --max-seconds 240
"""
import argparse
import os
import time

import torch
import torch.distributed as dist

# rows at hidden 4096 fp16: bytes = rows * 4096 * 2. 16 rows == 128 KiB == the current cap.
ROWS = [1, 2, 3, 8, 12, 16, 18, 24, 32, 48, 64]
HIDDEN = 4096


def timeit(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--max-seconds", type=float, default=240.0,
                    help="wall-clock bound: this spins all 8 GPUs, which starves the serving model "
                         "and is starved by it, so it must never be able to run away")
    a = ap.parse_args()
    t_start = time.perf_counter()

    os.environ.setdefault("VLLM_CUSTOM_ALLREDUCE_ALGO", "2stage_pull")
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world() if hasattr(dist, "get_world") else dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dev = torch.device("cuda", torch.cuda.current_device())

    import vllm.distributed.device_communicators.custom_all_reduce as car
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    # Lift the software ceiling so the KERNEL, not the policy, decides. The staging slot is 1 MiB, so
    # this is not asking the kernel to run out of buffer -- it is asking where it stops being faster.
    old2, old1 = car.PULL_2SHOT_MAX_PAYLOAD_BYTES, car.PULL_MAX_PAYLOAD_BYTES
    car.PULL_2SHOT_MAX_PAYLOAD_BYTES = car.PULL_SLOT_BYTES
    car.PULL_MAX_PAYLOAD_BYTES = car.PULL_SLOT_BYTES
    if rank == 0:
        print(f"[bench] ceiling lifted: 2shot {old2/1024:.0f}KiB -> "
              f"{car.PULL_2SHOT_MAX_PAYLOAD_BYTES/1024:.0f}KiB (slot), algo="
              f"{os.environ['VLLM_CUSTOM_ALLREDUCE_ALGO']}", flush=True)

    cpu_group = dist.new_group(backend="gloo")
    ca = CustomAllreduce(group=cpu_group, device=dev, register_graph_buffers=False)
    if rank == 0:
        print(f"[bench] world={world} custom_ar disabled={ca.disabled}", flush=True)
        print(f"{'payload':>9} {'rows':>5} {'rccl us':>9} {'pull2 us':>9} {'speedup':>8} "
              f"{'maxdiff':>9}  note", flush=True)

    expected = sum(range(1, world + 1))
    rows_out = []
    for rows in ROWS:
        if time.perf_counter() - t_start > a.max_seconds:
            if rank == 0:
                print(f"[bench] stopped at wall-clock bound {a.max_seconds:.0f}s", flush=True)
            break
        nbytes = rows * HIDDEN * 2
        inp = torch.full((rows, HIDDEN), float(rank + 1), dtype=torch.float16, device=dev)
        accepted = (not ca.disabled) and ca.should_custom_ar(inp)
        if not accepted:
            if rank == 0:
                print(f"{nbytes/1024:8.0f}K {rows:5d} {'-':>9} {'-':>9} {'-':>8} {'-':>9}  "
                      f"DECLINED even with lifted cap", flush=True)
            del inp
            continue

        # Correctness first. A declined/failed kernel leaves zeros; timing that is a free win.
        # all_reduce is OUT-OF-PLACE: it returns a new tensor and leaves the input alone. The first
        # version checked the clone it had passed in, so every row reported maxdiff=35.0 -- the
        # untouched rank-1 value against the expected sum of 1..8 -- and called a healthy kernel WRONG.
        # Timing alone cannot separate "fast" from "not actually the pull kernel", so the route has to
        # be asserted by value, especially above the shipping cap where a decline could silently fall
        # back to NCCL and still look like a win.
        chk = inp.clone()
        out = ca.all_reduce(chk)
        torch.cuda.synchronize()
        dist.barrier()
        maxdiff = float((out.float() - expected).abs().max().item())
        if maxdiff > 0.5:
            print(f"[bench] rank{rank} PULL CORRECTNESS FAILED at {nbytes // 1024} KiB: "
                  f"maxdiff={maxdiff:.3f} expected={expected}", flush=True)

        rccl_us = timeit(lambda: dist.all_reduce(inp), a.iters, a.warmup)
        if time.perf_counter() - t_start > a.max_seconds:
            pull_us = float("nan")
        else:
            pull_us = timeit(lambda: ca.all_reduce(inp), a.iters, a.warmup)
        sp = rccl_us / pull_us if pull_us == pull_us and pull_us > 0 else float("nan")
        note = "AT/ABOVE current 128KiB cap" if nbytes > 128 * 1024 else ""
        if maxdiff > 0.5:
            note += f" WRONG(maxdiff={maxdiff:.2f})"
        if rank == 0:
            print(f"{nbytes/1024:8.0f}K {rows:5d} {rccl_us:9.1f} {pull_us:9.1f} {sp:7.2f}x "
                  f"{maxdiff:9.3f}  {note}", flush=True)
            rows_out.append((nbytes, sp))
        del inp, chk

    if rank == 0 and rows_out:
        losers = [n for n, s in rows_out if s == s and s < 1.0]
        win = [n for n, s in rows_out if s == s and s >= 1.0]
        print(f"[bench] pull2 wins up to "
              f"{max(win)/1024:.0f}KiB" if win else "[bench] pull2 never won", flush=True)
        if losers:
            print(f"[bench] first loss at {min(losers)/1024:.0f}KiB -- the ceiling belongs at "
                  f"{min(losers)//2048*2048//1024:.0f}KiB or below (largest win below the first "
                  f"loss), and it must be a measured number, not the last one that happened to "
                  f"be tabulated", flush=True)
        else:
            print("[bench] no loss found in the swept range: the 128KiB cap is inside the "
                  "winning region and is costing time on every payload above it", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
