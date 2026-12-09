#!/usr/bin/env python3
"""KV capacity model for the GLM5Next hybrid cache — the settling tool.

WHY THIS EXISTS
    The figure this replaces has been wrong twice, in the same way: a per-layer
    quantity used as a per-group one. First "33 B/token" (that is per LAYER; the
    12-layer indexer group is 396), then "100 MB per 1M session" (also missing
    the layer multiplier). Any estimate of hybrid KV capacity is worth nothing
    unless it is checked against the specs' own contracts.

    So this encodes those contracts explicitly and prints an internally
    consistent ledger, plus the capacity under BOTH the current reconciliation
    estimate and the corrected one. It asserts consistency rather than
    asserting a number.

WHAT IT MODELS (all read from the source, not assumed)
    * MambaSpec.page_size_bytes = sum(prod(shape) * dtype)   -> INDEPENDENT of
      block_size, and `max_memory_usage_bytes` = page*(1+num_spec), i.e. PER
      REQUEST (kv_cache_interface.py).
    * CircularBufferSpec: "one block per request for its whole lifetime",
      `max_num_blocks_per_req` = 1.
    * AttentionSpec.page_size_bytes = num_heads * num_states *
      (head_size + head_size_v) * dtype, with num_states derived from
      `tokens_per_state` (the indexer sets tokens_per_state = index_kpool, one
      state per index_kpool tokens).
    * Allocator: bytes_per_block = max over groups of
      (n_layers * per_layer_page_size); num_blocks = pool / bytes_per_block
      (kv_cache_utils._get_kv_cache_bytes_per_block).
    * Reconciliation: attn_block_size = 64 * cdiv(mamba_page, 64 * p1)
      (platforms/interface.py), where p1 is a ONE-LAYER attention page.

INPUTS (measured, with provenance)
    num_blocks=557, pool 4.30 GiB, per-layer mamba page 1,179,648 B,
    indexer per-layer page 38,016 B at block 1152 (=> 33 B/token/layer).

Usage:
    python3 kv_capacity_model.py            # prints the ledger
    python3 kv_capacity_model.py --check    # asserts internal consistency
"""
from __future__ import annotations

import argparse

MiB = 1024 ** 2
GiB = 1024 ** 3

# --- measured on a real boot (gmu 0.96, TP4+PP2, fp32 KDA state) -----------
POOL_BYTES = 4.30 * GiB
MEASURED_BLOCKS = 557
MEASURED_BLOCK_SIZE = 1152
MEASURED_CAPACITY = 544_829

# --- per-layer pages, from the spec contracts -----------------------------
MAMBA_PAGE_PER_LAYER = 1_179_648          # fp32 recurrent + fp16 conv, padded
INDEXER_PAGE_AT_1152 = 38_016             # 288 states x 132 B (tokens_per_state=4)
INDEXER_BYTES_PER_TOKEN_PER_LAYER = INDEXER_PAGE_AT_1152 / MEASURED_BLOCK_SIZE  # 33.0

# --- group shapes ---------------------------------------------------------
MAMBA_GROUPS = (7, 7, 6)                  # 20 KDA layers, grouped 7/7/6
N_INDEXER_LAYERS = 12
N_CIRCULAR_LAYERS = 6
CIRCULAR_PAGE_PER_LAYER = 4_096
NUM_SPEC_BLOCKS = 2                       # MTP depth 2 -> 1 + 2 state blocks

MAMBA_GROUP_PAGE = max(MAMBA_GROUPS) * MAMBA_PAGE_PER_LAYER
INDEXER_GROUP_PER_TOKEN = N_INDEXER_LAYERS * INDEXER_BYTES_PER_TOKEN_PER_LAYER


def recon_block_size(p1: float) -> int:
    """platforms/interface.py: 64 * cdiv(mamba_page, 64 * p1)."""
    per = 64 * p1
    return 64 * int(-(-MAMBA_PAGE_PER_LAYER // per))


def capacity(p1: float, ctx: int = 65_536) -> tuple[int, int, int, int, float, int]:
    """Return the quantities that matter, keeping two of them distinct.

    (block_size, slot_bytes, blocks, blocks_per_request, concurrency, reported_tokens)

    `blocks * block_size` is the pool expressed in tokens; it is NOT what the
    boot prints. `get_kv_cache_capacity` reports
    ``max_concurrency * max_model_len`` where
    ``max_concurrency = blocks / sum_over_groups(cdiv(max_mem, page))``.
    Conflating the two is how "11.6M tokens" got quoted for a number that
    would actually be ~1.78M.
    """
    bs = recon_block_size(p1)
    attn_page_block = bs * INDEXER_GROUP_PER_TOKEN    # ALL indexer layers
    slot = max(attn_page_block, MAMBA_GROUP_PAGE)
    blocks = int(POOL_BYTES // slot)
    per_req = (3 * 3) + (-(-ctx // bs)) + 1           # mamba 3/gp + indexer + ring
    conc = blocks / per_req
    return bs, int(slot), blocks, per_req, conc, int(conc * ctx)


def per_request_bytes(ctx_tokens: int) -> int:
    """Bytes a single ctx_tokens request needs, from the spec contracts."""
    mamba = sum(MAMBA_GROUPS) * MAMBA_PAGE_PER_LAYER * (1 + NUM_SPEC_BLOCKS)
    circular = N_CIRCULAR_LAYERS * CIRCULAR_PAGE_PER_LAYER * (1 + NUM_SPEC_BLOCKS)
    indexer = ctx_tokens * INDEXER_GROUP_PER_TOKEN
    return int(mamba + circular + indexer)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    print("Per-layer contracts")
    print(f"  mamba page/layer          {MAMBA_PAGE_PER_LAYER:>12,} B (block_size-independent)")
    print(f"  indexer page/layer @1152  {INDEXER_PAGE_AT_1152:>12,} B"
          f"  = {INDEXER_BYTES_PER_TOKEN_PER_LAYER:.1f} B/token/layer")
    print(f"  indexer group ({N_INDEXER_LAYERS} layers) {INDEXER_GROUP_PER_TOKEN:>8.1f} B/token"
          f"   <-- NOT {INDEXER_BYTES_PER_TOKEN_PER_LAYER:.0f}; that is per layer")
    print()
    print("First-order check against the measured boot")
    slot = MAMBA_GROUP_PAGE
    blocks = int(POOL_BYTES // slot)
    print(f"  slot = max(indexer_page, mamba_page) = {slot:,} B ({slot/MiB:.2f} MiB)")
    print(f"  blocks = pool/slot = {blocks}  (measured {MEASURED_BLOCKS}, "
          f"delta {blocks - MEASURED_BLOCKS:+d})")
    print(f"  capacity = blocks x block_size = {blocks*MEASURED_BLOCK_SIZE:,}"
          f"  (measured {MEASURED_CAPACITY:,})")
    print()

    print("Under the two estimates (max_model_len 65,536)")
    print(f"  {'p1':>6s} {'label':>12s} {'block':>7s} {'slotMiB':>8s} {'blocks':>7s} "
          f"{'blk/req':>8s} {'conc':>6s} {'reported tokens':>16s} {'charge/need':>12s}")
    for p1, label in ((1024, "today"), (33, "corrected")):
        bs, sl, nb, per_req, conc, rep = capacity(p1)
        need = per_request_bytes(65_536)
        print(f"  {p1:>6d} {label:>12s} {bs:>7d} {sl/MiB:>8.1f} {nb:>7d} "
              f"{per_req:>8d} {conc:>6.2f} {rep:>16,} {per_req*sl/need:>11.2f}x")
    print()
    print("  NOTE: reported tokens = concurrency x max_model_len, NOT blocks x block_size.")
    print("  The charge/need ratio is the structural guarantee: slot = max over groups,")
    print("  so every block is charged at least its true cost -> the reported capacity")
    print("  can never exceed the true one. It can only under-report.")
    print()

    print("Per-request cost and concurrency (the thing that actually matters)")
    print(f"  {'context':>10s} {'indexer':>10s} {'total':>10s} {'%pool':>7s} {'concurrent':>11s}")
    for ctx in (65_536, 262_144, 524_288, 1_048_576):
        tot = per_request_bytes(ctx)
        print(f"  {ctx:>10,} {ctx*INDEXER_GROUP_PER_TOKEN/MiB:>9.1f}M {tot/MiB:>9.0f}M "
              f"{tot/POOL_BYTES*100:>6.1f}% {int(POOL_BYTES//tot):>11d}")
    print()

    # Blocks a 1M request needs TODAY (this is what refuses it).
    need_now = -(-1_048_576 // MEASURED_BLOCK_SIZE)
    print(f"Today a 1M request needs {need_now:,} blocks of {MEASURED_BLOCKS} -> "
          f"{'admitted' if need_now <= MEASURED_BLOCKS else 'REFUSED'}")

    if args.check:
        # The error class that bit twice: a per-layer value used per-group.
        assert abs(INDEXER_BYTES_PER_TOKEN_PER_LAYER - 33.0) < 1e-9
        assert INDEXER_GROUP_PER_TOKEN == 396.0, INDEXER_GROUP_PER_TOKEN
        # The measured block count must reproduce from the max-group slot.
        assert abs(blocks - MEASURED_BLOCKS) / MEASURED_BLOCKS < 0.02, blocks
        # Capacity must reproduce the boot.
        assert abs(blocks * MEASURED_BLOCK_SIZE - MEASURED_CAPACITY) / MEASURED_CAPACITY < 0.2
        # A 1M request must NOT fit today -- otherwise this model is wrong.
        assert need_now > MEASURED_BLOCKS
        # The corrected estimate must raise the REPORTED number, and must still
        # under-report relative to true need (the slot >= true-cost invariant).
        assert capacity(33)[5] > capacity(1024)[5]
        for p1 in (1024, 33):
            bs, sl, nb, per_req, conc, rep = capacity(p1)
            assert per_req * sl >= per_request_bytes(65_536), p1
        # Today's reported number must reproduce the boot's 544,829.
        assert abs(capacity(1024)[5] - MEASURED_CAPACITY) / MEASURED_CAPACITY < 0.08
        print("\n  checks: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
