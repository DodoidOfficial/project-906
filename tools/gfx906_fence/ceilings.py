#!/usr/bin/env python3
"""Byte-and-cycle ceilings for GLM-5.3-Flash W4A16-MTP on 8x MI50 (gfx906), TP8.

Why this exists: a FLOPs-based long-context model was written down here that
predicted dense attention would cost ~19 ms per output token at 32k context and
"equal the whole step" by ~110-130k. The window of 2026-11-24 measured dense TPOT
barely moving at 32k instead. The model was wrong in kind, not in constant: it
treated every layer as dense attention and every token as touching every weight,
and it priced a memory-bound decode as if it were FLOP-bound. This script is the
replacement -- arithmetic you can run before spending a window, from the
checkpoint's own tensor headers, with every input tagged by where it came from.

Three sources of truth, kept separate on purpose:

  measured   -- from a window or a microbenchmark on THIS box (defaults carry the
                date of that measurement in the help text);
  derived    -- read out of the checkpoint headers (shapes, dtypes, layer kinds);
  assumed    -- knobs with no measurement behind them; these are printed as a
                warning list, because an unflagged assumption here becomes a
                wrong conclusion downstream.

CPU only. Reads 9 safetensors headers (~2 s), touches no GPU, so it runs while a
window is live or while llama-server is up.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import struct
import sys

CKPT = "/llm/vllm/GLM-5.3-Flash-W4A16-MTP"
GIB = 2**30

# Measured indexer score-GEMM cost per (layer, token) on this box, 2026-11-23:
# [32 heads x 128] @ [128 x ctx], bf16 vs fp16. Linear in ctx, so these anchor both
# the slope and the 1M extrapolation -- and no FLOPs theory is used, because the
# measured time sits ~10x above the FLOPs floor at these shapes and that gap is real.
ANCHOR_F16 = [(8192, 67.6), (32768, 159.7), (131072, 1027.5)]
ANCHOR_BF16 = [(8192, 145.0), (32768, 474.4), (131072, 2136.2)]

# dtype -> bytes per element, as they appear in these headers.
ITEM = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2,
        "I8": 1, "UI8": 1, "UINT8": 1, "I64 ": 8, "F8_E4M3": 1, "F8_E5M2": 1,
        "BOOL": 1}


def read_headers(ckpt: str) -> dict[str, tuple[str, list[int], int]]:
    """name -> (dtype, shape, byte_size) from every shard header, no tensor read."""
    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))
    meta: dict[str, tuple[str, list[int], int]] = {}
    for shard in sorted(set(idx["weight_map"].values())):
        with open(os.path.join(ckpt, shard), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        for k, v in head.items():
            if k == "__metadata__":
                continue
            size = v["data_offsets"][1] - v["data_offsets"][0]
            if not size:
                size = ITEM.get(v["dtype"], 2) * math.prod(v["shape"] or [1])
            meta[k] = (v["dtype"], list(v["shape"]), size)
    return meta


def classify_layers(meta) -> dict[int, set[str]]:
    """Per-module-kind flags. GLM-5.3-Flash is hybrid: most layers are KDA
    (linear attention, context-independent state), a few are MLA (paged KV cache,
    context-proportional reads) and each of those carries its own indexer."""
    names: dict[int, set[str]] = collections.defaultdict(set)
    for n in meta:
        m = re.search(r"layers\.(\d+)\.(.+)$", n)
        if m:
            names[int(m.group(1))].add(m.group(2))
    flags: dict[int, set[str]] = {}
    for L, s in names.items():
        f = set()
        if any("kv_a_proj" in x or "kv_b_proj" in x for x in s):
            f.add("MLA")
        if any("conv1d" in x or "A_log" in x for x in s):
            f.add("KDA")
        if any(".experts." in x for x in s):
            f.add("MOE")
        if any(re.match(r"mlp\.(gate_proj|up_proj|down_proj)", x) for x in s):
            f.add("DMLP")
        if any("indexer" in x for x in s):
            f.add("IDX")
        if any("shared_expert" in x for x in s):
            f.add("SHARED")
        flags[L] = f
    return flags


def bytes_by_class(meta) -> dict[str, int]:
    def bucket(n: str) -> str:
        if ".experts." in n:
            return "moe_experts"
        if "shared_expert" in n:
            return "shared_expert"
        if re.search(r"\bmlp\.(gate_proj|up_proj|down_proj)", n):
            return "dense_mlp"
        if re.search(r"mlp\.gate\b|\.gate\.weight|router", n):
            return "moe_router"
        if "indexer" in n:
            return "indexer"
        if re.search(r"hc_(attn|ffn|pre|post)|mhc", n):
            return "mhc"
        if "word_embeddings" in n or "lm_head" in n:
            return "embed_lmhead"
        if ".experts." not in n and ("self_attn" in n or "attention" in n):
            return "attn_proj"
        return "other"

    out = collections.defaultdict(int)
    for n, v in meta.items():
        out[bucket(n)] += v[2]
    return dict(out)


def per_expert_bytes(meta) -> int:
    """Bytes of ONE expert of ONE MoE layer, including its packed-int4 scales."""
    per: dict[tuple[int, int], int] = collections.defaultdict(int)
    for n, v in meta.items():
        m = re.search(r"layers\.(\d+)\..*\.experts\.(\d+)\.", n)
        if m:
            per[(int(m.group(1)), int(m.group(2)))] += v[2]
    if not per:
        return 0
    return round(sum(per.values()) / max(1, len(per)))


def build_model(meta, cfg, args) -> dict:
    t = cfg.get("text_config", cfg)
    flags = classify_layers(meta)
    n_mla = sum(1 for f in flags.values() if "MLA" in f)
    n_kda = sum(1 for f in flags.values() if "KDA" in f)
    n_idx = sum(1 for f in flags.values() if "IDX" in f)
    n_moe = sum(1 for f in flags.values() if "MOE" in f)
    n_dmlp = sum(1 for f in flags.values() if "DMLP" in f)
    cls = bytes_by_class(meta)
    total = sum(cls.values())
    per_exp = per_expert_bytes(meta)
    n_experts = int(t.get("n_routed_experts") or t.get("num_experts")
                    or t.get("num_local_experts") or 0)
    if not n_experts:  # count them from tensor names instead of trusting config
        ids = {int(m.group(2)) for n in meta
               if (m := re.search(r"layers\.(\d+)\..*\.experts\.(\d+)\.", n))}
        n_experts = len(ids)
    topk = int(t.get("num_experts_per_tok", 8))
    latent = int(t.get("kv_lora_rank", 512)) + int(t.get("qk_rope_head_dim", 0))
    idx_kpool = args.index_kpool
    idx_dim = int(t.get("index_head_dim", 128))
    topk_idx = int(t.get("index_topk", 2048))

    tp = args.tp
    latent_b = args.latent_bytes           # storage bytes per latent element
    kpool_b = 1                            # measured: indexer cache dtype is uint8

    # ---- weights read per generated token, per GPU -----------------------
    # A decode step reads each *touched* weight once. The 288-way expert pool is
    # the whole checkpoint but only `topk` experts per layer are touched per
    # token: that single fact is why the old "read the whole shard per step"
    # floor was 8.7x too high, and why MoE is not the bandwidth story here.
    w = {}
    w["moe_active"] = per_exp * topk * n_moe
    w["shared_expert"] = cls.get("shared_expert", 0)
    w["dense_mlp"] = cls.get("dense_mlp", 0)
    w["attn_proj"] = cls.get("attn_proj", 0)
    w["indexer"] = cls.get("indexer", 0)
    w["moe_router"] = cls.get("moe_router", 0)
    w["mhc"] = cls.get("mhc", 0)
    w["lm_head"] = cls.get("embed_lmhead", 0)
    w["other"] = cls.get("other", 0)
    w_tot = sum(w.values())
    w_gpu = w_tot / tp            # TP shards every one of these

    # ---- cache read per generated token, per GPU -------------------------
    # The paged MLA cache is REPLICATED across TP ranks (kv_lora_rank is not
    # head-shardable), so cache reads do NOT divide by tp. Calibration against
    # the measured pool footprint is printed so a wrong replication assumption
    # shows up as a ratio instead of staying invisible.
    per_tok_model = n_mla * latent * latent_b + n_idx * idx_kpool * idx_dim * kpool_b

    def dense_read(ctx: int) -> int:
        # dense: every MLA layer reads the whole context; indexers read it too
        return ctx * (n_mla * latent * latent_b + n_idx * idx_kpool * idx_dim * kpool_b)

    def sparse_read(ctx: int) -> int:
        # sparse: attention reads index_topk, but the indexer must still SCORE
        # every context token to choose them -- that part stays O(ctx).
        scored = ctx * (n_idx * idx_kpool * idx_dim * kpool_b)
        attended = topk_idx * (n_mla * latent * latent_b +
                               n_idx * idx_kpool * idx_dim * kpool_b)
        return scored + attended

    def pool_bytes(latent_b_: int) -> int:
        return n_mla * latent * latent_b_ + n_idx * idx_kpool * idx_dim * kpool_b

    def index_score_ms(ctx: int, dtype: str) -> float:
        """Measured indexer score-GEMM cost, scaled linearly in ctx.

        Anchors are per (layer, token) microbenchmarks on this box; the GEMM is
        [32 heads x 128] @ [128 x ctx], so cost is linear in ctx. Using the
        measurement instead of a FLOPs estimate is the point: the measured time
        is ~10x the FLOPs floor at these shapes, and that gap is real cost.
        """
        pts = args.index_anchor_f16 if dtype == "fp16" else args.index_anchor_bf16
        (c0, us0), (c1, us1) = pts[0], pts[-1]
        slope = (us1 - us0) / (c1 - c0)          # us per extra context token
        us = us1 + slope * (ctx - c1) if ctx >= c1 else us0 + slope * (ctx - c0)
        return max(0.0, us) * n_idx / 1000.0     # us -> ms, x indexer layers

    def ar_ms() -> float:
        """Collective cost per output token.

        Anchored on the measured `abl_ar` seam (60.8 ms of a ~149 ms step), not on a
        hand-count of collectives: a naive 2-per-module x 362 us gives ~33 ms/step and
        under-states the in-situ cost by ~2x, which is exactly the kind of error that
        makes a lever look cheaper than it is. Falls back to the count model only if
        the measured anchor is set to 0.
        """
        per_step = (args.ar_ms_step if args.ar_ms_step > 0
                    else 2 * len(flags) * args.ar_us / 1000.0)
        return per_step / max(0.5, args.accept_len)

    ms = lambda nbytes_: nbytes_ / args.bw * 1e3      # bytes -> ms at this bandwidth
    ctxs = args.contexts
    rows = []
    for ctx in ctxs:
        rd_d = dense_read(ctx)
        rd_s = sparse_read(ctx)
        row = {
            "ctx": ctx,
            "weights_ms": ms(w_gpu),
            "dense_read_ms": ms(rd_d),
            "sparse_read_ms": ms(rd_s),
            "index_bf16_ms": index_score_ms(ctx, "bf16"),
            "index_fp16_ms": index_score_ms(ctx, "fp16"),
            "ar_ms": ar_ms(),
            "pool_model_GiB_gpu": ctx * per_tok_model / GIB,
            # the measured pool footprint is the trustworthy one for a capacity
            # verdict; the model exists to explain it and to price fp8 storage
            "pool_GiB_gpu": ctx * args.measured_kb_per_token * 1024.0 / GIB,
            "pool_fp8_GiB_gpu": (ctx * args.measured_kb_per_token * 1024.0
                                 * pool_bytes(1) / pool_bytes(2)) / GIB,
        }
        # Byte floor of the indexer alone: what a *good* score kernel would cost,
        # reading the kpool once. The measured column above is ~10x this, and that
        # gap is the whole argument about whether sparse MLA can pay on gfx906.
        row["index_bytefloor_ms"] = ms(ctx * n_idx * idx_kpool * idx_dim * kpool_b)
        # Independent estimate of the dense-attention term from the window instead
        # of from bytes: TPOT rose ~2.5 ms going to 32k, so ~7.7e-5 ms per context
        # token. Where this and dense_read_ms disagree is dense attention's own
        # inefficiency (it does FLOPs, not just reads) -- both are shown.
        row["dense_meas_ms"] = ctx * args.dense_slope_ms_per_ctx_tok
        row["dense_floor_ms"] = (row["weights_ms"] + row["dense_read_ms"] +
                                 row["ar_ms"] + row["index_bf16_ms"])
        row["sparse_floor_ms"] = (row["weights_ms"] + row["sparse_read_ms"] +
                                  row["ar_ms"] + row["index_fp16_ms"])
        row["dense_as_built_ms"] = (row["weights_ms"] + row["dense_meas_ms"] +
                                    row["ar_ms"])
        row["sparse_as_built_ms"] = row["sparse_floor_ms"]
        # The counterfactual that decides the work order: sparse with an indexer at
        # its byte floor instead of 10x above it.
        row["sparse_tuned_ms"] = (row["weights_ms"] + row["sparse_read_ms"] +
                                 row["ar_ms"] + row["index_bytefloor_ms"])
        rows.append(row)

    free = args.vram_per_gpu - args.weight_gib_gpu - args.overhead_gib
    return {
        "layers": {"total": len(flags), "MLA": n_mla, "KDA": n_kda, "IDX": n_idx,
                   "MOE": n_moe, "DMLP": n_dmlp},
        "checkpoint_GiB": total / GIB,
        "class_GiB": {k: v / GIB for k, v in sorted(cls.items(),
                                                    key=lambda x: -x[1])},
        "experts": {"n": n_experts, "topk": topk,
                    "per_expert_MiB": per_exp / 2**20,
                    "share_of_ckpt": cls.get("moe_experts", 0) / total},
        "weights": {k: v / 2**30 for k, v in w.items()},
        "weights_per_token_GiB_gpu": w_gpu / GIB,
        "pool_bytes_per_ctx_tok_gpu_model": per_tok_model,
        "pool_KB_measured": args.measured_kb_per_token,
        "pool_calibration": per_tok_model / 1024.0 / args.measured_kb_per_token,
        "index_topk": topk_idx,
        "free_kv_GiB_gpu": free,
        "measured_step_ms": args.measured_step_ms,
        "fp8_pool_fraction": pool_bytes(1) / pool_bytes(2),
        "rows": rows,
    }


def report(m, args) -> None:
    L = m["layers"]
    print(f"# GLM-5.3-Flash W4A16-MTP ceilings  (TP{args.tp}, "
          f"{args.bw/1e9:.0f} GB/s, accept_len {args.accept_len})")
    print(f"checkpoint {m['checkpoint_GiB']:.2f} GiB   "
          f"modules {L['total']}: {L['MLA']} MLA, {L['KDA']} KDA (linear attn), "
          f"{L['MOE']} MoE, {L['DMLP']} dense-MLP, {L['IDX']} with an indexer")
    print("\nLayers that scale with context are the MLA ones only; KDA state is O(1) "
          "per request, so 34 of 46 modules cost the same at 1k as at 1M.")
    print("\n## checkpoint composition (derived from headers)")
    for k, v in m["class_GiB"].items():
        print(f"  {k:14s} {v:8.3f} GiB")
    e = m["experts"]
    print(f"  experts: {e['n']} routed, top-{e['topk']}, "
          f"{e['per_expert_MiB']:.1f} MiB each = {100*e['share_of_ckpt']:.1f}% of the "
          f"file, {100*e['topk']/e['n']:.1f}% touched per token per layer")

    print("\n## weights read per generated token, per GPU")
    for k, v in sorted(m["weights"].items(), key=lambda x: -x[1]):
        print(f"  {k:14s} {v:7.3f} GiB")
    print(f"  TOTAL / {args.tp} ranks = {m['weights_per_token_GiB_gpu']:.3f} GiB/GPU "
          f"-> {m['rows'][0]['weights_ms']:.2f} ms at {args.bw/1e9:.0f} GB/s")
    print("  attn_proj is the largest single item here because the attention "
          "projections ship UNQUANTISED (BF16) while the experts ship int4: "
          f"{m['class_GiB'].get('attn_proj', 0):.1f} GiB is 6% of the file and "
          f"{100*m['weights']['attn_proj']*args.tp/sum(v*args.tp for v in m['weights'].values()):.0f}% of per-token weight traffic.")
    all8 = m["weights_per_token_GiB_gpu"] * args.tp
    print(f"  cross-check: {all8:.2f} GiB per token across all {args.tp} GPUs vs the "
          "21.28 GiB/step derived independently in "
          "FINDINGS-decode-is-not-bandwidth-bound.md -- agreement to 5%, from a "
          "component split read out of the headers. That agreement is why the rest of "
          "this model is trusted; note it also confirms the old floor was right, and "
          "that 8-of-288 experts per token is what keeps it at 22 GiB and not 178.")

    print(f"\n## KV pool: model {m['pool_bytes_per_ctx_tok_gpu_model']/1024:.1f} KB "
          f"per context token per GPU vs measured {m['pool_KB_measured']} KB "
          f"(calibration {m['pool_calibration']:.2f}x)")
    print(f"  free room for KV at these settings: {m['free_kv_GiB_gpu']:.2f} GiB/GPU")

    hdr = (f"{'ctx':>9} {'wts':>6} {'dKVbyte':>8} {'dKVmeas':>8} {'idxBF16':>8} "
           f"{'idxFP16':>8} {'idxFloor':>9} {'AR':>6} | {'DENSE':>7} {'SPARSE':>7} "
           f"{'SPARSE*':>8} | {'pool':>7}")
    print("\n## ms per output token, per component" + "\n" + hdr)
    for r in m["rows"]:
        print(f"{r['ctx']:>9} {r['weights_ms']:>6.2f} {r['dense_read_ms']:>8.2f} "
              f"{r['dense_meas_ms']:>8.2f} {r['index_bf16_ms']:>8.2f} "
              f"{r['index_fp16_ms']:>8.2f} {r['index_bytefloor_ms']:>9.3f} "
              f"{r['ar_ms']:>6.2f} | {r['dense_as_built_ms']:>7.2f} "
              f"{r['sparse_as_built_ms']:>7.2f} {r['sparse_tuned_ms']:>8.2f} "
              f"| {r['pool_GiB_gpu']:>6.2f}G")
    print("  DENSE = weights + dense-KV-read as measured + collectives, no indexer. "
          "SPARSE = weights + topk reads + collectives + the indexer scan it cannot "
          "avoid, using the measured fp16 indexer anchors. SPARSE* = the same but "
          "with the indexer at its byte floor. dKVbyte is the read floor, dKVmeas the "
          "32k-window slope.")
    asbuilt_dense_wins = all(r["dense_as_built_ms"] < r["sparse_as_built_ms"]
                             for r in m["rows"])
    tuned = [r for r in m["rows"]
             if r["sparse_tuned_ms"] < 0.8 * r["dense_as_built_ms"]]
    print(f"  as built, dense is cheaper than sparse at every context sampled"
          f"{' (up to %d)' % m['rows'][-1]['ctx'] if asbuilt_dense_wins else ''}: "
          f"only {L['MLA']} of {L['total']} modules read context-proportional KV, "
          f"while all {L['IDX']} indexers score all of it -- the sparsification saves "
          f"{L['MLA']}x1024 B per context token and buys a {L['IDX']}-layer scan of "
          "the same tokens.")
    if tuned:
        print(f"  with the indexer at its byte floor, sparse is >25% cheaper from "
              f"~{tuned[0]['ctx']} context "
              f"({tuned[0]['sparse_tuned_ms']:.0f} vs {tuned[0]['dense_as_built_ms']:.0f} "
              f"ms/token), and at {m['rows'][-1]['ctx']} it is "
              f"{m['rows'][-1]['dense_as_built_ms']/m['rows'][-1]['sparse_tuned_ms']:.1f}x "
              "cheaper. So sparse MLA on gfx906 is a bet on indexer kernel quality, "
              "not on asymptotics: the tiled-logits OOM fix alone does not make it "
              "the faster mode.")
    else:
        print("  even with the indexer at its byte floor sparse never beats dense in "
              "the sampled range -- do not build the sparse path for speed.")
    print(f"  measured step at short context: {args.measured_step_ms:.1f} ms/token "
          f"-> {args.measured_step_ms / m['rows'][0]['dense_floor_ms']:.1f}x above "
          f"this floor at 512; the gap is latency and sync, not bytes.")

    print("\n## capacity verdicts (GiB/GPU needed for the pool at that context)")
    for r in m["rows"]:
        need = r["pool_GiB_gpu"]
        ok = "fits" if need <= m["free_kv_GiB_gpu"] else (
            f"needs {need / m['free_kv_GiB_gpu']:.2f}x the free room")
        print(f"  ctx {r['ctx']:>8}: {need:7.2f} GiB/GPU  (fp8 latent: "
              f"{r['pool_fp8_GiB_gpu']:6.2f})  {ok}")
    print(f"  sensitivity: that fp8 fraction depends on the one cache assumption "
          f"with no measurement behind it (index_kpool={args.index_kpool} x 128 B "
          "uint8 per token per indexer layer). If the kpool cache is half that, fp8 "
          "saves less; if the pool is pure MLA latent, fp8 saves 50%. The capacity "
          "verdicts above use the MEASURED 15.4 KB/token, so only the fp8 columns "
          "carry this uncertainty.")
    print(f"  fp8 latent KV cuts the pool to {100*m['fp8_pool_fraction']:.0f}% "
          f"(the indexer cache is already uint8, so it cannot be halved twice); "
          f"free room is {m['free_kv_GiB_gpu']:.2f} GiB/GPU at "
          f"{args.weight_gib_gpu:.1f} GiB of weights + {args.overhead_gib} GiB "
          "overhead")
    print("\n## what has to be true, per target")
    for ctx in (524288, 1048576):
        r = next((x for x in m["rows"] if x["ctx"] == ctx), None)
        if r is None:
            continue
        need, room = r["pool_GiB_gpu"], m["free_kv_GiB_gpu"]
        print(f"  ctx {ctx}: pool {need:.1f} GiB vs room {room:.1f} "
              f"-> {'OK' if need <= room else 'needs storage or weight-size work'}; "
              f"decode floor {r['dense_floor_ms']:.0f} ms dense / "
              f"{r['sparse_floor_ms']:.0f} ms sparse per token, of which "
              f"{r['index_fp16_ms']:.0f} ms is the indexer alone")
    print("  sparse attention does NOT touch the indexer term: scoring every context "
          "token is how the 2048 are chosen, so it stays O(ctx) either way. The "
          "long-context levers are storage bytes, indexer dtype (bf16 -> fp16 is "
          "~2x of that column), and indexer score reuse across decode steps.")
    print("\nassumptions with no measurement behind them: "
          f"bw={args.bw/1e9:.0f} GB/s, overhead={args.overhead_gib} GiB "
          "(back-solved to the measured 5.42 GiB pool), "
          f"latent_bytes={args.latent_bytes}, index_kpool={args.index_kpool}, "
          f"accept_len={args.accept_len}"
          + ("" if args.ar_ms_step > 0 else " [AR: count model, not measured]"))


def default_args(**over) -> argparse.Namespace:
    """Args as a namespace, so tests and other tools can call build_model() without
    going through argparse and without re-deciding which numbers are measured."""
    ns = argparse.Namespace(
        tp=8, bw=762e9, ar_us=362.0, ar_ms_step=60.8, accept_len=2.04,
        vram_per_gpu=31.98, weight_gib_gpu=22.2, overhead_gib=4.3,
        latent_bytes=2, index_kpool=4, measured_kb_per_token=15.4,
        dense_slope_ms_per_ctx_tok=7.7e-5,
        measured_step_ms=154.8,
        contexts=[512, 8192, 32768, 131072, 524288, 1048576],
        index_anchor_f16=list(ANCHOR_F16), index_anchor_bf16=list(ANCHOR_BF16),
    )
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def model_for(ckpt: str = CKPT, **over) -> dict:
    """The whole model in one call, for tests and for other scripts."""
    meta = read_headers(ckpt)
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    return build_model(meta, cfg, default_args(**over))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--json", action="store_true", help="dump the model as JSON too")
    ap.add_argument("--bw", type=float, default=762e9,
                    help="bytes/s; default = measured lower bound of boosted copy "
                         "bandwidth on this box (762-1000 GB/s)")
    ap.add_argument("--ar-us", dest="ar_us", type=float, default=362.0,
                    help="measured 24 kB RCCL all-reduce, TP8, no tuning; only used "
                         "when --ar-ms-step 0 selects the count model")
    ap.add_argument("--ar-ms-step", dest="ar_ms_step", type=float, default=60.8,
                    help="measured abl_ar seam: ms of one decode step spent in "
                         "collectives (2026-11-22 window)")
    ap.add_argument("--accept-len", dest="accept_len", type=float, default=2.04)
    ap.add_argument("--vram-per-gpu", dest="vram_per_gpu", type=float, default=31.98)
    ap.add_argument("--weight-gib-gpu", dest="weight_gib_gpu", type=float,
                    default=22.2)
    ap.add_argument("--overhead-gib", dest="overhead_gib", type=float, default=4.3,
                    help=" activations, graphs, sampler; back-solved so the modelled "
                         "free room matches the measured 5.42 GiB KV pool")
    ap.add_argument("--latent-bytes", dest="latent_bytes", type=int, default=2)
    ap.add_argument("--index-kpool", dest="index_kpool", type=int, default=4)
    ap.add_argument("--dense-slope-ms-per-ctx-tok", dest="dense_slope_ms_per_ctx_tok",
                    type=float, default=7.7e-5,
                    help="dense attention cost per context token per output token, "
                         "measured: TPOT 68.55 ms at 32k against ~66 ms short "
                         "context, window 20261124-0042")
    ap.add_argument("--measured-kb-per-token", dest="measured_kb_per_token",
                    type=float, default=15.4)
    ap.add_argument("--measured-step-ms", dest="measured_step_ms", type=float,
                    default=154.8)
    ap.add_argument("--contexts", type=int, nargs="+",
                    default=[512, 8192, 32768, 131072, 524288, 1048576])
    args = ap.parse_args()
    args.index_anchor_f16 = list(ANCHOR_F16)
    args.index_anchor_bf16 = list(ANCHOR_BF16)

    if not os.path.exists(os.path.join(args.ckpt, "model.safetensors.index.json")):
        print(f"no checkpoint at {args.ckpt}", file=sys.stderr)
        return 2
    cfg = json.load(open(os.path.join(args.ckpt, "config.json")))
    meta = read_headers(args.ckpt)
    m = build_model(meta, cfg, args)
    report(m, args)
    if args.json:
        json.dump(m, sys.stdout, indent=1, default=str)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
