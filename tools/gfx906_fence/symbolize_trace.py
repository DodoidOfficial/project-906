#!/usr/bin/env python3
"""Resolve `lib:<soname>+0x<offset>` kernel nodes in a hip-trace to real symbol names.

Why this exists. `tools/gfx906_fence/hip_trace.c` names kernels with `dladdr`, which refuses to return
hidden/local symbols. Every kernel that is not exported therefore lands in the trace as an address, and the
census of a decode graph -- the thing that decides whether the residue is "many cheap nodes" or "a few
expensive ones" -- is only as good as its names. In the 2026-11-29 probe, 563 of 749 kernel launches were
address-only, and the class breakdown built on top of that was unusable: dense GEMMs are hidden symbols, so a
GLM layer looked like it issued 1.25 GEMMs when the config says it issues 7-9.

The offset is not a coin flip. hip_trace.c records `kp.func - di.dli_fbase`, and for a shared object the
runtime address is `load_base + st_value`, so **the recorded offset is the ELF virtual address**. That makes
resolution a lookup, not a guess, and it is stable across runs -- which is why the interposer emits file plus
offset instead of a bare address.

Confidence is reported, never assumed:

  exact     the offset equals a symbol's st_value
  inside    the offset falls within [st_value, st_value+st_size) of a function symbol
  nearest   the closest preceding symbol, nothing covers the offset -- a HINT, not a name
  none      no symbol table, or the offset precedes every symbol

Symbol tables come from `nm --defined-only --print-size`, which reads `.symtab` and so sees local symbols
`dladdr` hides. Tables are cached on disk keyed by path+size+mtime; the first run on libtorch_hip.so (172k
symbols) is slow and every later run is not.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

CACHE = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "gfx906_symcache"

# Classification of a resolved name into the buckets the cost ledger uses. Order matters: the first
# match wins, so specific families are tested before the generic torch-native ones.
CLASS_RULES = [
    ("collective", r"all_?reduce|allreduce|two_?shot|one_?shot|nccl|rccl|pull_|custom_ar"),
    ("moe",        r"moe_|moeq|q4_gemm|align_block|count_and_sort|MergeSort|expert"),
    ("mhc",        r"_pre_mixes|_layer_in|_mix_sink|sinkhorn|mhc_|hyper_?connect"),
    ("attention",  r"mla|mqa|sparse_attn|paged_|concat_and_cache|index_?select|top_?k_per_row|"
                   r"convert_req_index|kv_?cache|rope"),
    ("kda",        r"kda|gdn|recurrent|conv1d|chunk_|state_?update"),
    ("gemm",       r"gemm|gemv|matmul|tensile|skinny|llmm1|spec_gemv|wgrad|dgrad|"
                   r"^cijk_|_alik_|_bklj_|_ailk_|_bljk_|contraction|tensor_?correction"),
    ("reduce",     r"reduce_kernel|ReduceOp|softmax|argmax|amax|norm_kernel|_norm_"),
    ("elementwise", r"elementwise|vectorized_|fill_|copy_|cat_arr|CatArray|unrolled_|index_kernel|"
                    r"compare_|where_kernel|clamp"),
    ("convert",    r"convert_kernel|cast_kernel|to_copy|tofloat32|float16_copy|_to_copy|quant"),
]


# Per-layer-pass markers. A divisor that comes from a command-line flag is an assumption, and this one was:
# a census divided an 81-node graph by `--layers 4` and published 20 nodes/layer, when the graph holds exactly
# one KV write and one MoE align -- one layer-pass -- and the number was 81. The model's own per-layer kernels
# are the only honest divisor, because every layer emits them exactly once.
LAYER_MARKERS = [
    ("kv_write", r"concat_and_cache|concat_and_cache_mla"),      # every attention layer, exactly once
    ("moe_align", r"align_block_size"),                          # every MoE layer (dense layers: none)
    ("sort_topk", r"MergeSortTopK|topk_per_row|[Tt]opK.*[Ss]ort"),
]


def layer_passes(nodes: list, resolve) -> tuple[int, dict]:
    """(layer-passes this graph covers, per-marker counts) from kernels that appear once per layer."""
    counts: dict[str, int] = {}
    for _c, name in nodes:
        nm, _conf = resolve(name)
        key = nm or name
        for label, pat in LAYER_MARKERS:
            if re.search(pat, key):
                counts[label] = counts.get(label, 0) + _c
    # KV write is the primary marker: it is emitted by attention, which EVERY layer has. MoE align counts only
    # MoE layers, so on a model with dense-layer replacement it undercounts by design.
    n = counts.get("kv_write") or counts.get("sort_topk") or counts.get("moe_align") or 0
    return n, counts


def resolve_name(raw: str, resolved: dict, symtbl: dict) -> tuple[str, str]:
    """(name, confidence) for a raw kernel label. Library offsets come from `resolved`,
    module handles from the trace's own hipModuleGetFunction records."""
    if raw.startswith("module:"):
        nm = symtbl.get(raw[len("module:"):], "")
        return (nm, "exact") if nm else ("", "module-handle")
    if raw.startswith("lib:"):
        r = resolved.get(raw)
        if r and r[2] in ("exact", "inside") and r[1]:
            return r[1], r[2]
        return "", (r[2] if r else "unresolved")
    return raw, "named-by-dladdr"


def classify(name: str) -> str:
    low = name.lower()
    for label, pat in CLASS_RULES:
        if re.search(pat, low):
            return label
    return "other"


def load_symtab(path: str) -> tuple[list[int], list[tuple[int, int, str]], str]:
    """Sorted (addrs, (size,name) per addr, status) for one shared object, disk-cached."""
    p = Path(path)
    if not p.exists():
        return [], [], "file-missing"
    st = p.stat()
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"{p.name}.{st.st_size}.{int(st.st_mtime)}.json"
    if key.exists():
        try:
            d = json.loads(key.read_text())
            return d["addrs"], [tuple(x) for x in d["syms"]], d["status"]
        except Exception:                                     # noqa: BLE001
            pass
    try:
        raw = subprocess.run(["nm", "--defined-only", "--print-size", str(p)],
                             capture_output=True, text=True, timeout=900).stdout
    except Exception as exc:                                  # noqa: BLE001
        return [], [], f"nm-failed:{type(exc).__name__}"
    by_addr: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for line in raw.splitlines():
        f = line.split(" ", 3)
        if len(f) < 4:
            continue
        try:
            a = int(f[0], 16)
        except ValueError:
            continue
        size = int(f[1], 16) if len(f[1]) > 1 else 0
        typ, name = f[2].strip(), f[3].strip()
        if typ and typ not in "TtWwiDdRrBb":                   # keep text/weak/data, skip undefined
            continue
        by_addr[a].append((size, typ, name))
    addrs = sorted(by_addr)
    syms = []
    for a in addrs:
        cands = by_addr[a]
        # Prefer a sized function symbol, then any sized symbol, then the first name.
        cands.sort(key=lambda c: (c[0] == 0, c[1] not in "TtW"))
        syms.append((cands[0][0], cands[0][2]))
    status = "symtab" if len(addrs) > 1000 else "dynsym-only-or-thin"
    key.write_text(json.dumps({"addrs": addrs, "syms": [list(s) for s in syms], "status": status}))
    return addrs, syms, status


def resolve(libs: dict[str, str], soname: str, off: int,
            tables: dict) -> tuple[str, str, str]:
    """Return (name, confidence, note) for one `lib:<soname>+0x<off>`."""
    path = libs.get(soname)
    if not path:
        return "", "no-libmap", f"trace has no libmap line for {soname}"
    if path not in tables:
        tables[path] = load_symtab(path)
    addrs, syms, status = tables[path]
    if not addrs:
        return "", f"no-symbols:{status}", path
    i = bisect.bisect_right(addrs, off) - 1
    if i < 0:
        return "", "before-first-symbol", path
    size, name = syms[i]
    base = addrs[i]
    if off == base:
        return name, "exact", f"{soname}+0x{off:x} == st_value"
    if size and off - base < size:
        return name, "inside", f"+0x{off - base:x} into a {size}-byte symbol"
    return name, "nearest", (f"nearest preceding symbol, {off - base} bytes past it; "
                             f"no symbol covers the offset")


def parse_trace(text: str) -> tuple[dict, list, list, list, dict]:
    """Return (libmap, kernel_hist, graphs, marks, symtab).

    `symtab` maps a function address to the name the interposer learned at capture time -- for Triton
    and any hipModuleLoad'd code object, `dladdr` cannot name the kernel, but hipModuleGetFunction was
    called with a NAME, and the trace kept it. So `module:0x...` nodes resolve from the file itself,
    with no symbol tables involved.
    """
    libs: dict[str, str] = {}
    symtab: dict[str, str] = {}
    kernels: list[tuple[int, str]] = []
    graphs: list[dict] = []
    marks: list[str] = []
    cur: dict | None = None
    for line in text.splitlines():
        if line.startswith("# libmap "):
            _, _, soname, path = line.split(" ", 3)
            libs[soname] = path.strip()
        elif line.startswith("# kernel "):
            rest = line[len("# kernel "):]
            cnt, _, name = rest.partition(" ")
            if cnt.isdigit():
                kernels.append((int(cnt), name.strip()))
                if cur is not None:
                    cur["nodes"].append((int(cnt), name.strip()))
        elif line.startswith("# graph "):
            d = dict(re.findall(r"(\w+)=([^\s]+)", line))
            d["phase"] = marks[-1] if marks else "?"
            d["nodes"] = []
            graphs.append(d)
            cur = d
        elif line.startswith("# sym "):
            m = re.search(r"func=(0x[0-9a-f]+)\s+mod=\S+\s+name=(\S+)", line)
            if m and m.group(2) not in ("", "?"):
                symtab[m.group(1)] = m.group(2)
        elif line.startswith("# mark "):
            m = re.search(r"phase=(\S+)", line)
            if m:
                marks.append(m.group(1))
    return libs, kernels, graphs, marks, symtab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", help="a hip-trace file, or a directory of them")
    ap.add_argument("--top", type=int, default=25, help="how many resolved kernels to print per class")
    ap.add_argument("--layers", type=int, default=4,
                    help="model layers in the probe, to turn per-graph counts into per-layer ones")
    ap.add_argument("--json", default="", help="also write machine-readable output here")
    ap.add_argument("--selftest", action="store_true",
                    help="prove the resolver resolves a symbol it knows, before trusting any answer")
    args = ap.parse_args()

    here = Path(args.trace)
    files = sorted(here.glob("trace_*.txt")) if here.is_dir() else [here]
    if not files:
        raise SystemExit(f"no traces at {args.trace}")

    tables: dict = {}
    libmap: dict[str, str] = {}
    hist: Counter = Counter()
    graphs: list[dict] = []
    marks: list[str] = []
    symtbl: dict[str, str] = {}
    for f in files:
        libs, kernels, gs, ms, syms = parse_trace(f.read_text(errors="replace"))
        symtbl.update(syms)
        libmap.update(libs)
        # A trace re-emits the histogram on every dump, and a name's count only ever grows within a
        # process. SUMMING the dumps inflates every number (this file has 21 dumps), so take the MAX
        # per name. Graph lines are emitted once per captured graph, so those are kept as they come.
        for n, name in kernels:
            if n > hist[name]:
                hist[name] = n
        graphs += gs
        marks += ms

    total_launches = sum(hist.values())
    addr_only = {k: v for k, v in hist.items() if k.startswith("lib:") or k.startswith("module:")}
    print(f"=== hip-trace symbolisation: {len(files)} trace(s) ===")
    print(f"  distinct kernels    {len(hist)}   launches {total_launches}")
    print(f"  address-only        {len(addr_only)} distinct, {sum(addr_only.values())} launches "
          f"({100.0 * sum(addr_only.values()) / max(1, total_launches):.1f}% of launches)")
    print(f"  libmap entries      {sorted(libmap)}")

    if args.selftest:
        ok = bad = 0
        for soname, path in libmap.items():
            addrs, syms, status = load_symtab(path)
            if not addrs:
                print(f"  SELFTEST {soname}: no symbols ({status})")
                continue
            pick = len(addrs) // 2
            name, conf, note = resolve(libmap, soname, addrs[pick], tables)
            good = (name == syms[pick][1] and conf == "exact")
            ok += good
            bad += (not good)
            print(f"  SELFTEST {soname}: addr 0x{addrs[pick]:x} -> {name[:48]!r} {conf} "
                  f"{'OK' if good else 'MISMATCH -- do not trust this run'}")
        if bad:
            print(f"  SELFTEST FAILED ({bad} of {ok + bad}): resolution is not identity on known symbols")
            return 1
        print(f"  SELFTEST passed: {ok}/{ok + bad} resolve to themselves at their own st_value")

    resolved: dict[str, tuple[int, str, str, str]] = {}
    tally = Counter()
    for key, n in addr_only.items():
        if key.startswith("module:"):
            nm = symtbl.get(key[len("module:"):], "")
            if nm:
                resolved[key] = (n, nm, "exact",
                                 "named by the interposer's own hipModuleGetFunction record")
                tally["exact"] += n
            else:
                resolved[key] = (n, "", "module-handle",
                                 "no hipModuleGetFunction record for this handle in the trace")
                tally["module-handle"] += n
            continue
        m = re.match(r"lib:([^+]+)\+0x([0-9a-f]+)$", key)
        if not m:
            resolved[key] = (n, "", "unparsed", key)
            tally["unparsed"] += n
            continue
        name, conf, note = resolve(libmap, m.group(1), int(m.group(2), 16), tables)
        resolved[key] = (n, name, conf, note)
        tally[conf] += n

    print("\n  resolution of the address-only launches:")
    for k in ("exact", "inside", "nearest", "module-handle", "no-libmap", "no-symbols:*",
              "before-first-symbol", "unparsed"):
        v = sum(n for c, n in tally.items() if c.startswith(k.split("*")[0]))
        if v:
            print(f"    {k:20s} {v:6d} launches")
    hard = sum(n for k, n in tally.items() if k not in ("exact", "inside"))
    named_now = (total_launches - sum(addr_only.values())
                 + sum(n for n, _nm, c, _note in resolved.values() if c in ("exact", "inside")))
    print(f"    -> named with confidence: {named_now} of {total_launches} launches; "
          f"still unknown: {hard}")

    st_resolve = resolve_name          # the census names nodes through the same rules as the histogram

    # Per-class launch census, named and unresolved kept apart so a gap is visible as a gap.
    by_class: dict[str, Counter] = defaultdict(Counter)
    for name, n in hist.items():
        if name.startswith("lib:") or name.startswith("module:"):
            nm, conf = resolved[name][1], resolved[name][2]
            if conf in ("exact", "inside") and nm:
                by_class[classify(nm)][nm] += n
            else:
                by_class["UNRESOLVED"][name] += n
        else:
            by_class[classify(name)][name] += n

    print(f"\n=== kernel launches by class. PROCESS-WIDE histogram: it counts eager warm-up and every")
    print(f"    captured bucket, so the /layer column is INDICATIVE ONLY. The node counts that matter are")
    print(f"    the per-graph lines at the end; per-graph kernel lists need one interposer change (below).")
    for cls in sorted(by_class, key=lambda c: -sum(by_class[c].values())):
        tot = sum(by_class[cls].values())
        print(f"\n  {cls:12s} {tot:5d} launches  ({tot / args.layers:6.1f}/layer)")
        for name, n in by_class[cls].most_common(args.top):
            short = name if len(name) < 108 else name[:105] + "..."
            print(f"      {n:5d}  {short}")

    if graphs:
        print("\n=== per-graph class census (nodes attributed to the graph line they follow) ===")
        by_phase: dict[str, dict] = {}
        passes_seen: dict[str, set] = {}
        for g in graphs:
            ph = g.get("phase", "?")
            acc = by_phase.setdefault(ph, {"graphs": 0, "nodes": 0, "cls": Counter(), "kern": Counter()})
            declared = int(g.get("kernel_nodes", 0) or 0)
            acc["graphs"] += 1
            acc["nodes"] += declared
            lp, mk = layer_passes(g["nodes"], lambda nm: st_resolve(nm, resolved, symtbl))
            g["layer_passes"] = lp
            g["markers"] = mk
            passes_seen.setdefault(ph, set()).add(lp)
            s = sum(c for c, _ in g["nodes"])
            if s and declared and s != declared:
                print(f"  NOTE: a {ph} graph declares {declared} kernel nodes but its block sums to {s}")
            for c, name in g["nodes"]:
                nm, conf = resolve_name(name, resolved, symtbl)
                acc["cls"][classify(nm if nm else name)] += c
                acc["kern"][(nm if nm else name)] += c
        for ph, acc in sorted(by_phase.items(), key=lambda kv: -kv[1]["nodes"]):
            per_graph = acc["nodes"] / max(1, acc["graphs"])
            lp_set = passes_seen.get(ph, {0})
            lp = max(lp_set) if lp_set else 0
            div = lp if lp else 1
            note = (f"covers {lp} layer-pass{'es' if lp != 1 else ''} (measured from KV/MoE markers)"
                    if lp else "NO per-layer marker found -- divisor unknown, per-layer figures withheld")
            if lp and lp != args.layers:
                note += f"  [FLAG SAYS --layers {args.layers}; the graph disagrees, so the graph wins]"
            print(f"\n  {ph}: {acc['graphs']} graphs, {per_graph:.0f} kernel nodes/graph; this graph {note}")
            if not lp:
                print("      (per-class totals only; no honest per-layer divisor available)")
            for cls, c in acc["cls"].most_common():
                per = c / max(1, acc["graphs"])
                line = f"      {cls:12s} {per:5.1f}/graph"
                line += f"  {per / div:5.2f}/layer-pass" if lp else ""
                print(line)
            print("      top kernels: " + ", ".join(
                f"{nm.split('<')[0][:38]}×{c}" for nm, c in acc["kern"].most_common(5)))

        print("\n=== captured graphs (phase from the trace's own marks) ===")
        agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for g in graphs:
            ph = g.get("phase", "?")
            agg[ph][0] += 1
            agg[ph][1] += int(g.get("kernel_nodes", 0))
            agg[ph][2] += int(g.get("distinct_kernels", 0))
        for ph, (c, kn, dk) in agg.items():
            print(f"  {ph:16s} graphs={c} kernel_nodes/graph={kn / max(1, c):.0f} "
                  f"-> per layer={kn / max(1, c) / args.layers:.2f}")
        nodes_total = sum(int(g.get("kernel_nodes", 0)) for g in graphs)
        print(f"  sum(kernel_nodes) over {len(graphs)} graphs = {nodes_total}")
        print(f"  histogram launches (max per name) = {total_launches}")
        if nodes_total and total_launches:
            print(f"  ratio launches/nodes = {total_launches / nodes_total:.2f}. These are different "
                  f"quantities on purpose:\n  the histogram counts every launch the process made "
                  f"(eager warm-up, all buckets), the graph\n  lines count only what got captured. A ratio "
                  f"above 1 is NOT evidence about the decode graph.")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"graphs": graphs,
             "classes": {c: dict(v.most_common()) for c, v in by_class.items()},
             "resolved": {k: {"launches": v[0], "name": v[1], "confidence": v[2], "note": v[3]}
                          for k, v in resolved.items()}}, indent=1))
        print(f"\n  wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
