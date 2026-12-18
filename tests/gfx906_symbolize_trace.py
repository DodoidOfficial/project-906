#!/usr/bin/env python3
"""Gate for tools/gfx906_fence/symbolize_trace.py: the node census must be NAMED, not addressed.

Why this is gated. The whole launch-overhead question turned on a class breakdown, and the breakdown was
unusable the first time because 54% of kernel nodes were address-only -- dense GEMMs are hidden symbols, so a
GLM layer appeared to issue 1.25 GEMMs when the config issues several. A tool that reports a class census
built on guessed names would produce exactly the kind of number that gets quoted into a decision. So the gate
does not check that the script runs; it checks that names come out and that they are the RIGHT names.

Skips (not passes) when the trace or the libraries are absent, because this reads a captured artifact.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "gfx906_fence" / "symbolize_trace.py"
TRACE = Path(os.environ.get("GFX906_TRACE", str(Path.cwd() / "capture_probe" / "traces" / "trace_925988.txt")))
OUT = "/tmp/gfx906_symbolize.json"

fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def main() -> int:
    if not TOOL.exists():
        print(f"SKIP: no {TOOL}")
        return 0
    if not TRACE.exists():
        print(f"SKIP: no captured trace at {TRACE}")
        return 0
    if shutil.which("nm") is None:
        print("SKIP: nm not installed")
        return 0

    # The config must be the one that PRODUCED the trace. The probe regenerates `tiny/config.json` in place
    # whenever the requested dims differ, so a later --real-hidden run silently rewrites the provenance of an
    # older artifact; the fixture is a copy pinned alongside the trace it explains.
    tiny_cfg = REPO / "tests" / "fixtures" / "tiny_config_trace_925988.json"
    if not tiny_cfg.exists():
        tiny_cfg = TRACE.parent.parent / "tiny" / "config.json"
    cmd = [sys.executable, str(TOOL), str(TRACE), "--layers", "4", "--top", "0",
           "--selftest", "--json", OUT]
    if tiny_cfg.exists():
        cmd += ["--config", str(tiny_cfg)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    report = out
    check(r.returncode == 0, f"resolver runs and its self-test passes (rc={r.returncode})")
    if "SELFTEST FAILED" in out:
        check(False, "resolver self-test must not fail: resolution is not identity on known symbols")

    # A resolver that resolves nothing still exits 0. The point of the tool is the named fraction.
    named = [ln for ln in out.splitlines() if "named with confidence" in ln]
    check(bool(named), "report states how many launches are named")
    if named:
        # "named with confidence: N of M launches"
        txt = named[0]
        try:
            n_of = txt.split("named with confidence:")[1].split("launches")[0]
            got, want = (int(x) for x in n_of.split("of"))
        except Exception as exc:                                    # noqa: BLE001
            check(False, f"could not parse the named/total figures: {type(exc).__name__}: {txt!r}")
            got = want = 0
        check(got == want, f"every launch resolves to a name: {got} of {want}")
    check("still unknown: 0" in out, "no launch left unknown in this trace")

    if not Path(OUT).exists():
        print("  (no json written; skipping content checks)")
    else:
        d = json.loads(Path(OUT).read_text())
        cls = d.get("classes", {})
        gemm = " ".join(cls.get("gemm", {}))
        # Tensile/hipBLASLt kernels are named `Cijk_*` and are GEMMs. Before they were resolved they sat in
        # an "unnamed" bucket and the layer looked nearly GEMM-free.
        check("cijk" in gemm.lower() or "gemm" in gemm.lower(),
              "GEMM class actually contains GEMM kernels (Tensile Cijk_* / *gemm*)")
        resolved = d.get("resolved", {})
        confs = {v.get("confidence") for v in resolved.values()}
        check(confs <= {"exact", "inside"},
              f"no address-only node is resolved by a weaker rule than exact/inside: got {sorted(confs)}")
        # A module: handle must come from the trace's own hipModuleGetFunction record, i.e. a real name.
        mods = {k: v for k, v in resolved.items() if k.startswith("module:")}
        check(bool(mods) and all(v.get("name") for v in mods.values()),
              f"all {len(mods)} module-handle nodes carry names from the trace's own records")
        graphs = d.get("graphs", [])
        check(bool(graphs), "graph records survive into the json")
        # The divisor is the number this census exists to get right, and it has now been wrong in BOTH
        # directions: once by trusting `--layers 4` for a drafter graph, and once by trusting ONE KV write as
        # one layer on a graph whose other three layers are KDA and write no KV cache at all. So the two
        # components in this trace must come out differently, from their own markers:
        #   unmarked 276-node graph = the target = 3 KDA + 1 MLA layers = 4 layer-passes
        #   labelled spec_decode    = the MTP drafter = 1 layer
        by_phase: dict[str, set] = {}
        for g in graphs:
            by_phase.setdefault(g.get("phase", "?"), set()).add(g.get("layer_passes"))
        check(by_phase.get("?") == {4},
              f"the unmarked graph is measured at 4 layer-passes (mHC pairs 8/2, cross-checked by 3/3 KDA "
              f"and 1/1 MLA and 1/1 MoE markers): got {by_phase.get('?')}")
        check(by_phase.get("spec_decode") == {1},
              f"the drafter graph stays at 1 layer-pass: got {by_phase.get('spec_decode')}")
        check("agrees" in report,
              "subset markers actively cross-check the mHC divisor rather than sitting unused")
        check("INFERRED, not measured" in report,
              "the drafter's single layer is labelled inferred, because no marker can prove a single-layer "
              "graph is single-layer")
        check("is not one whole target pass" in report,
              "the tool reports the disagreement with --layers instead of obeying the flag")
        # The per-graph kernel block must account for the graph's own declared node count. If attribution
        # slipped by one line, the census would be silently mis-assigned between phases.
        good = sum(1 for g in graphs
                   if int(g.get("kernel_nodes", 0) or 0) == sum(c for c, _ in g.get("nodes", [])))
        check(graphs and good >= max(1, int(0.6 * len(graphs))),
              f"per-graph kernel blocks sum to their declared node counts ({good}/{len(graphs)})")

    # Unit level: the attribution RULE, on synthetic graphs, so both historic failure modes are reproducible
    # without a captured artifact on disk.
    import importlib.util
    spec = importlib.util.spec_from_file_location("symbolize_trace", TOOL)
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)

    def ident(nm: str) -> tuple[str, str]:
        return nm, "exact"

    def graph(names: list[str]) -> list[tuple[int, str]]:
        return [(1, n) for n in names]

    tiny = {"n_layers": 4, "n_kda": 3, "n_mla": 1, "n_moe": 1, "n_draft": 1}
    target = (["_mix_sink"] * 8 + ["_layer_in"] * 8 + ["_pre_mixes"] * 8
              + ["fused_recurrent_gated_delta_rule_fwd"] * 3 + ["_causal_conv1d_update"] * 3
              + ["_mqa_logits_paged_tiled", "_qsa_sparse_paged_gqa_splitk", "concat_and_cache_mla",
                 "moe_align_block_size"])
    n, _mk, nt = st.layer_passes(graph(target), ident, tiny)
    check(n == 4, f"a 3-KDA + 1-MLA target graph resolves to 4 layer-passes, not 1: got {n}")

    # The exact mistake the previous rule made: KV writes are emitted only by sparse-attention layers, so a
    # graph whose other layers are KDA shows ONE write and read as one layer.
    no_mhc = [x for x in target if "_mix_sink" not in x and "_layer_in" not in x and "_pre_mixes" not in x]
    n2, _mk2, nt2 = st.layer_passes(graph(no_mhc), ident, tiny)
    check(n2 == 3 and "LOWER BOUND" in " ".join(nt2),
          f"without mHC the tool reports a LOWER BOUND of 3 KDA layers and says so, rather than reading "
          f"one KV write as one layer: got {n2} / {nt2}")

    bad = ["_mix_sink"] * 8 + ["_layer_in"] * 2
    n3, _mk3, nt3 = st.layer_passes(graph(bad), ident, tiny)
    check(n3 == 0 and "REFUSED" in " ".join(nt3),
          f"disagreeing mHC markers refuse a divisor instead of averaging into a guess: got {n3}")

    n4, _mk4, nt4 = st.layer_passes(graph(["gemm_kernel", "memcpy"]), ident, tiny)
    check(n4 == 0 and nt4, "a graph with no per-layer marker reports no divisor and says why")

    drafter = ["fused_recurrent_x", "concat_and_cache_mla", "moe_align_block_size"]
    n5, _mk5, nt5 = st.layer_passes(graph(drafter), ident, tiny)
    check(n5 == 1 and "INFERRED" in " ".join(nt5),
          f"a singleton drafter graph is labelled INFERRED from num_nextn_predict_layers, never measured: "
          f"got {n5}")

    if tiny_cfg.exists():
        s = st.model_shape(tiny_cfg)
        check(s == tiny, f"tiny config parses into the per-step multipliers: {s}")
    real_cfg = Path(os.environ.get("GFX906_MODEL", "/llm/vllm/GLM-5.3-Flash-W4A16-MTP")) / "config.json"
    if real_cfg.exists():
        s = st.model_shape(real_cfg)
        check(s == {"n_layers": 45, "n_kda": 34, "n_mla": 11, "n_moe": 42, "n_draft": 1},
              f"served checkpoint gives the multipliers the bill multiplies by (45 layers = 34 KDA + 11 MLA, "
              f"42 MoE, 1 drafter): got {s}")
    else:
        print("  NOTE  served checkpoint config is not on this box, so the per-step multipliers went "
              "unchecked here")

    print()
    if fails:
        # The runner classifies a SCRIPT gate by its verdict line. "FAIL (n)" is not in its vocabulary,
        # and neither is my old "PASS: ..." -- so this gate sat at NOT MEASURED through two full sweeps
        # while the summary line ("3 not-measured/excluded", with 2 real exclusions) looked innocent.
        print(f"GATE: FAIL ({len(fails)} checks)")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE: PASS - node census named, confidence-checked, attributed to the declaring graph")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
