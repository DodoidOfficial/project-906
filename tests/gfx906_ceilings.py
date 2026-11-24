"""Offline gate for tools/gfx906_fence/ceilings.py -- CPU only, no GPU, no window.

Why this is a test and not a comment: the last long-context plan here was built on
an arithmetic model that was wrong in kind (45 dense-attention layers where the
checkpoint has 12 MLA and 34 linear-attention layers, and FLOPs pricing on a
memory-bound decode), and nothing failed when it was written. These assertions pin
the structure that the model depends on -- layer kinds, the expert-activation
fraction, the calibration against the measured pool footprint, and the two
conclusions that actually drive work order -- so that changing a config assumption
fails here rather than surfacing as another wrong plan.

Run:  python3 -m pytest tests/gfx906_ceilings.py -q --noconftest
"""
from __future__ import annotations

import math
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools", "gfx906_fence"))

import ceilings as C  # noqa: E402

CKPT = os.environ.get("GLM53_CKPT", C.CKPT)
HAS_CKPT = os.path.exists(os.path.join(CKPT, "model.safetensors.index.json"))

needs_ckpt = pytest.mark.skipif(
    not HAS_CKPT, reason=f"checkpoint not present at {CKPT}")


@pytest.fixture(scope="module")
def model():
    return C.model_for(CKPT)


# ---------------------------------------------------------------- structure
@needs_ckpt
def test_layer_kinds_are_the_hybrid_split_we_think_they_are(model):
    """The whole long-context story rests on these counts. If a future checkpoint
    moves MLA/indexer layers around, the ceilings model must be re-read, not
    silently re-run."""
    L = model["layers"]
    assert L["MLA"] == 12, "MLA layers are the only context-proportional reads"
    assert L["IDX"] == L["MLA"], "every MLA layer carries its own indexer"
    assert L["KDA"] == 34, "linear-attention layers are context-independent"
    assert L["MLA"] + L["KDA"] == L["total"] == 46
    assert L["MOE"] + L["DMLP"] == L["total"]


@needs_ckpt
def test_most_of_the_file_is_never_touched_per_token(model):
    e = model["experts"]
    assert e["n"] == 288 and e["topk"] == 8
    assert 0.85 < e["share_of_ckpt"] < 0.95, "experts dominate the file"
    # 8/288 of a 90%-of-file component is why the per-token floor is 22 GiB and not
    # 178 GiB. If this ever stops being true, MoE becomes a bandwidth story again.
    assert e["topk"] / e["n"] < 0.03


@needs_ckpt
def test_weight_traffic_cross_checks_the_independent_byte_floor(model):
    """FINDINGS-decode-is-not-bandwidth-bound.md derived 21.28 GiB/step across the
    box by a different route. Two independent derivations agreeing is the reason
    the rest of the model gets believed; 2x disagreement must fail loudly."""
    all8 = model["weights_per_token_GiB_gpu"] * 8
    assert 19.0 < all8 < 25.0, f"got {all8:.2f} GiB/token across 8 GPUs"
    assert abs(all8 - 21.28) / 21.28 < 0.10


@needs_ckpt
def test_pool_model_calibrates_to_measured_footprint(model):
    """Model 18.0 KB per context token per GPU vs 15.4 KB measured from a real
    boot. A ratio far from 1 means the replication assumption (paged MLA cache is
    replicated across TP ranks, so cache reads do NOT divide by tp) is wrong, and
    every capacity verdict downstream would be wrong with it."""
    assert 0.8 < model["pool_calibration"] < 1.3


# ---------------------------------------------------------------- verdicts
@needs_ckpt
def test_short_context_is_not_a_bandwidth_problem(model):
    """The step is ~4.6x its floor at short context. If the floor ever rose to
    meet the step, the byte work would become the priority and this assertion
    should fail to say so."""
    r = model["rows"][0]
    assert r["weights_ms"] < 6.0
    assert model["measured_step_ms"] / r["dense_floor_ms"] > 3.0


@needs_ckpt
def test_dense_is_cheaper_than_sparse_as_built_at_every_context(model):
    """The finding that reorders the work: only 12 of 46 modules read
    context-proportional KV, while all 12 indexers must score all of it. If a
    future kernel or config changes this, sparse stops being a deprioritisation
    and this test must fail."""
    assert all(r["sparse_as_built_ms"] >= r["dense_as_built_ms"]
               for r in model["rows"]), "sparse beat dense -- re-read the plan"


@needs_ckpt
def test_sparse_only_pays_if_the_indexer_kernel_is_fixed(model):
    """The other half of the same fact: with the indexer at its byte floor, sparse
    is ~2.3x cheaper at 1M. So the gate on sparse work is indexer kernel quality,
    not the OOM fix. Both numbers come from the same measured anchors."""
    last = model["rows"][-1]
    assert last["index_fp16_ms"] > 8 * last["index_bytefloor_ms"]
    assert last["sparse_tuned_ms"] < 0.5 * last["dense_as_built_ms"]


@needs_ckpt
def test_capacity_verdict_is_storage_bound_at_a_million(model):
    """1M needs 15.4 GiB/GPU of pool against ~5.5 GiB of free room, and fp8 latent
    gets it to ~10.3 GiB -- still short. This is why 'just raise gmu' is not a plan
    and why fp8 storage is a capacity purchase rather than a speed one."""
    last = model["rows"][-1]
    room = model["free_kv_GiB_gpu"]
    assert last["pool_GiB_gpu"] > 2.5 * room
    assert last["pool_fp8_GiB_gpu"] > room, "fp8 alone must NOT be claimed to fit 1M"
    assert 0.5 < model["fp8_pool_fraction"] < 0.8


@needs_ckpt
def test_the_old_flop_model_is_not_reproduced(model):
    """The retired model in FINDINGS-context-capacity-vs-allreduce.md put dense
    attention at 77.3 ms/token at 131k and 'equal to the whole step' by ~110-130k.
    Both readings are an order of magnitude out. This assertion exists so that if
    someone re-derives a number like that, the model here disagrees on the record."""
    r = next(x for x in model["rows"] if x["ctx"] == 131072)
    assert r["dense_read_ms"] < 10.0, "dense KV read at 131k is milliseconds"
    assert r["dense_meas_ms"] < 20.0, "even the measured slope is not 77 ms"


# ---------------------------------------------------------------- plumbing
@needs_ckpt
def test_json_dump_is_valid_and_carries_the_rows(model, tmp_path):
    import json
    import subprocess
    out = subprocess.run(
        [sys.executable, os.path.join(REPO, "tools", "gfx906_fence", "ceilings.py"),
         "--json"], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-500:]
    tail = out.stdout[out.stdout.index("{"):]
    d = json.loads(tail)
    assert len(d["rows"]) == len(model["rows"])
    assert {"dense_as_built_ms", "sparse_tuned_ms", "pool_fp8_GiB_gpu"} <= set(
        d["rows"][-1])


def test_missing_checkpoint_is_a_clean_error(tmp_path):
    """A ceiling run against a directory that is not the checkpoint must say so,
    not divide by a missing config."""
    import subprocess
    out = subprocess.run(
        [sys.executable, os.path.join(REPO, "tools", "gfx906_fence", "ceilings.py"),
         "--ckpt", str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 2
    assert "no checkpoint" in out.stderr
