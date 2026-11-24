"""Gate for the sparse-MLA CUDA-graph capability declaration (VLLM_GFX906_SPARSE_CG).

The class attribute is computed at import time from the environment, so each case
runs in a subprocess with its own env -- same shape as the arm-env proofs the
windows use. What is being pinned is a *promise*: NEVER is what every historical
window ran with (decode eager, zero FULL graphs), and UNIFORM_BATCH is the claim
that lets decode be captured at all -- the claim MTP's fused draft loop also
depends on (spec_decode/target_dependent_ar/speculator.py:99-102 gives drafts
FULL_DECODE_ONLY only if the target's decode_mode() is FULL).
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = (
    "from vllm.v1.attention.backends.mla.gfx906_mla_sparse import "
    "Gfx906MLASparseMetadataBuilder as B;"
    "print(B._cudagraph_support.name)"
)


def declared(**env):
    e = dict(os.environ)
    e.update(env)
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True,
                         text=True, env=e, cwd=REPO, timeout=600)
    assert out.returncode == 0, out.stderr[-800:]
    return out.stdout.strip().splitlines()[-1]


def test_default_is_never_what_every_window_ran_on():
    """If this flips, every historical sparse comparison is silently invalidated."""
    assert declared(VLLM_GFX906_SPARSE_CG="0") == "NEVER"


def test_flag_declares_uniform_batch_like_the_aiter_sibling():
    assert declared(VLLM_GFX906_SPARSE_CG="1") == "UNIFORM_BATCH"


def test_guards_exist_on_both_host_sync_sites():
    """The declaration's risk was a host sync landing inside a capture. Both known
    sites must go through the guard so that case raises instead of wedging a worker
    at 100% busy / 0% memory, which is what an unguarded hang looks like here."""
    p = os.path.join(REPO, "vllm", "models", "glm5next", "amd", "sparse_indexer.py")
    src = open(p).read()
    assert src.count("_reject_host_sync_under_capture(") >= 3   # def + 2 call sites
    assert "is_current_stream_capturing" in src
    assert "VLLM_GFX906_SPARSE_CG=0" in src, "the error must name the escape hatch"


def test_declaration_names_where_the_downgrade_happens():
    """Documentation-as-test: the comment is the only place a future reader learns
    that NEVER is not a neutral default. If someone trims it, fail loudly."""
    p = os.path.join(REPO, "vllm", "v1", "attention", "backends", "mla",
                     "gfx906_mla_sparse.py")
    src = open(p).read()
    for needle in ("AttentionCGSupport.NEVER", "compilation.py", "speculator.py",
                   "UNIFORM_BATCH"):
        assert needle in src, needle
