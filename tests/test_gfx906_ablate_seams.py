# SPDX-License-Identifier: Apache-2.0
"""Tests for the marginal-cost ablation seams (vllm/gfx906_ablate.py).

CPU-only, no device, no distributed init. Two jobs:

1. The mask is parsed from the environment at import and each arm switches
   exactly its own seam -- an arm that silently does nothing would produce a
   delta of ~0 and be read as "that subsystem is free".
2. Every arm in `ARMS` still has a call site in the tree. That is the failure
   mode that matters over here: seams get moved or renamed during refactors, a
   seamless arm measures the baseline, and the resulting table looks like the
   whole step is free.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import vllm.gfx906_ablate as ablate

REPO = Path(__file__).resolve().parents[1]

#: arm -> (file, marker) that must exist for the arm to be real.
SEAM_SITES: dict[str, tuple[str, str]] = {
    # Added 2026-11-28: the no_rccl seam landed on 2026-11-26 and this table was not updated, so the
    # gate had been red for two days -- and a permanently red gate is the kind that teaches people to
    # skim the summary line. Note the marker form: this seam is consumed through the communicator's own
    # _gfx906_arm_on() wrapper, not _ablate.on(), which is why a generic sweep would not have found it.
    "no_rccl": (
        "vllm/distributed/device_communicators/cuda_communicator.py",
        '_gfx906_arm_on("no_rccl")',
    ),
    "moe_kernels": (
        "vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py",
        '_ablate.on("moe_kernels")',
    ),
    "moe": ("vllm/models/glm5next/common/model.py", '_ablate.on("moe")'),
    "mlp": ("vllm/models/glm5next/common/model.py", '_ablate.on("mlp")'),
    "attn_mla": (
        "vllm/models/glm5next/common/attention.py",
        '_ablate.on("attn_mla")',
    ),
    "attn_kda": ("vllm/models/glm5next/common/kda.py", '_ablate.on("attn_kda")'),
    "attn_sparse_decode": (
        "vllm/v1/attention/backends/mla/gfx906_mla_sparse.py",
        '_ablate.on("attn_sparse_decode")'),
    "draft": ("vllm/models/glm5next/common/mtp.py", '_ablate.on("draft")'),
    "lmhead": (
        "vllm/model_executor/layers/logits_processor.py",
        '_ablate.on("lmhead")',
    ),
    "ar": (
        "vllm/distributed/communication_op.py",
        '_ablate_on("ar")',
    ),
    "mhc": ("vllm/models/glm5next/common/model.py", '_ablate.on("mhc")'),
    # Sub-region seams live inside the reference kernel, which is the code path the
    # gfx906 fallback actually executes (layers/mhc.py::forward_native -> mhc_pre_torch).
    "mhc_pre_gemm": (
        "vllm/model_executor/kernels/mhc/torch.py",
        '_ablate.on("mhc_pre_gemm")',
    ),
    "mhc_mixes": (
        "vllm/model_executor/kernels/mhc/torch.py",
        '_ablate.on("mhc_mixes")',
    ),
    "mhc_layer_in": (
        "vllm/model_executor/kernels/mhc/torch.py",
        '_ablate.on("mhc_layer_in")',
    ),
    "mhc_post": (
        "vllm/model_executor/kernels/mhc/torch.py",
        '_ablate.on("mhc_post")',
    ),
    "mhc_sinkhorn": (
        "vllm/models/glm5next/common/model.py",
        '_ablate.on("mhc_sinkhorn")',
    ),
}


def _run_with_env(code: str, env_extra: dict[str, str] | None):
    env = dict(os.environ)
    env.pop("VLLM_GFX906_ABLATE", None)
    env.update(env_extra or {})
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    # Importing vllm can print to stdout; the probe's own line is the last one.
    return out.stdout.strip().splitlines()[-1]


def test_default_off_in_a_fresh_process():
    """Unset env => no seam active, so a production boot is untouched."""
    code = (
        "import vllm.gfx906_ablate as a;"
        "print(len(a.MASK), a.active(), a.on('moe'), a.on('ar'))"
    )
    assert _run_with_env(code, None) == "0 False False False"


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("moe", {"moe"}),
        ("moe_kernels", {"moe_kernels"}),
        (" attn_kda , lmhead ", {"attn_kda", "lmhead"}),
        ("ar;draft", {"ar", "draft"}),
        ("moe,moe", {"moe"}),
    ],
)
def test_mask_parsing(spec: str, expected: set[str]):
    code = (
        "import vllm.gfx906_ablate as a;"
        "print(sorted(a.MASK), "
        + ", ".join(f"a.on({n!r})" for n in ablate.ARMS)
        + ")"
    )
    out = _run_with_env(code, {"VLLM_GFX906_ABLATE": spec})
    # printed looks like: "['moe'] True False False False False False False False"
    listed, rest = out.split("]", 1)
    assert eval(listed + "]") == sorted(expected)  # noqa: S307 - test-local
    flags = [f.strip() for f in rest.split()]
    assert flags == [str(n in expected) for n in ablate.ARMS], (
        f"spec={spec!r}: arm switched the wrong seam"
    )


def test_unknown_arm_is_reported_and_not_active():
    code = (
        "import vllm.gfx906_ablate as a;"
        "print(a.unknown(), a.on('typo_arm'), a.active())"
    )
    out = _run_with_env(code, {"VLLM_GFX906_ABLATE": "typo_arm,moe"})
    assert out == "['typo_arm'] False True"


def test_unknown_arm_banner_separates_live_from_typo():
    saved_mask, saved_raw = ablate.MASK, ablate._RAW
    try:
        ablate.MASK = frozenset({"moe", "bogus"})
        ablate._RAW = "moe,bogus"
        line = ablate.banner()
        assert "ACTIVE ARMS ['moe']" in line, line
        assert "UNKNOWN ARMS IGNORED: ['bogus']" in line, line
        # A typo-only setting must not claim an active arm.
        ablate.MASK = frozenset({"bogus"})
        assert "no known arm active" in ablate.banner()
    finally:
        ablate.MASK, ablate._RAW = saved_mask, saved_raw


@pytest.mark.parametrize("arm", ablate.ARMS)
def test_every_arm_still_has_a_call_site(arm: str):
    """An arm whose seam was refactored away measures the baseline: 0 delta,
    and the table then claims the subsystem costs nothing."""
    path, marker = SEAM_SITES[arm]
    src = (REPO / path).read_text()
    assert marker in src, f"seam for arm {arm!r} vanished from {path}"
    assert "gfx906_ablate" in src, f"{path} no longer imports the ablate helper"


@pytest.mark.parametrize(
    "arm,scope_marker,launch_marker",
    [
        # The routed-expert seam has to fire BEFORE any routing/GEMM launch, or
        # an "ablated" arm still pays for the kernels it claims to delete.
        # Scoped to the enclosing function: the align helper is *defined* above
        # apply(), so a whole-file line search would find the definition.
        (
            "moe_kernels",
            "    def apply(",
            "_moe_align_block_size_fused_m1(",
        ),
        (
            "ar",
            "def tensor_model_parallel_all_reduce(",
            "get_tp_group().all_reduce(",
        ),
        # Same trap for the new seams: a pre-GEMM guard placed after the matmul would
        # report "the GEMM costs ~0 ms" while still launching it every step.
        (
            "mhc_pre_gemm",
            "def mhc_pre_torch(",
            "gfx906_mhc.pre_mixes(x, fn_flat)",
        ),
        (
            "mhc_post",
            "def mhc_post_torch(",
            "torch.einsum(",
        ),
    ],
)
def test_seam_precedes_the_work_it_replaces(arm, scope_marker, launch_marker):
    path = SEAM_SITES[arm][0]
    src = (REPO / path).read_text().splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith(scope_marker))
    body = src[start:]
    seam = next(i for i, l in enumerate(body) if SEAM_SITES[arm][1] in l)
    work = next(i for i, l in enumerate(body) if launch_marker in l)
    assert seam < work, (
        f"{path}:{start}: seam at +{seam} sits after the work at +{work}"
    )


def test_arms_tuple_and_site_table_agree():
    assert set(SEAM_SITES) == set(ablate.ARMS), (
        "add the new arm to both vllm/gfx906_ablate.ARMS and SEAM_SITES"
    )


def test_mhc_zero_out_matches_the_reference_kernel_contract():
    """The mhc arm must hand back exactly the shapes/dtypes the reference kernel
    returns, or an 'ablated' boot dies during capture instead of measuring --
    and a wrong-but-valid shape would silently change the step's shape."""
    import types

    import torch

    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer

    fake = types.SimpleNamespace(mhc_num_residual_streams=4)
    zero = Glm5NextDecoderLayer._mhc_zero_out

    # hc_pre: x is the expanded multi-stream state (T, n, hidden).
    x3 = torch.zeros(3, 4, 64, dtype=torch.float16)
    res, post, comb, layer_in = zero(fake, x3)
    assert tuple(post.shape) == (3, 4) and post.dtype == torch.float32
    assert tuple(comb.shape) == (3, 4, 4) and comb.dtype == torch.float32
    assert tuple(layer_in.shape) == (3, 64), "layer_input must drop the stream dim"
    assert layer_in.dtype == torch.float16, "layer_input stays in the act dtype"
    assert tuple(res.shape) == (3, 4, 64)

    # hc_fused_post_pre: x is the previous block's (T, hidden) output and the
    # (T, n, hidden) state arrives separately as `residual`.
    x2 = torch.zeros(3, 64, dtype=torch.float16)
    res2, post2, comb2, layer2 = zero(fake, x2, x3)
    assert tuple(res2.shape) == (3, 4, 64) and tuple(layer2.shape) == (3, 64)
    assert res2.data_ptr() != x3.data_ptr(), (
        "ablated residual aliased a graph-static buffer; the caller's in-place "
        "residual update would scribble on the producer"
    )


def test_mhc_sinkhorn_and_iters_are_decided_before_capture():
    """Both knobs must be read at __init__ time: capture freezes what runs, so a
    seam applied per-forward would report a delta the graph never paid."""
    src = (REPO / "vllm/models/glm5next/common/model.py").read_text().splitlines()

    def _line(sub: str) -> int:
        hits = [i for i, l in enumerate(src) if sub in l]
        assert hits, f"marker not found in model.py: {sub!r}"
        return hits[0]

    cls = _line("class Glm5NextDecoderLayer(")
    assigned = _line("self.mhc_sinkhorn_iterations = config.hc_sinkhorn_iters")
    iters = _line('os.environ.get("VLLM_GFX906_HC_ITERS"')
    loop = _line('_ablate.on("mhc_sinkhorn")')
    fwd = _line("    def hc_pre(")
    assert cls < assigned < iters < loop < fwd, (
        f"Sinkhorn overrides must sit next to the config assignment inside "
        f"__init__ and before any forward; got class={cls} assigned={assigned} "
        f"iters={iters} loop={loop} hc_pre={fwd}"
    )


def test_ar_seam_replaces_the_collective_with_a_clone(monkeypatch):
    """`ar` must not alias its input: the caller adds bias IN PLACE into the
    returned tensor, which under graph capture is a producer's static buffer."""
    import torch

    import vllm.distributed.communication_op as comm

    calls: list[int] = []

    class _FakeGroup:
        def all_reduce(self, t):
            calls.append(1)
            return t * 8  # distinguishable, so the test can see it ran

    monkeypatch.setattr(comm, "get_tp_group", lambda: _FakeGroup())
    saved = ablate.MASK
    try:
        x = torch.ones(4, 8)

        ablate.MASK = frozenset()
        out = comm.tensor_model_parallel_all_reduce(x)
        assert calls == [1], "collective skipped with no arm set"
        assert torch.equal(out, torch.full((4, 8), 8.0))

        ablate.MASK = frozenset({"ar"})
        out = comm.tensor_model_parallel_all_reduce(x)
        assert calls == [1], "collective still ran while the ar arm is active"
        assert torch.equal(out, x)
        assert out.data_ptr() != x.data_ptr(), "ar seam aliased instead of cloning"
        out += 1.0  # the caller's in-place bias add
        assert torch.equal(x, torch.ones(4, 8)), "in-place bias wrote through"
    finally:
        ablate.MASK = saved


def test_hc_iters_live_override(tmp_path, monkeypatch):
    """One-boot iteration sweep: the file seam, and the guarantees it must keep.

    Exists so a refactor cannot turn this into a silent no-op. If hc_iters_live
    stopped working, a sweep would score the SAME configuration four times and the
    resulting table would look like "iteration count does not matter" -- a wrong
    answer that is indistinguishable from a surprising one.
    """
    from vllm import gfx906_ablate as A

    ctrl = tmp_path / "iters"
    monkeypatch.delenv("VLLM_GFX906_HC_ITERS_FILE", raising=False)
    assert A.hc_iters_live() is None, "unset env must not touch numerics"

    monkeypatch.setenv("VLLM_GFX906_HC_ITERS_FILE", str(ctrl))
    A._HC_LIVE.update(path=None, checked=0.0, value=None, seen=set())

    ctrl.write_text("8\n")
    assert A.hc_iters_live(ttl=0.0) == 8

    ctrl.write_text("4\n")
    assert A.hc_iters_live(ttl=5.0) == 8, "ttl must suppress re-reading the file"
    assert A.hc_iters_live(ttl=0.0) == 4, "ttl=0 must see the new value"

    # A half-written or bogus control file must NOT change numerics: None means
    # "caller keeps its own value", never a stale or guessed integer.
    ctrl.write_text("eight\n")
    assert A.hc_iters_live(ttl=0.0) is None
    ctrl.unlink()
    assert A.hc_iters_live(ttl=0.0) is None, "missing file must not change numerics"

    # The banner has to say the override is armed, and go quiet when it is not:
    # an arm nobody can see in the log is an arm that has to be believed on faith.
    monkeypatch.setenv("VLLM_GFX906_HC_ITERS_FILE", str(ctrl))
    assert "LIVE HC_ITERS" in A.banner()
    monkeypatch.delenv("VLLM_GFX906_HC_ITERS_FILE")
    assert "LIVE HC_ITERS" not in A.banner()


def test_hc_iters_live_is_consulted_in_hc_pre_forward():
    """The override must be read in the FORWARD, not in __init__.

    Reading it at init is what VLLM_GFX906_HC_ITERS already does, and it is why
    every configuration used to cost a separate ~10 minute weight load.
    """
    root = Path(__file__).resolve().parents[1]
    src = (root / "vllm" / "models" / "glm5next" / "common" / "model.py").read_text()
    body = src.split("def hc_pre(", 1)[1].split("def hc_post(", 1)[0]
    assert "hc_iters_live()" in body, "hc_pre must consult the live override"
    assert "sinkhorn_repeat=self.mhc_sinkhorn_iterations" in body
