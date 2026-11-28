# SPDX-License-Identifier: Apache-2.0
"""Gates for gfx906 sparse MLA + MTP fused draft decode.

`VLLM_GFX906_SPARSE_FUSED_DRAFT=1` lets the MTP speculator capture
`_generate_fused_drafts` (the whole draft loop in one CUDA graph) instead of
one graph per draft step with host-side metadata rebuilds in between. It does
that by declaring `supports_draft_decode_metadata_update`, whose contract is:
the update runs **once at capture** and must leave the metadata pointing at
persistent tensors whose contents the graph keeps correct.

Our implementation is a no-op, which is only sound while a specific set of
properties holds. These tests pin all of them, because the failure mode of
each is a *silently wrong decode* (wrong rows gathered, plausible output), not
a crash -- the failure class this port has been burned by repeatedly.

See docs/gfx906/plan-sparse-mla-mtp-metadata.md.
"""

import ast
import inspect
import re
import textwrap
import types
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.attention.sparse_mla_attention as sparse_mla
from vllm import envs
from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
    Gfx906MLASparseImpl,
    Gfx906MLASparseMetadataBuilder,
)

FLAG = "VLLM_GFX906_SPARSE_FUSED_DRAFT"


def _make_builder(monkeypatch, *, dcp_world_size: int = 1):
    """Construct the builder without a distributed init or a real checkpoint.

    Same shape as tests/distributed/test_dcp_direct_a2a_lse_reduce.py: skip the
    generic base __init__, stub the DCP group and MLA dims, keep every field the
    sparse builder's own __init__ actually reads as a real int.
    """
    monkeypatch.setattr(
        sparse_mla.AttentionMetadataBuilder, "__init__", lambda *a, **k: None
    )
    monkeypatch.setattr(
        sparse_mla,
        "get_dcp_group",
        lambda: MagicMock(world_size=dcp_world_size),
    )
    monkeypatch.setattr(
        sparse_mla,
        "get_mla_dims",
        lambda _: MagicMock(kv_lora_rank=8, qk_rope_head_dim=4),
    )

    hf = types.SimpleNamespace(index_topk=8)
    config = MagicMock()
    config.model_config.dtype = torch.float16
    config.model_config.max_model_len = 64
    config.model_config.hf_config = hf
    config.model_config.hf_text_config = hf
    config.scheduler_config.max_num_batched_tokens = 64
    config.scheduler_config.max_num_seqs = 2
    config.cache_config.block_size = 4
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = dcp_world_size
    config.parallel_config.cp_kv_cache_interleave_size = 1
    if dcp_world_size > 1:
        # The builder asserts isinstance(layer.dcp_manager, MLADCPManager) when
        # DCP is on; a bare instance is enough because init_kv_gather is stubbed.
        mgr = object.__new__(sparse_mla.MLADCPManager)
        mgr.init_kv_gather = MagicMock()
        layer = MagicMock(prefill_backend=None, dcp_manager=mgr)
    else:
        layer = MagicMock(prefill_backend=None)
    config.compilation_config.static_forward_context = {"layer": layer}
    return Gfx906MLASparseMetadataBuilder(
        MagicMock(), ["layer"], config, torch.device("cpu")
    )


def _metadata(num_prefills: int):
    from vllm.v1.attention.backends.mla.gfx906_mla_sparse import (
        SparseMLACommonMetadata,
    )

    dev = torch.device("cpu")
    return SparseMLACommonMetadata(
        num_actual_tokens=1,
        num_reqs=1,
        max_query_len=1,
        max_seq_len=8,
        slot_mapping=torch.zeros(1, dtype=torch.int64, device=dev),
        query_start_loc=torch.zeros(2, dtype=torch.int32, device=dev),
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=dev),
        req_id_per_token=torch.zeros(1, dtype=torch.int32, device=dev),
        seq_lens=torch.zeros(1, dtype=torch.int32, device=dev),
        block_size=128,
        topk_tokens=2048,
        num_decodes=1,
        num_prefills=num_prefills,
        num_decode_tokens=1,
    )


def test_flag_default_is_on_and_the_seam_still_reverses_it(monkeypatch):
    """This flag EARNED its default, and this test used to assert the opposite.

    It ships ON after the sparse-MLA + MTP promotion (32k served pass, sparse decode
    with captured graphs and the fused draft loop, 147.91 -> 41.67 ms TPOT), so
    "off by default" had been false for a while and the assertion had been red for just
    as long -- invisible because `pytest tests/gfx906_*.py` aborts with an
    INTERNALERROR on the script-style gates in this directory and reports nothing at
    all.

    What still needs guarding is not the default but the REVERSIBILITY: an arm must be
    able to set the flag back to 0 and get the old behaviour, because that is what
    makes the promotion re-testable. Asserting the default alone would let the flag
    become load-bearing and unmeasurable at the same time.
    """
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_GFX906_SPARSE_FUSED_DRAFT is True, \
        f"{FLAG} ships on; changing that is a promotion decision, not a test edit"
    assert _make_builder(monkeypatch).supports_draft_decode_metadata_update is True
    monkeypatch.setenv(FLAG, "0")
    assert envs.VLLM_GFX906_SPARSE_FUSED_DRAFT is False
    assert _make_builder(monkeypatch).supports_draft_decode_metadata_update is False, \
        "the ablation seam must still be able to turn the promoted path off"


def test_flag_follows_env_and_guards_dcp(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert envs.VLLM_GFX906_SPARSE_FUSED_DRAFT is True
    assert _make_builder(monkeypatch).supports_draft_decode_metadata_update is True

    # DCP local seq lens are not advanced between draft steps, so the flag must
    # stay off there (same guard as triton_mla / flash_attn).
    assert (
        _make_builder(monkeypatch, dcp_world_size=2).supports_draft_decode_metadata_update
        is False
    )


def test_update_is_a_noop_for_decode_and_loud_for_prefill(monkeypatch):
    """The update must never raise on a decode batch (it may run inside graph
    capture) and must never silently accept prefill rows, whose metadata is
    built with host syncs and cannot be refreshed capture-safely."""
    monkeypatch.setenv(FLAG, "1")
    builder = _make_builder(monkeypatch)

    md = _metadata(num_prefills=0)
    seq_lens_before = md.seq_lens
    block_table_before = md.block_table
    assert builder.update_draft_decode_metadata(md) is None
    # No-op means the same persistent tensors, not refreshed copies: the graph
    # aliases these exact buffers.
    assert md.seq_lens is seq_lens_before
    assert md.block_table is block_table_before

    with pytest.raises(NotImplementedError, match="prefill"):
        builder.update_draft_decode_metadata(_metadata(num_prefills=1))


def test_update_does_not_touch_the_host(monkeypatch):
    """Capture-safe: nothing in the update converts a device value to a Python
    one. Read the AST, not the text -- comments and docstrings legitimately talk
    about `.item()` without calling it."""
    monkeypatch.setenv(FLAG, "1")
    fn = Gfx906MLASparseMetadataBuilder.update_draft_decode_metadata
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    banned_attrs = {"item", "cpu", "tolist", "numpy"}
    banned_builtins = {"int", "float", "bool", "max", "min"}
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in banned_attrs:
            offenders.append(f.attr)
        elif isinstance(f, ast.Name) and f.id in banned_builtins:
            offenders.append(f.id)
    assert not offenders, f"update_draft_decode_metadata is not capture-safe: {offenders}"


def test_decode_path_reads_no_host_values():
    """The load-bearing invariant behind the no-op.

    If a `.item()` / `.cpu()` / `.tolist()` ever appears in the sparse decode
    forward, the metadata no longer refreshes itself inside the captured draft
    graph and the fused path would attend to a stale sequence length -- wrong
    output, no error. Prefill is allowed to sync (it runs outside the draft
    graph), so only the decode entry points are checked.
    """
    banned = re.compile(r"\.item\(\)|\.cpu\(\)|\.tolist\(\)")
    for name in ("forward_mha", "forward_mqa"):
        fn = getattr(Gfx906MLASparseImpl, name)
        src = inspect.getsource(fn)
        hits = [ln.strip() for ln in src.splitlines() if banned.search(ln)]
        hits = [h for h in hits if not h.startswith("#")]
        assert not hits, f"Gfx906MLASparseImpl.{name} syncs to host: {hits}"


def test_base_class_would_not_have_supported_this():
    """Guard against a rebase quietly deleting our override: the upstream base
    still declares the capability unsupported and has no update method."""
    base = sparse_mla.SparseMLACommonMetadataBuilder
    assert base.supports_draft_decode_metadata_update is False
    assert "update_draft_decode_metadata" not in vars(base)
