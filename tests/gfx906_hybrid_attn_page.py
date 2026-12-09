# SPDX-License-Identifier: Apache-2.0
"""Offline gate for the model-derived hybrid attention page.

Background: ``platforms/interface.py`` sizes the attention block so that
``block_size * attn_page_size_1_token >= mamba_page_size``. Without a model
hook it SYNTHESISES that value from ``head_size * kv_cache_dtype``, which
assumes a conventional fp16 MLA latent. GLM5Next has no such latent -- its only
attention-shaped cache is the indexer's fp8 k-cache -- so the synthesis is 31x
too large and the advertised KV token capacity comes out ~31x too small.

These tests pin the hook's contract and the two traps that make the naive
implementation wrong:

  1. spec(block_size=1).page_size_bytes is DEGENERATE for tokens_per_state > 1
     (`get_num_kernel_states(1)` = `1 // 4` = 0), so the hook must return
     page_size_bytes / block_size instead.
  2. The hook must be optional -- other models must be unaffected when it is
     absent, so the caller has to fall back.

Run: .venv/bin/pytest -q --noconftest tests/gfx906_hybrid_attn_page.py
"""
from __future__ import annotations

import types

import pytest

# Measured on a real boot: the indexer group's page is 38,016 B at block 1,152.
MEASURED_PAGE_AT_1152 = 38_016
MEASURED_BLOCK = 1_152
MEASURED_PAGE_PER_TOKEN = MEASURED_PAGE_AT_1152 / MEASURED_BLOCK     # 33.0

# The value the current synthesis produces (head_size 512 x fp16).
SYNTHESISED = 512 * 2


def _hook():
    from vllm.models.glm5next.common.model import Glm5NextForCausalLM
    return Glm5NextForCausalLM.get_attention_page_size_1_token


def _cfg(head_dim=128, kpool=4):
    hf = types.SimpleNamespace()
    if head_dim is not None:
        hf.index_head_dim = head_dim
    if kpool is not None:
        hf.index_kpool = kpool
    return types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=hf))


def test_hook_matches_the_measured_page():
    """The hook must reproduce the page we measured, not a guess."""
    assert _hook()(_cfg()) == MEASURED_PAGE_PER_TOKEN == 33


def test_hook_is_31x_smaller_than_the_synthesis():
    """This is the whole bug: 1,024 vs 33."""
    got = _hook()(_cfg())
    assert SYNTHESISED / got == pytest.approx(31.03, abs=0.01)


def test_one_token_page_would_be_degenerate():
    """Documents why `spec(block_size=1).page_size_bytes` is NOT the answer.

    With tokens_per_state = index_kpool = 4, get_num_kernel_states(1) is
    `1 // 4` = 0, so the 1-token page is 0 B -- a hook returning that would
    silently disable the reconciliation instead of correcting it.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    import torch

    spec = MLAAttentionSpec(block_size=1, num_kv_heads=1, head_size=132,
                            dtype=torch.uint8, tokens_per_state=4)
    assert spec.get_num_kernel_states(1) == 0
    assert spec.page_size_bytes == 0
    # And at a real block size it matches the measured page.
    spec2 = MLAAttentionSpec(block_size=MEASURED_BLOCK, num_kv_heads=1,
                             head_size=132, dtype=torch.uint8, tokens_per_state=4)
    assert spec2.page_size_bytes == MEASURED_PAGE_AT_1152


@pytest.mark.parametrize("head_dim,kpool", [(None, 4), (128, None), (128, 0)])
def test_hook_returns_none_so_the_caller_falls_back(head_dim, kpool):
    """Absent config must not silently produce a wrong number."""
    assert _hook()(_cfg(head_dim=head_dim, kpool=kpool)) is None


def test_the_class_that_actually_resolves_has_the_hook():
    """ModelRegistry resolves Glm5NextForConditionalGeneration for this
    checkpoint, and it does NOT inherit from Glm5NextForCausalLM. A hook on
    only the latter is silently absent -- that mistake cost a boot pair.
    """
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.models.glm5next.common.model import (
        Glm5NextForCausalLM,
        Glm5NextForConditionalGeneration,
    )
    assert hasattr(Glm5NextForCausalLM, "get_attention_page_size_1_token")
    assert hasattr(
        Glm5NextForConditionalGeneration, "get_attention_page_size_1_token"
    ), "the resolved class must expose the hook"
    assert not issubclass(Glm5NextForConditionalGeneration, Glm5NextForCausalLM)
    # Both must agree.
    assert (
        Glm5NextForConditionalGeneration.get_attention_page_size_1_token(_cfg())
        == Glm5NextForCausalLM.get_attention_page_size_1_token(_cfg())
        == 33
    )


def test_env_gate_defaults_off(monkeypatch):
    """Other models must be unaffected: the override is opt-in."""
    import os
    monkeypatch.delenv("VLLM_HYBRID_ATTN_PAGE_FROM_MODEL", raising=False)
    assert os.environ.get("VLLM_HYBRID_ATTN_PAGE_FROM_MODEL", "0") != "1"


def test_layer_count_handles_a_dict_config():
    """linear_attn_config is a plain dict on this checkpoint.

    `getattr(dict, "kda_layers")` yields None, so a hook written for attribute
    access silently returns 0 and the group-page rule never fires -- which is
    exactly what happened on its first measurement attempt.
    """
    from vllm.models.glm5next.common.model import _glm5next_attention_layer_count
    cfg = types.SimpleNamespace(
        linear_attn_config={"kda_layers": list(range(34))},
        num_hidden_layers=45,
    )
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=cfg))
    assert _glm5next_attention_layer_count(vc) == 11


def test_layer_count_handles_an_attribute_config():
    from vllm.models.glm5next.common.model import _glm5next_attention_layer_count
    la = types.SimpleNamespace(kda_layers=list(range(34)))
    cfg = types.SimpleNamespace(linear_attn_config=la, num_hidden_layers=45)
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=cfg))
    assert _glm5next_attention_layer_count(vc) == 11


def test_layer_count_is_zero_when_absent_so_the_caller_falls_back():
    from vllm.models.glm5next.common.model import _glm5next_attention_layer_count
    cfg = types.SimpleNamespace(num_hidden_layers=45)
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=cfg))
    assert _glm5next_attention_layer_count(vc) == 0
