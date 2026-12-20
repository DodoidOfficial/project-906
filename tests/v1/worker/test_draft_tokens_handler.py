# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np

from vllm.v1.core.sched.async_scheduler import (
    _needs_deferred_structured_validation,
)
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


class _FakeEvent:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


def _handler_with_entries():
    handler = DraftTokensHandler.__new__(DraftTokensHandler)
    event = _FakeEvent()
    arr = np.array([[3, 4], [5, 6]])
    handler._draft_tokens_by_req = {
        "a": (event, arr, 0),
        "b": (event, arr, 1),
    }
    return handler, event


def test_get_draft_tokens_for_returns_requested_rows_only():
    handler, event = _handler_with_entries()
    out = handler.get_draft_tokens_for(["b", "missing", "a"])
    assert out is not None
    assert out.req_ids == ["b", "a"]
    assert out.draft_token_ids == [[5, 6], [3, 4]]
    assert event.syncs >= 2
    assert handler.get_draft_tokens_for(["missing"]) is None


def test_remove_request_drops_cached_drafts():
    handler, _ = _handler_with_entries()
    handler.remove_request("a")
    out = handler.get_draft_tokens_for(["a", "b"])
    assert out is not None
    assert out.req_ids == ["b"]


def test_placeholder_spec_tokens_require_deferred_validation():
    structured = SimpleNamespace(
        use_structured_output=True, num_output_placeholders=0
    )
    # Real (non-placeholder) drafts need no deferral by themselves.
    assert not _needs_deferred_structured_validation(structured, [3, 4], True)
    # Async placeholders must defer on the V2 runner.
    assert _needs_deferred_structured_validation(structured, [-1, -1], True)
    assert not _needs_deferred_structured_validation(structured, [-1, -1], False)
    # An outstanding output placeholder already forces deferral.
    outstanding = SimpleNamespace(
        use_structured_output=True, num_output_placeholders=2
    )
    assert _needs_deferred_structured_validation(outstanding, [], True)
    assert _needs_deferred_structured_validation(outstanding, [], False)
    # Non-structured requests are never deferred for grammar validation.
    plain = SimpleNamespace(
        use_structured_output=False, num_output_placeholders=2
    )
    assert not _needs_deferred_structured_validation(plain, [-1], True)
