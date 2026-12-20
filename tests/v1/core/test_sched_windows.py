# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import (
    Scheduler,
    _mixed_window_prefill_stalled,
)


def test_mixed_window_prefill_stalled():
    decode_req = SimpleNamespace(
        num_computed_tokens=100, num_prompt_tokens=50
    )
    prefill_req = SimpleNamespace(
        num_computed_tokens=10, num_prompt_tokens=50
    )
    assert _mixed_window_prefill_stalled("prefill", 0, [decode_req])
    # Both prefill and decode running: prefill chunk can make progress.
    assert not _mixed_window_prefill_stalled(
        "prefill", 0, [decode_req, prefill_req]
    )
    # A non-empty prefill step is making progress.
    assert not _mixed_window_prefill_stalled("prefill", 10, [decode_req])
    assert not _mixed_window_prefill_stalled("decode", 0, [decode_req])


def _assign_phases(n: int, pack: int, pp: int = 2):
    sched = SimpleNamespace(
        _gf_pp_size=pp,
        _gf_phase_pack=pack,
        current_step=10,
        running=[
            SimpleNamespace(
                is_prefill_chunk=False,
                next_decode_eligible_step=0,
            )
            for _ in range(n)
        ],
    )
    Scheduler._gf_assign_phases(sched)
    counts = [0] * pp
    for req in sched.running:
        counts[req._gf_phase] += 1
        assert req.next_decode_eligible_step % pp == req._gf_phase
        assert req.next_decode_eligible_step >= 10 + pp
    return counts


def test_phase_pack_fills_then_balances():
    assert _assign_phases(2, pack=2) == [2, 0]
    assert _assign_phases(4, pack=2) == [2, 2]
    # Beyond pack * pp, extras are balanced rather than stacked.
    assert _assign_phases(6, pack=2) == [3, 3]
    assert _assign_phases(8, pack=2) == [4, 4]
