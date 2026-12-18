# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the opt-in PP phase-packing scheduler helpers."""
from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler


def _fake_sched(pp_size: int, pack: int, n_reqs: int):
    s = Scheduler.__new__(Scheduler)
    s._gf_pp_size = pp_size
    s._gf_phase_pack = pack
    s.current_step = 10
    s.running = [
        SimpleNamespace(
            is_prefill_chunk=False,
            next_decode_eligible_step=10,
            num_computed_tokens=16,
            num_prompt_tokens=16,
        )
        for _ in range(n_reqs)
    ]
    return s


def test_phase_pack_c2_groups_both_requests():
    s = _fake_sched(2, 2, 2)
    s._gf_assign_phases()
    phases = [r._gf_phase for r in s.running]
    assert phases == [0, 0]
    # Both requests are aligned to the same pipeline parity and still at
    # least pp_size steps from the assignment step.
    assert all(r.next_decode_eligible_step % 2 == 0 for r in s.running)
    assert all(r.next_decode_eligible_step >= s.current_step + 2 for r in s.running)


def test_phase_pack_c3_fills_one_phase_then_opens_next():
    s = _fake_sched(2, 2, 3)
    s._gf_assign_phases()
    phases = sorted(r._gf_phase for r in s.running)
    assert phases == [0, 0, 1]


def test_phase_pack_c4_balances_two_per_phase():
    s = _fake_sched(2, 2, 4)
    s._gf_assign_phases()
    phases = [r._gf_phase for r in s.running]
    assert phases.count(0) == 2
    assert phases.count(1) == 2


def test_phase_pack_clears_phase_while_prefilling():
    s = _fake_sched(2, 2, 1)
    r = s.running[0]
    r._gf_phase = 1
    r.is_prefill_chunk = True
    s._gf_assign_phases()
    assert not hasattr(r, "_gf_phase")
