# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IPC peer pull transport for a two-stage pipeline-parallel handoff.

One ``PPHandoff`` object lives on each side of a PP(2) pair.  Each side owns a
small cached payload ring and a tiny uncached signal buffer; at construction the
pair exchanges IPC handles over the PP CPU (gloo) group.  The transport is
one-way per message (producer writes to its own buffer and publishes a sequence
number; consumer acquiles it and pulls directly out of the peer's buffer), which
matches the direction that is ordered on this PCIe mesh.  The forward path
carries the hidden-state intermediate tensor straight into the persistent buffer
the stage-1 graph reads; the reverse path carries the sampled/draft tokens that
stage 0 needs for its next decode step.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops

_ALIGN = 16
_RING = 4
_SIG_BYTES = 4096
_FWD_WORD = 0
_REV_WORD = 1


def _align_up(n: int, a: int = _ALIGN) -> int:
    return (n + a - 1) // a * a


def _dist_agree(ok: bool, cpu_group: dist.ProcessGroup) -> bool:
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(flag.item())


class PPHandoff:
    """Pairwise IPC pull handoff between two pipeline stages."""

    def __init__(
        self,
        *,
        max_forward_tokens: int,
        hidden_width: int,
        dtype: torch.dtype,
        max_num_reqs: int,
        max_sample_len: int,
        num_spec_steps: int,
        device: torch.device,
        cpu_group: dist.ProcessGroup,
    ) -> None:
        self.device = device
        self.cpu_group = cpu_group
        self.max_forward_tokens = int(max_forward_tokens)
        self.hidden_width = int(hidden_width)
        self.hidden_dtype = dtype
        elem_size = torch.empty(0, dtype=dtype).element_size()
        self.fwd_max_bytes = _align_up(
            self.max_forward_tokens * self.hidden_width * elem_size
        )
        self.max_sample_len = int(max_sample_len)
        self.num_spec_steps = int(num_spec_steps)
        self.max_num_reqs = int(max_num_reqs)
        rev_bytes = (
            self.max_num_reqs * self.max_sample_len * 8
            + 2 * self.max_num_reqs * 4
            + self.max_num_reqs * self.num_spec_steps * 8
        )
        self.slot_bytes = _align_up(max(self.fwd_max_bytes, rev_bytes))
        payload_bytes = _align_up(self.slot_bytes * _RING)
        if payload_bytes > 64 * 1024 * 1024:
            raise ValueError(
                f"PP handoff payload ring too large: {payload_bytes} bytes"
            )

        world = dist.get_world_size(group=cpu_group)
        if world != 2:
            raise ValueError(
                f"PP IPC handoff supports a 2-stage pair, got world={world}"
            )
        rank = dist.get_rank(group=cpu_group)

        self.payload_ptr = 0
        self.sig_ptr = 0
        self.peer_payload_ptr = 0
        self.peer_sig_ptr = 0
        with torch.cuda.device(device):
            ok = True
            try:
                # Both sides of the peer mapping must be uncached on gfx906:
                # a cached payload allocation reads back zeros across the
                # link even after the producer's system-scope release (the
                # same fabric rule measured for the pull all-reduce).
                self.payload_ptr, payload_handle = (
                    ops.allocate_shared_buffer_and_handle(payload_bytes, True)
                )
                self.sig_ptr, sig_handle = ops.allocate_shared_buffer_and_handle(
                    _SIG_BYTES, True
                )
            except Exception:
                ok = False
            if not _dist_agree(ok, cpu_group):
                self.close()
                raise RuntimeError("PP IPC handoff allocation failed on a peer")
            try:
                handles = [None, None]
                dist.all_gather_object(
                    handles, (payload_handle, sig_handle), group=cpu_group
                )
                peer_payload_handle, peer_sig_handle = handles[1 - rank]
                self.peer_payload_ptr = ops.open_mem_handle(peer_payload_handle)
                self.peer_sig_ptr = ops.open_mem_handle(peer_sig_handle)
                dist.barrier(group=cpu_group)
            except Exception:
                self.close()
                raise

        self._fwd_seq = 0
        self._fwd_recv_seq = 0
        self._rev_seq = 0
        self._rev_recv_seq = 0

    def _slot_offset(self, seq: int) -> int:
        return ((seq - 1) % _RING) * self.slot_bytes

    def _check_hidden_tensor(self, t: torch.Tensor) -> int:
        if t.ndim != 2 or int(t.shape[1]) != self.hidden_width:
            raise ValueError(
                f"PP handoff expected [tokens,{self.hidden_width}] hidden "
                f"tensor, got {tuple(t.shape)}"
            )
        if t.dtype != self.hidden_dtype:
            raise ValueError(
                f"PP handoff expected dtype {self.hidden_dtype}, got {t.dtype}"
            )
        return t.numel() * t.element_size()

    # -- forward hidden-state handoff -------------------------------------
    def publish_forward(self, src: torch.Tensor) -> int:
        nbytes = self._check_hidden_tensor(src)
        if nbytes > self.fwd_max_bytes:
            raise RuntimeError(
                f"PP forward payload {nbytes} B exceeds slot {self.fwd_max_bytes} B"
            )
        self._fwd_seq += 1
        seq = self._fwd_seq
        ops.pp_handoff_publish_forward(
            self.payload_ptr + self._slot_offset(seq),
            self.sig_ptr + 4 * _FWD_WORD,
            seq,
            src,
        )
        return seq

    def pull_forward(self, dst: torch.Tensor) -> int:
        nbytes = self._check_hidden_tensor(dst)
        if nbytes > self.fwd_max_bytes:
            raise RuntimeError(
                f"PP forward payload {nbytes} B exceeds slot {self.fwd_max_bytes} B"
            )
        self._fwd_recv_seq += 1
        seq = self._fwd_recv_seq
        ops.pp_handoff_pull_forward(
            self.peer_payload_ptr + self._slot_offset(seq),
            self.peer_sig_ptr + 4 * _FWD_WORD,
            seq,
            dst,
        )
        return seq

    # -- reverse sampled/draft token handoff -------------------------------
    def _check_reverse_tensors(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        draft: torch.Tensor,
    ) -> None:
        if (
            sampled.dtype != torch.int64
            or int(sampled.shape[1]) != self.max_sample_len
        ):
            raise ValueError(
                f"PP handoff expected sampled int64 [n,{self.max_sample_len}], "
                f"got {sampled.dtype} {tuple(sampled.shape)}"
            )
        nreq = int(sampled.shape[0])
        if nreq > self.max_num_reqs:
            raise ValueError(f"PP handoff num_reqs {nreq} > {self.max_num_reqs}")
        if num_sampled.dtype != torch.int32 or int(num_sampled.numel()) != nreq:
            raise ValueError("PP handoff num_sampled shape/dtype mismatch")
        if num_rejected.dtype != torch.int32 or int(num_rejected.numel()) != nreq:
            raise ValueError("PP handoff num_rejected shape/dtype mismatch")
        if draft.numel():
            if draft.dtype != torch.int64 or (
                tuple(draft.shape) != (nreq, self.num_spec_steps)
            ):
                raise ValueError(
                    "PP handoff expected draft int64 "
                    f"{(nreq, self.num_spec_steps)}, "
                    f"got {draft.dtype} {tuple(draft.shape)}"
                )
        elif self.num_spec_steps > 0:
            raise ValueError("PP handoff missing draft tokens for spec decode")

    def publish_reverse(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        draft: torch.Tensor,
    ) -> int:
        self._check_reverse_tensors(sampled, num_sampled, num_rejected, draft)
        self._rev_seq += 1
        seq = self._rev_seq
        ops.pp_handoff_publish_reverse(
            self.payload_ptr + self._slot_offset(seq),
            self.sig_ptr + 4 * _REV_WORD,
            seq,
            sampled,
            num_sampled,
            num_rejected,
            draft,
        )
        return seq

    def pull_reverse(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        draft: torch.Tensor,
    ) -> int:
        self._check_reverse_tensors(sampled, num_sampled, num_rejected, draft)
        self._rev_recv_seq += 1
        seq = self._rev_recv_seq
        ops.pp_handoff_pull_reverse(
            self.peer_payload_ptr + self._slot_offset(seq),
            self.peer_sig_ptr + 4 * _REV_WORD,
            seq,
            sampled,
            num_sampled,
            num_rejected,
            draft,
        )
        return seq

    def close(self) -> None:
        # Peer mappings are closed by process teardown; only free the local
        # allocations here so a failed init does not call free on an IPC view.
        for attr in ("sig_ptr", "payload_ptr"):
            ptr = getattr(self, attr, 0)
            if ptr:
                try:
                    ops.free_shared_buffer(ptr)
                except Exception:
                    pass
                setattr(self, attr, 0)
        self.peer_payload_ptr = 0
        self.peer_sig_ptr = 0


def agree_handoff_supported(cpu_group: dist.ProcessGroup, ok: bool) -> bool:
    """Every rank in the PP lane must agree before either side allocates."""
    return _dist_agree(ok, cpu_group)
