# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from dataclasses import dataclass

import time

import numpy as np
import torch

from vllm import gfx906_skew_log

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


@dataclass
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, max_sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        self.aux_hidden_state_relay_keys: tuple[str, ...] = ()
        # IPC peer-pull transport, initialized after model load. None keeps
        # the existing gloo/RCCL tensor-dict and NCCL-broadcast paths.
        self.handoff = None
        self._ipc_pending_send: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self._ipc_empty_draft = torch.empty(
            0, dtype=torch.int64, device=device
        )

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
            aux_hidden_state_relay_keys,
        )

        self.aux_hidden_state_relay_keys = aux_hidden_state_relay_keys(model)

    def init_handoff(
        self,
        *,
        max_forward_tokens: int,
        hidden_width: int,
        dtype: torch.dtype,
        ok: bool = True,
    ) -> None:
        """Set up the pairwise IPC pull handoff (collective over the PP pair)."""
        if self.handoff is not None or not envs.VLLM_GFX906_PP_IPC:
            return
        from vllm.v1.worker.gpu.pp_handoff import PPHandoff, agree_handoff_supported

        pp = get_pp_group()
        cpu_group = getattr(pp, "cpu_group", None)
        if pp.world_size != 2 or cpu_group is None:
            return
        ok = ok and not self.aux_hidden_state_relay_keys
        if not agree_handoff_supported(cpu_group, ok):
            return
        try:
            handoff = PPHandoff(
                max_forward_tokens=max_forward_tokens,
                hidden_width=hidden_width,
                dtype=dtype,
                max_num_reqs=self.max_num_reqs,
                max_sample_len=self.max_sample_len,
                num_spec_steps=self.num_speculative_steps,
                device=self.device,
                cpu_group=cpu_group,
            )
        except Exception as exc:  # pragma: no cover - platform failure path
            logger.warning("PP IPC handoff disabled: %s", exc)
            agree_handoff_supported(cpu_group, False)
            return
        if not agree_handoff_supported(cpu_group, True):
            handoff.close()
            return
        self.handoff = handoff
        logger.info(
            "PP IPC handoff enabled: slot=%d B fwd_max=%d B max_tokens=%d",
            handoff.slot_bytes,
            handoff.fwd_max_bytes,
            handoff.max_forward_tokens,
        )

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        if not self.aux_hidden_state_relay_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {
                key: intermediate_tensors[key]
                for key in self.aux_hidden_state_relay_keys
            }
        )

    def get_prev_sampled_outputs(
        self, draft_tokens_to_update: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        _t0 = time.perf_counter()
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            if gfx906_skew_log.enabled():
                _pp = get_pp_group().rank_in_group
                gfx906_skew_log.log_worker(_pp, -1, kind="get_prev", has_slot=False, ms=round((time.perf_counter()-_t0)*1e3, 4))
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                if gfx906_skew_log.enabled():
                    _pp = get_pp_group().rank_in_group
                    gfx906_skew_log.log_worker(_pp, -1, kind="get_prev", has_slot=True, all_excluded=True, ms=round((time.perf_counter()-_t0)*1e3, 4))
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        _t_wait = time.perf_counter()
        self.main_stream.wait_event(slot.event)
        _wait_ms = (time.perf_counter() - _t_wait) * 1e3
        if slot.draft_tokens is not None and draft_tokens_to_update is not None:
            draft_tokens = slot.draft_tokens
            draft_idx_mapping = slot.idx_mapping
            if exclude_mask.any():
                keep = ~exclude_mask
                keep_t = torch.as_tensor(keep, device=self.device)
                draft_tokens = draft_tokens[keep_t]
                draft_idx_mapping = async_tensor_h2d(
                    slot.idx_mapping_np[keep], device=self.device
                )
            draft_tokens_to_update[draft_idx_mapping] = draft_tokens

        if gfx906_skew_log.enabled():
            _pp = get_pp_group().rank_in_group
            gfx906_skew_log.log_worker(_pp, -1, kind="get_prev", has_slot=True,
                wait_ms=round(_wait_ms, 4),
                ms=round((time.perf_counter()-_t0)*1e3, 4),
                n=len(slot.idx_mapping_np))
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
        )

    def broadcast_drafts(
        self, draft_tokens: torch.Tensor, input_batch: InputBatch
    ) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            return
        if self.handoff is not None:
            pending = self._ipc_pending_send
            if pending is None:
                return
            send_tokens, num_sampled_c, num_rejected_c = pending
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                send = draft_tokens[input_batch.idx_mapping].contiguous()
                input_batch.idx_mapping.record_stream(self.broadcast_stream)
                self.handoff.publish_reverse(
                    send_tokens,
                    num_sampled_c,
                    num_rejected_c,
                    send,
                )
            self._ipc_pending_send = None
            return
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            send = draft_tokens[input_batch.idx_mapping].contiguous()
            # Must record the idx_mapping tensor since it was allocated
            # on the main stream.
            input_batch.idx_mapping.record_stream(self.broadcast_stream)
            torch.distributed.broadcast(
                send, src=self.last_rank, group=self.broadcast_group
            )

    def receive(self, input_batch: InputBatch) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False
        _t0 = time.perf_counter()

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sampled_tokens = torch.empty(
                num_reqs, self.max_sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            draft_tokens = None
            if self.num_speculative_steps > 0:
                draft_tokens = torch.empty(
                    num_reqs,
                    self.num_speculative_steps,
                    dtype=torch.int64,
                    device=self.device,
                )
            if self.handoff is not None:
                self.handoff.pull_reverse(
                    sampled_tokens,
                    combined[0],
                    combined[1],
                    draft_tokens
                    if draft_tokens is not None
                    else self._ipc_empty_draft,
                )
            else:
                torch.distributed.broadcast(
                    sampled_tokens, src=self.last_rank, group=self.broadcast_group
                )
                torch.distributed.broadcast(
                    combined, src=self.last_rank, group=self.broadcast_group
                )
                if draft_tokens is not None:
                    torch.distributed.broadcast(
                        draft_tokens, src=self.last_rank, group=self.broadcast_group
                    )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
        )
        if gfx906_skew_log.enabled():
            _pp = get_pp_group().rank_in_group
            gfx906_skew_log.log_worker(_pp, -1, kind="receive",
                ms=round((time.perf_counter()-_t0)*1e3, 4), n=input_batch.num_reqs)
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            return

        assert sampled_token_ids.dtype == torch.int64

        _t0 = time.perf_counter()
        if current_platform.is_xpu():
            self.main_stream.synchronize()

        if self.handoff is not None:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                send_tokens = torch.nn.functional.pad(
                    sampled_token_ids,
                    (0, self.max_sample_len - sampled_token_ids.shape[-1]),
                ).contiguous()
                num_sampled_c = num_sampled.contiguous()
                num_rejected_c = num_rejected.contiguous()
                for tensor in (sampled_token_ids, num_sampled, num_rejected):
                    tensor.record_stream(self.broadcast_stream)
                if self.num_speculative_steps > 0:
                    self._ipc_pending_send = (
                        send_tokens,
                        num_sampled_c,
                        num_rejected_c,
                    )
                else:
                    self.handoff.publish_reverse(
                        send_tokens,
                        num_sampled_c,
                        num_rejected_c,
                        self._ipc_empty_draft,
                    )
        else:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                send_tokens = torch.nn.functional.pad(
                    sampled_token_ids,
                    (0, self.max_sample_len - sampled_token_ids.shape[-1]),
                )
                torch.distributed.broadcast(
                    send_tokens.contiguous(),
                    src=self.last_rank,
                    group=self.broadcast_group,
                )
                combined = torch.stack((num_sampled, num_rejected), dim=0)
                torch.distributed.broadcast(
                    combined, src=self.last_rank, group=self.broadcast_group
                )
                for tensor in (sampled_token_ids, num_sampled, num_rejected):
                    tensor.record_stream(self.broadcast_stream)
        if gfx906_skew_log.enabled():
            _pp = get_pp_group().rank_in_group
            gfx906_skew_log.log_worker(_pp, -1, kind="broadcast",
                ms=round((time.perf_counter()-_t0)*1e3, 4), n=input_batch.num_reqs)
