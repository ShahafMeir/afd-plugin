# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""afdEP-comm's role API over NixlAFD, NIXL's role-aware ``ElasticBuffer``.

Each role call maps to one directional NIXL call, as in NIXL's own
``benchmarks/afd/nixlep.py``.

Role API shape from afdEP-comm ``afdep.Buffer`` (v1.2.1, Apache-2.0); mapping
from NIXL ``benchmarks/afd/nixlep.py``; slot use
from NIXL ``tests/elastic/test_afd_slots.py`` (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
from nixl.runtime import ep

from afd_plugin.connectors.gpu.deepep_m2n.layout import ATTENTION_ROLE, FFN_ROLE


@dataclass(frozen=True)
class NixlDispatchHandle:
    ep_handle: ep.EPHandle
    recv_x: torch.Tensor

    @property
    def recv_shape(self) -> tuple[int, int]:
        return tuple(self.recv_x.shape)


@dataclass(frozen=True)
class NixlReceiveResult:
    recv_x: torch.Tensor
    recv_scale: torch.Tensor | None
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    handle: NixlDispatchHandle


class NixlLane:
    """One slot of the lanes' NixlAFD buffer; one exchange in flight."""

    def __init__(
        self,
        buffer: ep.ElasticBuffer,
        slot: int,
        *,
        role: str,
        role_rank: int,
        expert_alignment: int,
    ) -> None:
        self.buffer = buffer
        self.slot = slot
        self.role = role
        self.role_rank = role_rank
        self.expert_alignment = expert_alignment
        self.topk_idx_dtype = ep.topk_idx_t
        self.logical_domain = tuple(buffer.get_logical_domain_size())
        self._pending: ep.EPHandle | None = None

    def source_dispatch(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        *,
        bucket: int,
        read_host_counts: bool = False,
    ) -> None:
        # Host counts are an FFN-side output; the sender has none to read.
        self._pending, _ = self.buffer.dispatch_send(
            x if x_scale is None else (x, x_scale),
            ids,
            weights,
            slot=self.slot,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
            do_expand=True,
        )

    def source_collect(self) -> torch.Tensor:
        combined, _, done = self.buffer.combine_recv(self._pending)
        # With several slots the reply lands on the slot's own stream.
        if done.event is not None:
            done.current_stream_wait()
        return combined

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> NixlReceiveResult:
        # Expanded layout: rows grouped per local expert, one weight per row,
        # as experts.py expects.
        payload, _, recv_weights, ep_handle, _ = self.buffer.dispatch_recv(
            slot=self.slot,
            with_weights=True,
            do_cpu_sync=read_host_counts,
            do_expand=True,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
        )
        recv_x, recv_scale = payload if isinstance(payload, tuple) else (payload, None)
        return NixlReceiveResult(
            recv_x=recv_x,
            recv_scale=recv_scale,
            recv_topk_weights=recv_weights,
            recv_count_psum=ep_handle.psum_num_recv_tokens_per_expert,
            recv_counts_host=list(ep_handle.num_recv_tokens_per_expert_list),
            handle=NixlDispatchHandle(ep_handle, recv_x),
        )

    def worker_reply(self, rows: torch.Tensor, receipt: NixlDispatchHandle) -> None:
        self.buffer.combine_send(rows, receipt.ep_handle)


class NixlLanes:
    """The connector's lanes: one NixlAFD buffer with a slot per lane (DBO)."""

    def __init__(
        self,
        *,
        num_lanes: int,
        group: dist.ProcessGroup,
        store: dist.Store,
        bootstrap_id: str,
        domain_size: int,
        ffn_ranks: int,
        experts_per_rank: int,
        hidden_size: int,
        top_k: int,
        capacity_tokens_per_rank: int,
        expert_alignment: int,
        use_fp8: bool,
        cpu_timeout_s: int,
        gpu_timeout_s: int,
    ) -> None:
        rank = group.rank()
        role = FFN_ROLE if rank < ffn_ranks else ATTENTION_ROLE
        role_rank = rank if role == FFN_ROLE else rank - ffn_ranks
        self._buffer = ep.ElasticBuffer(
            group=group,
            store=store,
            bootstrap_id=bootstrap_id,
            num_group_scaleup_ranks=domain_size,
            num_max_tokens_per_rank=capacity_tokens_per_rank,
            hidden=hidden_size,
            num_topk=top_k,
            use_fp8_dispatch=use_fp8,
            num_experts_per_rank=experts_per_rank,
            num_cpu_timeout_secs=cpu_timeout_s,
            num_gpu_timeout_secs=gpu_timeout_s,
            explicitly_destroy=True,
            role=ep.AFDRole(role),
            num_slots=num_lanes,
        )
        self._lanes = tuple(
            NixlLane(
                self._buffer,
                slot,
                role=role,
                role_rank=role_rank,
                expert_alignment=expert_alignment,
            )
            for slot in range(num_lanes)
        )

    def __len__(self) -> int:
        return len(self._lanes)

    def __getitem__(self, lane: int) -> NixlLane:
        return self._lanes[lane]

    def __iter__(self) -> Iterator[NixlLane]:
        return iter(self._lanes)

    def close(self) -> None:
        self._buffer.destroy()
