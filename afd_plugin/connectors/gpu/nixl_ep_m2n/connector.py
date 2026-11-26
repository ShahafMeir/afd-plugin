# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The DeepEP M2N connector with NixlAFD as its transport.

Only the transport changes, so the DeepEP-only options ``num_sms``,
``num_qps``, ``network.gin``, ``network.hybrid`` and
``network.rdma_traffic_class`` have no effect: NIXL picks SMs itself and runs
AFD in one NVLink domain.
"""

from __future__ import annotations

from torch.distributed import TCPStore

from afd_plugin.connectors.gpu.deepep_m2n.connector import DeepEPM2NAFDConnector
from afd_plugin.connectors.gpu.nixl_ep_m2n.lanes import NixlLanes


class NixlEPM2NAFDConnector(DeepEPM2NAFDConnector):
    def _new_lanes(self) -> NixlLanes:  # type: ignore[override]  # duck-types afdep.Lanes
        assert self.transport_group is not None and self.transport is not None
        assert self.capacity_tokens_per_rank is not None
        if self.transport.num_domains != 1:
            raise NotImplementedError("NIXL EP M2N supports one NVLink domain only")
        # NIXL bootstraps through a Store: reuse the AFD rendezvous store.
        store = TCPStore(
            self.afd_config.host,
            self.afd_config.port,
            is_master=False,
            timeout=self._timeout,
        )
        return NixlLanes(
            num_lanes=self.num_lanes,
            group=self.transport_group,
            store=store,
            bootstrap_id="nixl_ep_m2n/lanes",
            domain_size=self.transport.domain_size,
            ffn_ranks=self.ffn_size,
            experts_per_rank=self.layout.experts_per_rank,
            hidden_size=self.hidden_size,
            top_k=self.top_k,
            capacity_tokens_per_rank=self.capacity_tokens_per_rank,
            expert_alignment=self.expert_alignment,
            use_fp8=self.is_fp8_payload,
            cpu_timeout_s=self.config.cpu_timeout_s,
            gpu_timeout_s=self.config.gpu_timeout_s,
        )
