"""FedEDA server performing one-shot pre-training metadata bounds exchange."""

from __future__ import annotations

from typing import Any, List, Optional

from ...server import FederatedServer
from .client import FedEDAClient
from .metadata import CircuitMetadataBounds


class FedEDAServer(FederatedServer):
    """Synchronous FL server with one-shot circuit-metadata bounds exchange."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.global_metadata_bounds: Optional[CircuitMetadataBounds] = None

    def exchange_metadata_bounds(self) -> CircuitMetadataBounds:
        """Collect per-client metadata bounds, merge globally, and broadcast.

        Runs once before round 1.  Does not mutate model-parameter
        communication counters (``download_bytes`` / ``upload_bytes``).
        """
        eda_clients: List[FedEDAClient] = []
        local_bounds: List[CircuitMetadataBounds] = []
        for client in self.clients:
            if not isinstance(client, FedEDAClient):
                raise TypeError(
                    "FedEDAServer requires all clients to be FedEDAClient instances, "
                    f"got {type(client).__name__} "
                    f"(client_id={getattr(client, 'client_id', '?')})."
                )
            eda_clients.append(client)
            local_bounds.append(client.get_metadata_bounds())

        global_bounds = CircuitMetadataBounds.merge(local_bounds)
        for client in eda_clients:
            client.set_global_metadata_bounds(global_bounds)

        self.global_metadata_bounds = global_bounds
        print(
            "[FedEDA] global metadata bounds: "
            f"p=[{global_bounds.p_min:.4g}, {global_bounds.p_max:.4g}], "
            f"sigma=[{global_bounds.sigma_min:.4g}, {global_bounds.sigma_max:.4g}], "
            f"circuit_size=[{global_bounds.circuit_size_min:.4g}, {global_bounds.circuit_size_max:.4g}]"
        )
        return global_bounds
