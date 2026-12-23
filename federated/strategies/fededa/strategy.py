"""FedEDA federated learning strategy."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from torch.utils.data import DataLoader, Dataset

from ...base import FederatedClient
from ...strategy import DatasetFn, ModelFn
from ..fedavg.strategy import FedAvgStrategy
from .client import FedEDAClient
from .dataset import FedEDADataset
from .metadata import CircuitMetadata, CircuitMetadataBounds
from .server import FedEDAServer

if TYPE_CHECKING:
    import pandas as pd


class FedEDAStrategy(FedAvgStrategy):
    """FedEDA strategy extending FedAvg with circuit-adaptive regularization.

    Inherits sample-size-weighted averaging (:class:`WeightedAverageAggregator`)
    from :class:`FedAvgStrategy`, wraps each client partition in
    :class:`FedEDADataset`, instantiates :class:`FedEDAClient` and
    :class:`FedEDAServer`, and executes the one-shot metadata bounds exchange
    before round 1.
    """

    def __init__(
        self,
        circuit_metadata: Dict[str, CircuitMetadata],
        gamma_p: float,
        gamma_sigma: float,
        gamma_size: float,
        eps: float = 1e-8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not circuit_metadata:
            raise ValueError("circuit_metadata must be a non-empty mapping.")
        if not math.isfinite(gamma_p) or gamma_p < 0:
            raise ValueError(f"gamma_p must be finite and >= 0, got {gamma_p}")
        if not math.isfinite(gamma_sigma) or gamma_sigma < 0:
            raise ValueError(
                f"gamma_sigma must be finite and >= 0, got {gamma_sigma}"
            )
        if not math.isfinite(gamma_size) or gamma_size < 0:
            raise ValueError(f"gamma_size must be finite and >= 0, got {gamma_size}")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"eps must be finite and > 0, got {eps}")

        self.circuit_metadata: Dict[str, CircuitMetadata] = dict(circuit_metadata)
        self.gamma_p = float(gamma_p)
        self.gamma_sigma = float(gamma_sigma)
        self.gamma_size = float(gamma_size)
        self.eps = float(eps)

    def _build_dataset(
        self,
        part: "pd.DataFrame",
        dataset_fn: DatasetFn,
    ) -> Dataset:
        return FedEDADataset(dataset_fn(part), part, self.circuit_metadata)

    def _build_client(
        self,
        client_id: int,
        data_loader: DataLoader,
        model_fn: ModelFn,
    ) -> FederatedClient:
        return FedEDAClient(
            client_id=client_id,
            model_fn=model_fn,
            data_loader=data_loader,
            gamma_p=self.gamma_p,
            gamma_sigma=self.gamma_sigma,
            gamma_size=self.gamma_size,
            eps=self.eps,
            **self._client_kwargs(),
        )

    def _build_server(
        self,
        model_fn: ModelFn,
        clients: List[FederatedClient],
    ) -> FedEDAServer:
        return FedEDAServer(
            model_fn=model_fn,
            clients=clients,
            aggregator=self._build_aggregator(),
            device=self.device,
            round_clients=self.round_clients,
            seed=self.seed,
        )

    def _before_training(self) -> None:
        if not isinstance(self._server, FedEDAServer):
            raise RuntimeError(
                "FedEDAStrategy requires self._server to be a FedEDAServer "
                f"before training, got {type(self._server).__name__}."
            )
        self._server.exchange_metadata_bounds()

    @property
    def global_metadata_bounds(self) -> Optional[CircuitMetadataBounds]:
        """Federation-wide circuit metadata bounds computed before round 1."""
        if isinstance(self._server, FedEDAServer):
            return self._server.global_metadata_bounds
        return None
