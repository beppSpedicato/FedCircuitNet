from __future__ import annotations

from typing import Any, Dict, Optional, Union

import torch
from torch.utils.data import DataLoader

from .aggregation import WeightedAverageAggregator
from ...base import Aggregator, FederatedClient
from .client import DEFAULT_WEIGHT_DECAY, FedAvgClient
from ...strategy import FederatedStrategy, ModelFn


class FedAvgStrategy(FederatedStrategy):
    """FederatedAveraging as a concrete :class:`FederatedStrategy`.

    Local training always uses AdamW (betas 0.9 / 0.999) with
    ``CosineRestartLr``, and reads the task loss from ``model.loss_fn``.

    Args:
        local_epochs: Local optimisation steps per round (``E``).
        learning_rate: Initial AdamW learning rate (``eta``).
        batch_size: Local minibatch size (``B``).
        weight_decay: AdamW weight decay; ``None`` defaults to
            :data:`DEFAULT_WEIGHT_DECAY` (``1e-4``).
        device: Device for local training / evaluation.
        num_workers: ``DataLoader`` worker count for client loaders.
        shuffle: Whether client loaders shuffle each local epoch.
        round_clients: Clients sampled per round (``m = C * K``).
        seed: Seed for the client-selection RNG.
        aggregator: Optional override for the merge -- kept optional so
            ablations (e.g. unweighted mean, FedBN-style BN skipping) can
            be dropped in without subclassing.
    """

    def __init__(
        self,
        local_epochs: int,
        learning_rate: float,
        batch_size: int,
        weight_decay: Optional[float] = None,
        device: Union[str, torch.device] = torch.device("cpu"),
        num_workers: int = 0,
        shuffle: bool = True,
        round_clients: Optional[int] = None,
        seed: Optional[int] = None,
        aggregator: Optional[Aggregator] = None,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
            shuffle=shuffle,
            round_clients=round_clients,
            seed=seed,
        )
        if local_epochs < 1:
            raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if weight_decay is None:
            weight_decay = DEFAULT_WEIGHT_DECAY
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.weight_decay = float(weight_decay)
        self._aggregator_override = aggregator

    def _build_client(
        self,
        client_id: int,
        data_loader: DataLoader,
        model_fn: ModelFn,
    ) -> FederatedClient:
        return FedAvgClient(
            client_id=client_id,
            model_fn=model_fn,
            data_loader=data_loader,
            **self._client_kwargs(),
        )

    def _client_kwargs(self) -> Dict[str, Any]:
        """Local-training kwargs shared by every client, reused by subclasses."""
        return dict(
            local_epochs=self.local_epochs,
            learning_rate=self.learning_rate,
            device=self.device,
            weight_decay=self.weight_decay,
        )

    def _build_aggregator(self) -> Aggregator:
        return self._aggregator_override or WeightedAverageAggregator()
