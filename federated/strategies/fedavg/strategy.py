from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from .aggregation import WeightedAverageAggregator
from ...base import Aggregator, FederatedClient
from .client import FedAvgClient
from ...strategy import FederatedStrategy, ModelFn


LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class FedAvgStrategy(FederatedStrategy):
    """FederatedAveraging as a concrete :class:`FederatedStrategy`.

    Args:
        local_epochs: Local passes per round (``E``).
        learning_rate: Local SGD learning rate (``eta``).
        batch_size: Local minibatch size (``B``).
        loss_fn: Loss applied to ``(model(x), y)`` during local training.
        optimizer: Local optimizer, ``"adamw"`` or ``"sgd"``.
        momentum: SGD momentum (ignored by AdamW).
        weight_decay: Optimizer weight decay; ``None`` picks the
            optimizer's default (1e-4 for AdamW, 0 for SGD).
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
        loss_fn: LossFn,
        optimizer: str = "adamw",
        momentum: float = 0.0,
        weight_decay: Optional[float] = None,
        device: str = "cpu",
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

        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.momentum = momentum
        self.weight_decay = weight_decay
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
            loss_fn=self.loss_fn,
            device=self.device,
            optimizer=self.optimizer,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

    def _build_aggregator(self) -> Aggregator:
        return self._aggregator_override or WeightedAverageAggregator()
