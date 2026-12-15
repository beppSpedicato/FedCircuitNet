from __future__ import annotations

from torch.utils.data import DataLoader

from ...base import FederatedClient
from ...strategy import ModelFn
from ..fedavg.strategy import FedAvgStrategy
from .client import FedProxClient


class FedProxStrategy(FedAvgStrategy):
    def __init__(self, mu: float, **kwargs) -> None:
        super().__init__(**kwargs)
        if mu < 0:
            raise ValueError(f"mu must be >= 0, got {mu}")
        self.mu = mu

    def _build_client(
        self,
        client_id: int,
        data_loader: DataLoader,
        model_fn: ModelFn,
    ) -> FederatedClient:
        return FedProxClient(
            client_id=client_id,
            model_fn=model_fn,
            data_loader=data_loader,
            mu=self.mu,
            **self._client_kwargs(),
        )
