from __future__ import annotations

from torch.utils.data import DataLoader

from ...base import FederatedClient
from ...strategy import ModelFn
from ..fedavg.strategy import FedAvgStrategy
from .client import FedProxClient


class FedProxStrategy(FedAvgStrategy):
    """FedProx (Li et al. 2020) as a concrete :class:`FederatedStrategy`.

    Differs from :class:`FedAvgStrategy` only in the client objective,
    which adds the proximal term ``mu/2 * ||w - w^t||^2`` (see
    :class:`FedProxClient`).  The server side is FedAvg's: uniform sampling
    of ``round_clients`` and a sample-weighted average.  That is the scheme
    the paper's experiments use (Sec. 5.1), not the ``p_k``-weighted
    sampling + simple average of Algorithm 2 that its analysis assumes.

    Systems heterogeneity (stragglers doing fewer local steps) is not
    simulated: every selected client runs the full ``local_epochs`` steps.

    Args:
        mu: Proximal coefficient; ``0`` recovers FedAvg exactly.
        **kwargs: Forwarded to :class:`FedAvgStrategy`.
    """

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
