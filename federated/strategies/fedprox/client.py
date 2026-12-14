from typing import List, Tuple

import torch
import torch.nn as nn

from ...base import ClientMetrics, StateDict
from ..fedavg.client import FedAvgClient


def _trainable(model: nn.Module) -> List[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


class FedProxClient(FedAvgClient):
    """Client that minimises FedProx's proximal objective (Li et al. 2020).

    Corresponds to the device step of Algorithm 2: starting from the
    broadcast global model ``w^t``, approximately minimise

        ``h_k(w; w^t) = F_k(w) + mu/2 * ||w - w^t||^2``

    with the same local loop as :class:`FedAvgClient` (optimizer, cosine LR
    restart, ``local_epochs`` step cap).  The term covers trainable
    parameters only; buffers such as BatchNorm running statistics are not
    optimised, so there is nothing to pull back towards ``w^t``.  With
    ``mu = 0`` the gradient, and therefore the update, is exactly FedAvg's.

    ``train_loss`` still reports ``F_k`` alone, so loss curves stay
    comparable with FedAvg; the proximal term, averaged over the round's
    steps, is reported separately as ``prox_loss``.
    """

    def __init__(self, *args, mu: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if mu < 0:
            raise ValueError(f"mu must be >= 0, got {mu}")
        self.mu = mu
        self._global_params: List[torch.Tensor] = []
        self._prox_terms: List[torch.Tensor] = []

    def _begin_local_update(self, model: nn.Module) -> None:
        # The model was just loaded from the broadcast state, so its
        # parameters are w^t.
        self._global_params = [p.detach().clone() for p in _trainable(model)]
        self._prox_terms = []

    def _local_objective(self, model: nn.Module, task_loss: torch.Tensor) -> torch.Tensor:
        sq_dist = sum(
            (p - g).pow(2).sum() for p, g in zip(_trainable(model), self._global_params)
        )
        prox = 0.5 * self.mu * sq_dist
        # Kept as tensors: one .item() per round instead of a sync per step.
        self._prox_terms.append(prox.detach())
        return task_loss + prox

    def local_update(
        self, global_state: StateDict
    ) -> Tuple[StateDict, ClientMetrics]:
        new_state, metrics = super().local_update(global_state)
        metrics["prox_loss"] = (
            float(torch.stack(self._prox_terms).mean().item())
            if self._prox_terms
            else float("nan")
        )
        self._global_params = []
        self._prox_terms = []
        return new_state, metrics
