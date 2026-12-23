"""FedEDA client with circuit-metadata-adaptive proximal regularization."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...base import ClientMetrics, StateDict
from ..fedavg.client import FedAvgClient
from .dataset import FedEDADataset
from .metadata import CircuitMetadata, CircuitMetadataBounds


def _trainable(model: nn.Module) -> List[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


def _compute_alpha(
    batch_mean: float, v_min: float, v_max: float, eps: float
) -> float:
    denom = max(batch_mean - v_min, 0.0) + eps
    return (v_max - v_min) / denom


class FedEDAClient(FedAvgClient):
    """FedAvg client augmented with FedEDA's circuit-adaptive proximal term.

    At each local step, computes per-batch means ``(p_bar, sigma_bar, size_bar)``
    from the attached circuit metadata, converts them into adaptive weights
    ``alpha_* = (v_max - v_min) / (max(v_bar - v_min, 0) + eps)`` using global
    bounds broadcast by :class:`~federated.strategies.fededa.server.FedEDAServer`,
    and adds::

        (alpha_size * gamma_size + alpha_sigma * gamma_sigma + alpha_p * gamma_p)
            * ||w - w^t||^2

    to the local task loss.
    """

    def __init__(
        self,
        *args: Any,
        gamma_p: float,
        gamma_sigma: float,
        gamma_size: float,
        eps: float = 1e-8,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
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
        if not isinstance(self.data_loader.dataset, FedEDADataset):
            raise TypeError(
                "FedEDAClient requires data_loader.dataset to be a FedEDADataset, "
                f"got {type(self.data_loader.dataset).__name__}."
            )

        self.gamma_p = float(gamma_p)
        self.gamma_sigma = float(gamma_sigma)
        self.gamma_size = float(gamma_size)
        self.eps = float(eps)
        self.design_metadata: Dict[str, CircuitMetadata] = dict(
            self.data_loader.dataset.design_metadata
        )

        self._global_bounds: Optional[CircuitMetadataBounds] = None
        self._global_params: List[torch.Tensor] = []
        self._reg_terms: List[torch.Tensor] = []
        self._alpha_p_terms: List[float] = []
        self._alpha_sigma_terms: List[float] = []
        self._alpha_size_terms: List[float] = []
        self._reg_coeff_terms: List[float] = []

    def get_metadata_bounds(self) -> CircuitMetadataBounds:
        """Return min/max bounds over all designs present on this client."""
        return CircuitMetadataBounds.from_metadata(self.design_metadata.values())

    def set_global_metadata_bounds(self, bounds: CircuitMetadataBounds) -> None:
        """Receive federation-wide metadata bounds from the server."""
        self._global_bounds = bounds

    def _unpack_batch(
        self, batch: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        inputs, targets, batch_meta = batch
        return inputs, targets, batch_meta

    def _begin_local_update(self, model: nn.Module) -> None:
        if self._global_bounds is None:
            raise RuntimeError(
                "FedEDAClient global metadata bounds have not been initialized "
                "by FedEDAServer.exchange_metadata_bounds()."
            )
        self._global_params = [p.detach().clone() for p in _trainable(model)]
        self._reg_terms = []
        self._alpha_p_terms = []
        self._alpha_sigma_terms = []
        self._alpha_size_terms = []
        self._reg_coeff_terms = []

    def _local_objective(
        self,
        model: nn.Module,
        task_loss: torch.Tensor,
        batch_meta: Optional[Any] = None,
    ) -> torch.Tensor:
        if self._global_bounds is None:
            raise RuntimeError(
                "FedEDAClient global metadata bounds have not been initialized "
                "by FedEDAServer.exchange_metadata_bounds()."
            )
        if batch_meta is None:
            raise ValueError(
                "FedEDAClient._local_objective requires batch_meta of shape (B, 3)."
            )
        if (
            not isinstance(batch_meta, torch.Tensor)
            or batch_meta.ndim != 2
            or batch_meta.shape[0] == 0
            or batch_meta.shape[1] != 3
        ):
            shape_info = (
                f" with shape {tuple(batch_meta.shape)}"
                if isinstance(batch_meta, torch.Tensor)
                else ""
            )
            raise ValueError(
                "Expected batch_meta to be a non-empty 2D torch.Tensor of shape (B, 3), "
                f"got {type(batch_meta).__name__}{shape_info}."
            )

        batch_means = (
            batch_meta.detach().to(device="cpu", dtype=torch.float64).mean(dim=0)
        )
        if not torch.isfinite(batch_means).all():
            raise ValueError(
                "FedEDAClient._local_objective received non-finite values in batch_meta."
            )
        p_bar = float(batch_means[0].item())
        sigma_bar = float(batch_means[1].item())
        size_bar = float(batch_means[2].item())

        bounds = self._global_bounds
        alpha_p = _compute_alpha(p_bar, bounds.p_min, bounds.p_max, self.eps)
        alpha_sigma = _compute_alpha(
            sigma_bar, bounds.sigma_min, bounds.sigma_max, self.eps
        )
        alpha_size = _compute_alpha(
            size_bar,
            bounds.circuit_size_min,
            bounds.circuit_size_max,
            self.eps,
        )
        reg_coeff = (
            alpha_size * self.gamma_size
            + alpha_sigma * self.gamma_sigma
            + alpha_p * self.gamma_p
        )

        trainable = _trainable(model)
        if len(trainable) != len(self._global_params):
            raise RuntimeError(
                "Global parameter snapshot length mismatch "
                f"({len(self._global_params)} vs {len(trainable)} trainable parameters). "
                "Ensure _begin_local_update() ran before _local_objective()."
            )
        if trainable:
            sq_dist = torch.stack(
                [(p - g).pow(2).sum() for p, g in zip(trainable, self._global_params)]
            ).sum()
        else:
            sq_dist = torch.zeros((), device=task_loss.device, dtype=task_loss.dtype)
        reg_loss = reg_coeff * sq_dist

        self._reg_terms.append(reg_loss.detach())
        self._alpha_p_terms.append(alpha_p)
        self._alpha_sigma_terms.append(alpha_sigma)
        self._alpha_size_terms.append(alpha_size)
        self._reg_coeff_terms.append(reg_coeff)

        return task_loss + reg_loss

    def local_update(
        self, global_state: StateDict
    ) -> Tuple[StateDict, ClientMetrics]:
        try:
            new_state, metrics = super().local_update(global_state)
            metrics["eda_reg_loss"] = (
                float(torch.stack(self._reg_terms).mean().item())
                if self._reg_terms
                else float("nan")
            )
            metrics["alpha_p"] = (
                sum(self._alpha_p_terms) / len(self._alpha_p_terms)
                if self._alpha_p_terms
                else float("nan")
            )
            metrics["alpha_sigma"] = (
                sum(self._alpha_sigma_terms) / len(self._alpha_sigma_terms)
                if self._alpha_sigma_terms
                else float("nan")
            )
            metrics["alpha_circuit_size"] = (
                sum(self._alpha_size_terms) / len(self._alpha_size_terms)
                if self._alpha_size_terms
                else float("nan")
            )
            metrics["eda_reg_coeff"] = (
                sum(self._reg_coeff_terms) / len(self._reg_coeff_terms)
                if self._reg_coeff_terms
                else float("nan")
            )
        finally:
            self._global_params = []
            self._reg_terms = []
            self._alpha_p_terms = []
            self._alpha_sigma_terms = []
            self._alpha_size_terms = []
            self._reg_coeff_terms = []

        return new_state, metrics
