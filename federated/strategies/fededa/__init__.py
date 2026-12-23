"""FedEDA strategy package.

Re-exports the FedEDA strategy, client, server, dataset, and metadata helpers,
and provides the config-driven factory :func:`build_fededa`, registered with
:mod:`federated.strategies` so a Hydra config selects it via
``strategy.type: fededa``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..fedavg import fedavg_kwargs
from .client import FedEDAClient
from .dataset import FedEDADataset
from .metadata import (
    CircuitMetadata,
    CircuitMetadataBounds,
    load_circuit_metadata_csv,
)
from .server import FedEDAServer
from .strategy import FedEDAStrategy


def build_fededa(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
    data_cfg: Optional[Dict[str, Any]] = None,
) -> FedEDAStrategy:
    """Instantiate a :class:`FedEDAStrategy` from resolved config blocks.

    Reads the shared FedAvg keys (see :func:`~federated.strategies.fedavg.fedavg_kwargs`),
    the required FedEDA regularization weights (``gamma_p``, ``gamma_sigma``,
    ``gamma_size``) plus optional ``eps`` (default ``1e-8``), and loads the
    per-design circuit metadata CSV from ``data_cfg["circuit_metadata_csv"]``.
    """
    csv_path = (data_cfg or {}).get("circuit_metadata_csv")
    if not csv_path or not str(csv_path).strip():
        raise ValueError(
            "strategy.type=fededa requires data.circuit_metadata_csv pointing "
            "to a CSV with columns: design_name, p, sigma, circuit_size."
        )

    required_keys = ("gamma_p", "gamma_sigma", "gamma_size")
    missing_keys = [
        k for k in required_keys if k not in strategy_cfg or strategy_cfg[k] is None
    ]
    if missing_keys:
        raise ValueError(
            f"strategy.type=fededa requires strategy keys {list(required_keys)}; "
            f"missing: {missing_keys}."
        )

    raw_eps = strategy_cfg.get("eps")
    eps = 1e-8 if raw_eps is None else float(raw_eps)
    base_kwargs = fedavg_kwargs(strategy_cfg, runtime_cfg)
    circuit_metadata = load_circuit_metadata_csv(str(csv_path))

    return FedEDAStrategy(
        circuit_metadata=circuit_metadata,
        gamma_p=float(strategy_cfg["gamma_p"]),
        gamma_sigma=float(strategy_cfg["gamma_sigma"]),
        gamma_size=float(strategy_cfg["gamma_size"]),
        eps=eps,
        **base_kwargs,
    )


__all__ = [
    "CircuitMetadata",
    "CircuitMetadataBounds",
    "FedEDAClient",
    "FedEDADataset",
    "FedEDAServer",
    "FedEDAStrategy",
    "build_fededa",
    "load_circuit_metadata_csv",
]
