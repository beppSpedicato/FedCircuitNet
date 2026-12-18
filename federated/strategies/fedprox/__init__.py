"""FedProx strategy package (Li et al. 2020, arXiv 1812.06127).

Re-exports :class:`FedProxStrategy` and its client, and provides the
config-driven factory :func:`build_fedprox`, registered with
:mod:`federated.strategies` so a Hydra config selects it via
``strategy.type: fedprox``.  Aggregation is FedAvg's
:class:`~federated.strategies.fedavg.WeightedAverageAggregator`, inherited
from :class:`~federated.strategies.fedavg.FedAvgStrategy`.
"""

from typing import Any, Dict, Optional

from ..fedavg import fedavg_kwargs
from .client import FedProxClient
from .strategy import FedProxStrategy


def build_fedprox(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
    data_cfg: Optional[Dict[str, Any]] = None,
) -> FedProxStrategy:
    """Instantiate a :class:`FedProxStrategy` from resolved config blocks.

    Reads the FedAvg keys (see :func:`~federated.strategies.fedavg.fedavg_kwargs`)
    plus the required ``mu``, the proximal coefficient.
    """
    if "mu" not in strategy_cfg or strategy_cfg["mu"] is None:
        raise ValueError(
            "strategy.type=fedprox requires strategy.mu "
            "(proximal coefficient; 0 recovers FedAvg)."
        )
    return FedProxStrategy(
        mu=float(strategy_cfg["mu"]),
        **fedavg_kwargs(strategy_cfg, runtime_cfg),
    )


__all__ = [
    "FedProxClient",
    "FedProxStrategy",
    "build_fedprox",
]
