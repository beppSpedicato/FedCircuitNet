"""FedAvg strategy package (McMahan et al. 2017).

Re-exports the concrete :class:`FedAvgStrategy` and its helpers, and
provides a config-driven factory :func:`build_fedavg` that is registered
with :mod:`federated.strategies` so a Hydra config can select it via
``strategy.type: fedavg``.
"""

from typing import Any, Dict, Optional

from .aggregation import WeightedAverageAggregator
from .client import DEFAULT_WEIGHT_DECAY, FedAvgClient
from .strategy import FedAvgStrategy
from utils.device import resolve_device


def fedavg_kwargs(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Parse the :class:`FedAvgStrategy` constructor kwargs from config blocks.

    Shared with strategies that subclass :class:`FedAvgStrategy` (FedProx,
    FedEDA, ...) so every strategy reads the common keys identically.

    Args:
        strategy_cfg: Contents of the ``strategy`` config block minus its
            ``type`` field.  Expected keys: ``local_epochs``,
            ``learning_rate``, ``batch_size``, and the optional
            ``round_clients`` (default 10) and ``weight_decay`` (default
            :data:`DEFAULT_WEIGHT_DECAY`, ``1e-4``).  Loss configuration
            lives in the ``model`` block and local optimisation always
            uses AdamW with ``CosineRestartLr``.
        runtime_cfg: Contents of the ``runtime`` block (``cpu`` / ``gpu``
            / ``gpu_id`` as in ``code_examples/CircuitNet/drc_prediction/train.py``,
            plus ``num_workers``, ``shuffle``, ``seed``).
    """
    if "optimizer" in strategy_cfg or "momentum" in strategy_cfg:
        raise ValueError(
            "SGD/optimizer selection has been removed; strategies always use "
            "AdamW with CosineRestartLr. Remove 'optimizer' and 'momentum' "
            "from the strategy config."
        )
    if any(
        k in strategy_cfg
        for k in (
            "loss_type",
            "biased_loss_s",
            "biased_loss_b",
            "loss_weight",
            "reduction",
            "sample_wise",
        )
    ):
        raise ValueError(
            "Loss configuration has moved from 'strategy' to 'model'. "
            "Move 'loss_type' (and any biased_loss_* keys) into the 'model' "
            "config block."
        )

    round_clients = strategy_cfg.get("round_clients", 10)
    weight_decay = strategy_cfg.get("weight_decay")

    return dict(
        local_epochs=int(strategy_cfg["local_epochs"]),
        learning_rate=float(strategy_cfg["learning_rate"]),
        batch_size=int(strategy_cfg["batch_size"]),
        weight_decay=DEFAULT_WEIGHT_DECAY if weight_decay is None else float(weight_decay),
        device=resolve_device(runtime_cfg),
        num_workers=int(runtime_cfg.get("num_workers", 0)),
        shuffle=bool(runtime_cfg.get("shuffle", True)),
        round_clients=None if round_clients is None else int(round_clients),
        seed=runtime_cfg.get("seed"),
    )


def build_fedavg(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
    data_cfg: Optional[Dict[str, Any]] = None,
) -> FedAvgStrategy:
    """Instantiate a :class:`FedAvgStrategy` from resolved config blocks.

    See :func:`fedavg_kwargs` for the keys read.
    """
    return FedAvgStrategy(**fedavg_kwargs(strategy_cfg, runtime_cfg))


__all__ = [
    "FedAvgClient",
    "FedAvgStrategy",
    "WeightedAverageAggregator",
    "build_fedavg",
    "fedavg_kwargs",
]
