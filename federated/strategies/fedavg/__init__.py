"""FedAvg strategy package (McMahan et al. 2017).

Re-exports the concrete :class:`FedAvgStrategy` and its helpers, and
provides a config-driven factory :func:`build_fedavg` that is registered
with :mod:`federated.strategies` so a Hydra config can select it via
``strategy.type: fedavg``.
"""

from typing import Any, Dict

import torch.nn as nn

from .aggregation import WeightedAverageAggregator
from .client import FedAvgClient
from .strategy import FedAvgStrategy
from utils.device import resolve_device
from utils.losses import build_loss


def fedavg_kwargs(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Parse the :class:`FedAvgStrategy` constructor kwargs from config blocks.

    Shared with strategies that subclass :class:`FedAvgStrategy` (FedProx)
    so every strategy reads the common keys identically.

    Args:
        strategy_cfg: Contents of the ``strategy`` config block minus its
            ``type`` field.  Expected keys: ``local_epochs``,
            ``learning_rate``, ``batch_size``, ``loss_type``, and the
            optional ``round_clients`` (default 10), ``optimizer``
            (``adamw`` | ``sgd``, default ``adamw``), ``momentum`` (SGD
            only, default 0) and ``weight_decay`` (default 1e-4 for AdamW,
            0 for SGD).  ``loss_type`` is popped (see ``build_loss``).
        runtime_cfg: Contents of the ``runtime`` block (``cpu`` / ``gpu``
            / ``gpu_id`` as in ``code_examples/CircuitNet/drc_prediction/train.py``,
            plus , ``num_workers``, ``shuffle``, ``seed``).
    """
    loss_fn: nn.Module = build_loss(strategy_cfg)
    round_clients = strategy_cfg.get("round_clients", 10)
    weight_decay = strategy_cfg.get("weight_decay")

    return dict(
        local_epochs=int(strategy_cfg["local_epochs"]),
        learning_rate=float(strategy_cfg["learning_rate"]),
        batch_size=int(strategy_cfg["batch_size"]),
        loss_fn=loss_fn,
        optimizer=str(strategy_cfg.get("optimizer", "adamw")).lower(),
        momentum=float(strategy_cfg.get("momentum", 0.0)),
        weight_decay=None if weight_decay is None else float(weight_decay),
        device=resolve_device(runtime_cfg),
        num_workers=int(runtime_cfg.get("num_workers", 0)),
        shuffle=bool(runtime_cfg.get("shuffle", True)),
        round_clients=None if round_clients is None else int(round_clients),
        seed=runtime_cfg.get("seed"),
    )


def build_fedavg(
    strategy_cfg: Dict[str, Any],
    runtime_cfg: Dict[str, Any],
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
