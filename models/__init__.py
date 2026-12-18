# Copyright 2022 CircuitNet. All rights reserved.

from typing import Any, Callable, Dict
import torch.nn as nn
from .routenet import RouteNet
from .routenet_groupnorm import RouteNetGroupNorm
import torch
from torch.utils.data import DataLoader
from utils.device import features_to_device, resolve_device
from utils.losses import build_loss
from utils.metrics import build_metric

MODEL_REGISTRY: Dict[str, type] = {
    "RouteNet": RouteNet,
    "RouteNetGroupNorm": RouteNetGroupNorm,
}

def _attach_loss(
    model: nn.Module,
    model_cfg: Dict[str, Any],
    required: bool = True,
) -> nn.Module:
    """Attach the model-level loss function configured under ``model_cfg``."""
    loss_type = model_cfg.get("loss_type")
    if loss_type is None:
        if required:
            raise ValueError(
                "model config must specify 'loss_type' "
                "(e.g. BiasedMSELoss, MSELoss, L1Loss)."
            )
        model.loss_fn = None
        model.loss_type = None
        return model

    loss_fn = build_loss(dict(model_cfg))
    model.loss_fn = loss_fn
    model.loss_type = str(loss_type)
    return model


def evaluate_global_model(
    model: nn.Module,
    loader: DataLoader,
    runtime_cfg: Dict[str, Any],
    strategy_cfg: Dict[str, Any]
) -> Dict[str, float]:
    """Return pixel MSE + optional ROC-AUC / PR-AUC on the eval loader."""

    model.eval()
    loss_fn = getattr(model, "loss_fn", None)
    if loss_fn is None:
        raise ValueError(
            "Model has no `loss_fn` attached. Configure `model.loss_type` "
            "so `_build_model_fn` / `load_model` attaches the model-level loss."
        )
    metrics = {k: build_metric(k) for k in strategy_cfg['eval_metric']}
    avg_metrics = {k: 0.0 for k in metrics.keys()}
    avg_loss = 0.0
    n = 0

    with torch.no_grad():
        for feature, label in loader:
            input, target = features_to_device(feature, label, runtime_cfg)

            prediction = model(input)
            avg_loss += loss_fn(prediction, target).item()

            pred_cpu = prediction.squeeze(1).detach().cpu()
            tgt_cpu = target.cpu()
            for name, fn in metrics.items():
                v = fn(tgt_cpu, pred_cpu)
                if v != 1:
                    avg_metrics[name] += float(v)

            n += 1
    if n > 0:
        avg_loss /= n
        for k in avg_metrics:
            avg_metrics[k] /= n
    
    model.train()
    return avg_loss, avg_metrics

def _build_model_fn(model_cfg: Dict[str, Any]) -> Callable[[], nn.Module]:
    mtype = model_cfg["type"]
    if mtype not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model.type={mtype!r}; known: {list(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[mtype]
    in_channels = int(model_cfg["in_channels"])
    out_channels = int(model_cfg["out_channels"])

    loss_cfg = dict(model_cfg)
    if loss_cfg.get("loss_type") is None:
        raise ValueError(
            "model config must specify 'loss_type' "
            "(e.g. BiasedMSELoss, MSELoss, L1Loss)."
        )
    # Eagerly validate loss_type and loss hyperparameters so misconfigs fail fast.
    build_loss(dict(loss_cfg))

    def _make() -> nn.Module:
        model = cls(in_channels=in_channels, out_channels=out_channels)
        model.init_weights()
        return _attach_loss(model, loss_cfg, required=True)

    return _make

def load_model(
    model_cfg: Dict[str, Any],
    checkpoint: str,
    device: torch.device,
) -> torch.nn.Module:
    mtype = model_cfg["type"]
    if mtype not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model.type={mtype!r}; known: {list(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[mtype]
    model = cls(
        in_channels=int(model_cfg["in_channels"]),
        out_channels=int(model_cfg["out_channels"]),
    )

    ckpt = torch.load(checkpoint, map_location="cpu")
    state = (
        ckpt["state_dict"]
        if isinstance(ckpt, dict) and "state_dict" in ckpt
        else ckpt
    )
    model.load_state_dict(state)
    _attach_loss(model, model_cfg, required=False)
    model.to(device)
    return model

__all__ = ['RouteNet', 'RouteNetGroupNorm', '_build_model_fn', 'evaluate_global_model', 'load_model']