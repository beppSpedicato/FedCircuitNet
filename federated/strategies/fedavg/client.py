from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim

from ...base import ClientMetrics, FederatedClient, StateDict
from tqdm import tqdm
from utils import CosineRestartLr


OPTIMIZERS = ("adamw", "sgd")

# Used when ``weight_decay`` is not set.  1e-4 is the AdamW value FedAvg has
# always used; SGD defaults to none, i.e. the plain local step of the
# FedAvg / FedProx papers.
DEFAULT_WEIGHT_DECAY = {"adamw": 1e-4, "sgd": 0.0}


class FedAvgClient(FederatedClient):
    """Client that runs plain local SGD, as in McMahan et al. 2017.

    Corresponds to the ``ClientUpdate(k, w)`` routine of the FedAvg
    pseudo-code: load the broadcast weights, iterate ``E`` local epochs
    over minibatches of size ``B`` with learning rate ``eta``, return the
    updated weights.

    The minibatch size ``B`` is set by the ``DataLoader``'s ``batch_size``;
    passing a loader with ``batch_size=len(dataset)`` recovers the
    full-batch FedSGD special case.

    The local optimizer is ``"adamw"`` (betas 0.9 / 0.999) or ``"sgd"``;
    ``momentum`` is read by SGD only.  Strategies that change the local
    objective (FedProx, ...) subclass this and override
    :meth:`_begin_local_update` / :meth:`_local_objective` rather than
    re-implementing the loop.
    """

    def __init__(
        self,
        client_id: int,
        model_fn: Callable[[], nn.Module],
        data_loader: DataLoader,
        local_epochs: int,
        learning_rate: float,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device = torch.device("cpu"),
        optimizer: str = "adamw",
        momentum: float = 0.0,
        weight_decay: Optional[float] = None,
    ) -> None:
        if local_epochs < 1:
            raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer={optimizer!r}; known: {list(OPTIMIZERS)}")
        if momentum < 0:
            raise ValueError(f"momentum must be >= 0, got {momentum}")
        if weight_decay is None:
            weight_decay = DEFAULT_WEIGHT_DECAY[optimizer]
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

        self.client_id = client_id
        self.model_fn = model_fn
        self.data_loader = data_loader
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.loss_fn = loss_fn
        self.device = device
        self.optimizer = optimizer
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._num_samples = len(data_loader.dataset)

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def _build_optimizer(self, model: nn.Module) -> optim.Optimizer:
        if self.optimizer == "sgd":
            return optim.SGD(model.parameters(), lr=self.learning_rate, momentum=self.momentum, weight_decay=self.weight_decay)
        return optim.AdamW(model.parameters(), lr=self.learning_rate,  betas=(0.9, 0.999), weight_decay=self.weight_decay)

    def _begin_local_update(self, model: nn.Module) -> None:
        """Hook run once the broadcast weights are loaded, before the first step."""

    def _local_objective(self, model: nn.Module, task_loss: torch.Tensor) -> torch.Tensor:
        """Objective backpropagated at each local step.

        FedAvg minimises the task loss ``F_k`` as is.  ``train_loss`` always
        reports ``task_loss``, whatever this returns, so loss curves stay
        comparable across strategies.
        """
        return task_loss

    def local_update(
        self, global_state: StateDict
    ) -> Tuple[StateDict, ClientMetrics]:
        model = self.model_fn().to(self.device)
        model.load_state_dict(global_state)
        model.train()
        self._begin_local_update(model)

        optimizer = self._build_optimizer(model)
        cosine_lr = CosineRestartLr(self.learning_rate, [self.local_epochs], [1], 1e-7)
        cosine_lr.set_init_lr(optimizer)

        loss_sum = 0.0
        n_steps = 0

        def _batches():
            while True:
                yield from self.data_loader

        with tqdm(total=self.local_epochs) as bar:
            for inputs, targets in _batches():
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                regular_lr = cosine_lr.get_regular_lr(n_steps)
                cosine_lr._set_lr(optimizer, regular_lr)
                optimizer.zero_grad()
                loss = self.loss_fn(model(inputs), targets)
                loss_sum += float(loss.item())
                self._local_objective(model, loss).backward()
                optimizer.step()
                n_steps += 1
                bar.update(1)

                if n_steps % self.local_epochs == 0:
                    break

        new_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        metrics: ClientMetrics = {
            "train_loss": loss_sum / n_steps if n_steps > 0 else float("nan"),
            "num_local_steps": float(n_steps),
        }
        return new_state, metrics
