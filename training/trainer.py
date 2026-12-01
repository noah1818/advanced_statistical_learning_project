"""Training recipe of Section 3.3: AdamW or SAM, early stopping, one seed."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from config import TrainConfig
from data_pipeline.dataset import ModelInputs
from model.MLP import MLP, decay_parameter_groups
from model.SAM import SAM


EVALUATE_EVERY = 10        # steps between history entries in fixed-step runs


def resolve_device(device: str = "auto") -> torch.device:
    """'auto' = CUDA if present, else CPU.

    Apple's 'mps' must be requested explicitly: for networks this small the
    transfer overhead outweighs the gain.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


@dataclass
class TrainResult:
    model: MLP                          # best validation checkpoint, or last epoch
    best_epoch: int                     # epoch of that model; 0 = untrained
    epochs_run: int
    train_seconds: float                # wall time of optimization only
    gradient_evaluations: int           # deterministic cost measure (SAM: x2)
    history: dict[str, list[float]] = field(default_factory=dict)   # index = epoch


@dataclass(frozen=True)
class _Tensors:
    X: torch.Tensor
    z: torch.Tensor
    y: torch.Tensor

    @classmethod
    def load(cls, inputs: ModelInputs, device: torch.device) -> "_Tensors":
        return cls(*(torch.as_tensor(a, device=device)
                     for a in (inputs.X, inputs.reference_logit, inputs.y)))


@torch.no_grad()
def _bce(model: MLP, data: _Tensors) -> float:
    model.eval()
    return binary_cross_entropy_with_logits(model(data.X, data.z), data.y).item()


def train_mlp(
    train: ModelInputs, validation: ModelInputs, train_config: TrainConfig, seed: int,
    device: str = "auto",
) -> TrainResult:
    """Fit one network. The test set is deliberately not an argument.

    ``history`` holds the BCE WITHOUT dropout, so training and validation are
    comparable. Epoch 0 is the untrained network. It is an eligible checkpoint:
    for the market-residual network it equals the reference p⁰, so training
    that only hurts validation BCE falls back to the reference.

    With ``fixed_steps`` the network takes exactly that many optimizer updates and
    the last model is kept; ``max_epochs`` and ``patience`` are ignored and
    validation data only monitor the run. Steps, unlike epochs, mean the same
    amount of training for every training-set size. ``history`` then has one
    entry per ``EVALUATE_EVERY`` steps, starting with the untrained network.
    """
    torch_device = resolve_device(device)
    torch.manual_seed(seed)
    # Shuffling uses its own generator: runs sharing a seed see the same batches
    # whatever the dropout rate or the SAM radius.
    shuffle = torch.Generator().manual_seed(seed)
    data, held_out = _Tensors.load(train, torch_device), _Tensors.load(validation, torch_device)

    model = MLP(data.X.shape[1], train_config.hidden_widths, train_config.dropout,
                train_config.market_residual, train_config.dropout_kind).to(torch_device)
    optimizer = torch.optim.AdamW(
        decay_parameter_groups(model, train_config.weight_decay), lr=train_config.learning_rate
    )
    sam = (SAM(optimizer, model.correction_parameters(), train_config.sam_rho)
           if train_config.sam_rho > 0 else None)
    if sam is not None and train_config.dropout > 0:
        raise ValueError("SAM is compared with dropout disabled (Section 4.2)")

    def snapshot() -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    history = {"train_bce": [_bce(model, data)], "validation_bce": [_bce(model, held_out)]}
    best_bce, best_epoch, best_state = history["validation_bce"][0], 0, snapshot()
    gradient_evaluations, train_seconds, epoch = 0, 0.0, 0

    def update(batch: torch.Tensor) -> int:
        """One optimizer update; returns the number of gradient evaluations."""
        X, z, y = data.X[batch], data.z[batch], data.y[batch]

        def batch_loss() -> torch.Tensor:
            return binary_cross_entropy_with_logits(model(X, z), y)

        if sam is not None:
            sam.step(batch_loss)
            return 2
        optimizer.zero_grad(set_to_none=True)
        batch_loss().backward()
        optimizer.step()
        return 1

    def epoch_batches() -> tuple[torch.Tensor, ...]:
        order = torch.randperm(len(data.y), generator=shuffle).to(torch_device)
        return order.split(train_config.batch_size)

    if train_config.fixed_steps is not None:
        step, batches = 0, []
        while step < train_config.fixed_steps:
            started = time.perf_counter()
            model.train()
            for _ in range(min(EVALUATE_EVERY, train_config.fixed_steps - step)):
                if not batches:
                    batches, epoch = list(epoch_batches()), epoch + 1
                gradient_evaluations += update(batches.pop(0))
                step += 1
            if torch_device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds += time.perf_counter() - started
            history["train_bce"].append(_bce(model, data))
            history["validation_bce"].append(_bce(model, held_out))
        return TrainResult(model.cpu(), epoch, epoch, train_seconds, gradient_evaluations, history)

    for epoch in range(1, train_config.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        for batch in epoch_batches():
            gradient_evaluations += update(batch)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - started

        history["train_bce"].append(_bce(model, data))
        validation_bce = _bce(model, held_out)
        history["validation_bce"].append(validation_bce)
        if validation_bce < best_bce:
            best_bce, best_epoch, best_state = validation_bce, epoch, snapshot()
        elif epoch - best_epoch >= train_config.patience:
            break

    model.load_state_dict(best_state)
    return TrainResult(model.cpu(), best_epoch, epoch, train_seconds, gradient_evaluations, history)
