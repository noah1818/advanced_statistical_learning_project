"""Sharpness-aware minimization around any base optimizer."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch


class SAM:
    """Two-pass SAM step. (i) gradient, (ii) step uphill by ε, (iii) gradient there, (iv) step back and update.

    Only ``perturbed_parameters`` (the correction parameters θ, biases
    included) are perturbed and enter the gradient norm. Everything else, in
    particular α and β, stays in place but receives the second-pass gradient.
    Weight decay stays decoupled inside the base AdamW step.
    """

    def __init__(
        self, base_optimizer: torch.optim.Optimizer,
        perturbed_parameters: Iterable[torch.Tensor], rho: float,
    ) -> None:
        if rho <= 0:
            raise ValueError("rho must be positive; use the base optimizer for rho = 0")
        self.base_optimizer = base_optimizer
        self.perturbed_parameters = list(perturbed_parameters)
        self.rho = rho

    def step(self, batch_loss: Callable[[], torch.Tensor]) -> torch.Tensor:
        """One update. ``batch_loss`` must evaluate the SAME mini-batch twice."""
        optimizer = self.base_optimizer
        # (i) g = gradient of the batch loss with respect to θ
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss()
        loss.backward()
        with torch.no_grad():
            perturbed = [p for p in self.perturbed_parameters if p.grad is not None]
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.grad) for p in perturbed])
            )
            # ε* is undefined for g = 0; the perturbation is then zero.
            scale = torch.where(norm > 0, self.rho / norm, torch.zeros_like(norm))
            originals = [p.detach().clone() for p in perturbed]
            # (ii) θ + ε*
            for p in perturbed:
                p.add_(p.grad * scale)
        # (iii) gradient for ALL parameters at the perturbed θ, same batch
        optimizer.zero_grad(set_to_none=True)
        batch_loss().backward()
        # (iv) restore θ exactly and pass the new gradient to AdamW
        with torch.no_grad():
            for p, original in zip(perturbed, originals):
                p.copy_(original)
        optimizer.step()
        return loss.detach()
