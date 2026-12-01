"""Market-residual and ordinary feed-forward networks (Section 3.1)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class StandardDropout(nn.Module):
    """Classical dropout: plain mask in training, scale by 1 - p at evaluation."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (torch.rand_like(x) >= self.p) if self.training else x * (1 - self.p)


# nn.Dropout is inverted dropout: it scales by 1 / (1 - p) during training (Eq. 16).
DROPOUT_LAYERS = {"inverted": nn.Dropout, "standard": StandardDropout}


class MLP(nn.Module):
    """``p̂ = σ(α z⁰ + β + g_θ(X))`` (Eqs. 10-11).

    ``forward`` returns LOGITS for the numerically stable BCE-with-logits loss.

    Parameters
    ----------
    input_dim : d.
    hidden_widths : n_1, ..., n_{L-1}; baseline (32, 16). ``()`` gives the
        linear correction ``g(X) = wᵀX``.
    dropout : p of Eq. 16, on the correction's hidden activations only.
    dropout_kind : "inverted" or "standard", see ``DROPOUT_LAYERS``.
    market_residual : True uses the reference logit z⁰. The output weights
        start at zero, α = 1 and β = 0, so initial predictions equal p⁰
        exactly. False gives the ordinary MLP benchmark ``σ(β + g_θ(X))`` with
        a Glorot-initialized output layer; z⁰ and α are then not used.
    """

    def __init__(
        self, input_dim: int, hidden_widths: Sequence[int] = (32, 16), dropout: float = 0.0,
        market_residual: bool = True, dropout_kind: str = "inverted",
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        self.market_residual = market_residual
        layers: list[nn.Module] = []
        width_in = input_dim
        for width_out in hidden_widths:
            layers += [nn.Linear(width_in, width_out), nn.ReLU()]
            if dropout > 0:
                layers.append(DROPOUT_LAYERS[dropout_kind](dropout))
            width_in = width_out
        self.hidden = nn.Sequential(*layers)
        # No output bias: β already supplies the intercept.
        self.output = nn.Linear(width_in, 1, bias=False)
        self.beta = nn.Parameter(torch.zeros(()))
        if market_residual:
            self.alpha = nn.Parameter(torch.ones(()))
        self._initialize()

    def _initialize(self) -> None:
        """He for ReLU layers; zero (residual) or Glorot (ordinary) output weights."""
        for module in self.hidden:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        if self.market_residual:
            nn.init.zeros_(self.output.weight)
        else:
            nn.init.xavier_normal_(self.output.weight)

    def correction(self, inputs: torch.Tensor) -> torch.Tensor:
        """g_θ(X)."""
        return self.output(self.hidden(inputs)).squeeze(-1)

    def forward(self, inputs: torch.Tensor, reference_logit: torch.Tensor) -> torch.Tensor:
        logits = self.beta + self.correction(inputs)
        return logits + self.alpha * reference_logit if self.market_residual else logits

    @torch.no_grad()
    def predict(
        self, inputs: torch.Tensor, reference_logit: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(p̂, g_θ)`` with dropout disabled."""
        was_training = self.training
        self.eval()
        probability = torch.sigmoid(self(inputs, reference_logit))
        correction = self.correction(inputs)
        self.train(was_training)
        return probability, correction

    def correction_parameters(self) -> list[nn.Parameter]:
        """θ: weights and biases of g_θ, without the calibration scalars α, β."""
        return [*self.hidden.parameters(), *self.output.parameters()]

    def parameter_count(self) -> int:
        """dim(ϑ) of Eq. 17."""
        return sum(p.numel() for p in self.parameters())


def decay_parameter_groups(model: MLP, weight_decay: float) -> list[dict]:
    """AdamW groups: only weight matrices decay, not biases, α or β (Section 4.1)."""
    weights = [p for p in model.parameters() if p.ndim == 2]
    others = [p for p in model.parameters() if p.ndim != 2]
    return [
        {"params": weights, "weight_decay": weight_decay},
        {"params": others, "weight_decay": 0.0},
    ]
