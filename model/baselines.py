"""Probability-only benchmarks: constant, market price, recalibration, diffusion.

The linear correction and the ordinary MLP are trained networks and live in
experiment B0 (``experiments/definitions.py``).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from data_pipeline.dataset import ContractDataset, Preprocessor
from data_pipeline.reference import clip_probability, diffusion_benchmark, logit


def fit_recalibration(p0: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(α, β) of σ(α z⁰ + β), unpenalized maximum likelihood on training data."""
    model = LogisticRegression(C=np.inf, max_iter=1000).fit(logit(p0)[:, None], y)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def probability_benchmarks(
    dataset: ContractDataset, train: np.ndarray, index: np.ndarray
) -> dict[str, np.ndarray]:
    """Predictions for ``index``; every benchmark is fitted on ``train`` only."""
    preprocessor = Preprocessor.fit(dataset, train)
    p0_train, _ = preprocessor.reference(dataset, train)
    p0, _ = preprocessor.reference(dataset, index)
    alpha, beta = fit_recalibration(p0_train, dataset.y[train])
    return {
        "Constant": clip_probability(np.full(len(index), preprocessor.train_up_rate)),
        "Reference probability": p0,
        "Recalibrated reference": clip_probability(
            1 / (1 + np.exp(-(alpha * logit(p0) + beta)))
        ),
        "Diffusion benchmark": diffusion_benchmark(
            dataset.diffusion[index], preprocessor.train_up_rate
        ),
    }
