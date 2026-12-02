"""Evaluation metrics: BCE, Brier score, reliability, block bootstrap, reality check."""

from __future__ import annotations

import numpy as np

_EPS = 1e-7   # avoids log(0) for quoted probabilities


def contract_losses(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log loss ℓ(p̂_k, Y_k), one value per contract."""
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def binary_cross_entropy(p: np.ndarray, y: np.ndarray) -> float:
    return float(contract_losses(p, y).mean())


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Brier score: mean squared error of the probabilities."""
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Mean prediction, observed frequency and count per equal-width bin."""
    bins = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    used = np.unique(bins)
    return {
        "mean_prediction": np.array([p[bins == b].mean() for b in used]),
        "observed_frequency": np.array([y[bins == b].mean() for b in used]),
        "count": np.array([(bins == b).sum() for b in used]),
    }


def block_bootstrap_mean(
    values: np.ndarray, members: np.ndarray | None = None, block_length: int = 12,
    n_resamples: int = 2000, level: float = 0.95, seed: int = 0,
) -> tuple[float, float, float]:
    """Mean with a moving-block bootstrap interval.

    ``values`` are per-contract quantities in chronological order, e.g. loss
    differences to the baseline. Blocks of one hour (12 contracts) respect the
    dependence between consecutive rounds. ``members`` restricts
    the mean to a subgroup (e.g. a density group) while blocks are still drawn
    from the full period. Returns NaN bounds if fewer than three blocks or
    fewer than ``block_length`` group members are available.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.ones(len(values)) if members is None else np.asarray(members, dtype=np.float64)
    n = len(values)
    if weights.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float((values * weights).sum() / weights.sum())
    if n < 3 * block_length or weights.sum() < block_length:
        return mean, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=(n_resamples, n_blocks))
    index = (starts[:, :, None] + np.arange(block_length)).reshape(n_resamples, -1)[:, :n]
    totals = weights[index].sum(axis=1)
    drawn = totals > 0               # a resample may miss a small group entirely
    means = (values * weights)[index].sum(axis=1)[drawn] / totals[drawn]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return mean, float(low), float(high)


def reality_check(gain: np.ndarray, block: int = 12, n_resamples: int = 2000, seed: int = 0) -> float:
    """p-value that the best of many settings beats the market only by chance.

    ``gain`` (settings x contracts) = market loss - model loss. Moving-block
    bootstrap of the maximum of the centred means (White's reality check).
    """
    n = gain.shape[1]
    means = gain.mean(axis=1)
    rng, exceed = np.random.default_rng(seed), 0
    for _ in range(n_resamples):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        index = (starts[:, None] + np.arange(block)).ravel()[:n]
        exceed += (gain[:, index].mean(axis=1) - means).max() >= means.max()
    return (exceed + 1) / (n_resamples + 1)
