"""Do a binary spread or the microprice help? (rolling folds, never test data)

    python -m experiments.feature_comparison

Rule fixed before running: a change is adopted only if the paired block-bootstrap
interval of the residual MLP (h = 10) against the current features lies below 0.

With the size-weighted mid (microprice) m* = (ask * bid size + bid * ask size) /
(bid size + ask size), we have m* - mid = spread / 2 * imbalance. All variants can
therefore be derived from the stored previous-tick features.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
from joblib import Parallel, delayed

import config
from data_pipeline import features as F
from data_pipeline.dataset import ContractDataset
from experiments import exploration as X
from training.metrics import block_bootstrap_mean, contract_losses


def _column(dataset: ContractDataset, name: str) -> np.ndarray:
    return dataset.X[:, :, F.FEATURE_NAMES.index(name)]


def _micro_offset(dataset: ContractDataset) -> np.ndarray:
    return _column(dataset, "up_spread") / 2 * _column(dataset, "up_imbalance")


def _binary_spread(dataset: ContractDataset) -> ContractDataset:
    X_new = dataset.X.copy()
    spread = _column(dataset, "up_spread")
    X_new[:, :, F.FEATURE_NAMES.index("up_spread")] = np.where(
        np.isfinite(spread), spread > 1.5 * config.TICK, np.nan)
    return replace(dataset, X=X_new)


def _no_spread(dataset: ContractDataset) -> ContractDataset:
    return replace(dataset, X=np.delete(dataset.X, F.FEATURE_NAMES.index("up_spread"), axis=2))


def _add_microprice(dataset: ContractDataset) -> ContractDataset:
    return replace(dataset, X=np.concatenate([dataset.X, _micro_offset(dataset)[:, :, None]], axis=2))


def _microprice_reference(dataset: ContractDataset) -> ContractDataset:
    """p⁰ from the microprice at τ instead of the midquote."""
    offset = np.nan_to_num(_micro_offset(dataset)[:, -1])
    return replace(dataset, market_up_mid=dataset.market_up_mid + offset)


VARIANTS = {
    "current features": lambda d: d,
    "binary spread": _binary_spread,
    "no spread": _no_spread,
    "microprice as feature": _add_microprice,
    "binary spread + microprice": lambda d: _binary_spread(_add_microprice(d)),
    "microprice as reference p0": _microprice_reference,
}
MODELS = {
    "reference only": X.reference_only,
    "residual MLP": X.network(X.BASE),
    "ridge correction, l2=10": X.ridge_correction(10),
    "ridge correction, l2=1": X.ridge_correction(1),
}


def evaluate(variant: str, model: str, step_s: int) -> np.ndarray:
    dataset, end = X.development_set(step_s)
    dataset = VARIANTS[variant](dataset)
    losses = []
    for train, test in X.rolling_folds(end):
        p = np.atleast_2d(MODELS[model](dataset, train, test))
        losses.append(np.mean([contract_losses(row, dataset.y[test]) for row in p], axis=0))
    return np.concatenate(losses)


def run() -> pl.DataFrame:
    jobs = [(v, m, h) for h in (10, 2) for m in MODELS for v in VARIANTS]
    losses = dict(zip(jobs, Parallel(n_jobs=-1)(delayed(evaluate)(*job) for job in jobs)))
    rows = []
    for variant, model, h in jobs:
        delta, low, high = block_bootstrap_mean(
            losses[variant, model, h] - losses["current features", model, h])
        rows.append({"h": h, "model": model, "variant": variant,
                     "bce": float(losses[variant, model, h].mean()),
                     "delta_vs_current": delta, "low": low, "high": high})
    return pl.DataFrame(rows)


if __name__ == "__main__":
    table = run()
    table.write_csv(config.RESULTS_DIR / "feature_comparison.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=140, float_precision=5, fmt_str_lengths=40):
        print(table)
