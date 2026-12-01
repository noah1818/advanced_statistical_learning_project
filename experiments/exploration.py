"""Exploratory comparison of ideas OUTSIDE the prespecified protocol.

Rolling-origin evaluation on the train + validation period only; the test
period is cut off before anything is computed. Each fold trains on the past and
scores the next block. Networks stop early on the last quarter of their own
training past, so no scored contract influences its own model. Everything tried
is listed in ``IDEAS``: with many ideas the best one looks good partly by chance.

    python -m experiments.exploration
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import polars as pl
import torch
from joblib import Parallel, delayed
from scipy.optimize import minimize

import config
from config import TrainConfig
from data_pipeline import features as F
from data_pipeline.dataset import (
    ContractDataset, ModelInputs, Preprocessor, Standardizer, load_dataset, split_indices,
)
from data_pipeline.reference import clip_probability, diffusion_benchmark, logit
from training.metrics import block_bootstrap_mean, contract_losses
from training.trainer import train_mlp

N_FOLDS = 5
FIRST_TRAIN_FRACTION = 0.4
SEEDS = (0, 1, 2, 3, 4)
Predictor = Callable[[ContractDataset, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Idea:
    name: str
    predict: Predictor           # (dataset, train, test fold) -> probabilities
    step_s: int = config.DEFAULT_STEP_S
    aggregation: str = "last"


def rolling_folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding training window, consecutive scored blocks, purged boundary."""
    edges = np.linspace(round(FIRST_TRAIN_FRACTION * n), n, N_FOLDS + 1).round().astype(int)
    return [(np.arange(0, a - config.PURGE_CONTRACTS), np.arange(a, b))
            for a, b in zip(edges[:-1], edges[1:])]


# ------------------------------------------------------------ linear predictors
def offset_logistic(
    Z: np.ndarray, offset: np.ndarray, y: np.ndarray, l2: np.ndarray
) -> np.ndarray:
    """Penalized maximum likelihood of σ(offset + Z w); ``l2`` per coefficient."""
    def objective(w):
        eta = offset + Z @ w
        p = 1 / (1 + np.exp(-eta))
        value = np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(l2 * w**2)
        return value, Z.T @ (p - y) / len(y) + l2 * w
    return minimize(objective, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return clip_probability(1 / (1 + np.exp(-x)))


def reference_only(dataset, train, test):
    return Preprocessor.fit(dataset, train).reference(dataset, test)[0]


def recalibrated(l2: float) -> Predictor:
    """α z⁰ + β, shrunk towards α = 1, β = 0."""
    def predict(dataset, train, test):
        pre = Preprocessor.fit(dataset, train)
        a, b = (logit(pre.reference(dataset, i)[0]) for i in (train, test))
        w = offset_logistic(np.column_stack([a, np.ones(len(a))]), a, dataset.y[train],
                            np.full(2, l2))
        return _sigmoid(b + np.column_stack([b, np.ones(len(b))]) @ w)
    return predict


def market_plus_diffusion(l2: float) -> Predictor:
    """z⁰ plus a multiple of (z^dig - z⁰): lets the two references be blended."""
    def predict(dataset, train, test):
        pre = Preprocessor.fit(dataset, train)

        def columns(index):
            z = logit(pre.reference(dataset, index)[0])
            return z, (logit(diffusion_benchmark(dataset.diffusion[index], pre.train_up_rate)) - z)[:, None]
        (a, da), (b, db) = columns(train), columns(test)
        return _sigmoid(b + db @ offset_logistic(da, a, dataset.y[train], np.full(1, l2)))
    return predict


def ridge_correction(l2: float) -> Predictor:
    """z⁰ + wᵀX on the full grid with an explicit L2 penalty (no early stopping)."""
    def predict(dataset, train, test):
        pre = Preprocessor.fit(dataset, train)
        a, b = pre.transform(dataset, train), pre.transform(dataset, test)
        w = offset_logistic(a.X, a.reference_logit, a.y, np.full(a.X.shape[1], l2))
        return _sigmoid(b.reference_logit + b.X @ w)
    return predict


# ------------------------------------------------------------ compact features
def compact_features(dataset: ContractDataset) -> np.ndarray:
    """Ten summaries instead of the flattened grid. All use data up to τ."""
    def column(name):
        return dataset.X[:, :, F.FEATURE_NAMES.index(name)].astype(np.float64)
    spot, up = column("spot_rel_strike"), column("up_mid")
    half = spot.shape[1] // 2
    seen = spot[:, 1:]                       # the strike is unknown at j = 0
    volatility = np.sqrt(np.nanmean(np.diff(seen, axis=1) ** 2, axis=1) / dataset.step_s)
    return np.column_stack([
        spot[:, -1], spot[:, -1] - spot[:, half], up[:, -1] - up[:, half], up[:, -1] - up[:, 0],
        volatility, spot[:, -1] / np.maximum(volatility, config.VOLATILITY_FLOOR),
        column("up_spread")[:, -1], column("up_imbalance")[:, -1], column("spot_imbalance")[:, -1],
        column("up_log_volume").mean(axis=1),
    ])


def compact_inputs(dataset, train, *indices) -> list[ModelInputs]:
    pre = Preprocessor.fit(dataset, train)
    raw = compact_features(dataset)
    standardizer = Standardizer.fit(raw[train])
    return [ModelInputs(standardizer.transform(raw[i]),
                        logit(pre.reference(dataset, i)[0]).astype(np.float32), dataset.y[i])
            for i in indices]


def ridge_compact(l2: float) -> Predictor:
    def predict(dataset, train, test):
        a, b = compact_inputs(dataset, train, train, test)
        w = offset_logistic(a.X, a.reference_logit, a.y, np.full(a.X.shape[1], l2))
        return _sigmoid(b.reference_logit + b.X @ w)
    return predict


# -------------------------------------------------------------------- networks
def network(train_config: TrainConfig, compact: bool = False, ensemble: bool = False) -> Predictor:
    """Seeds are scored individually (2-D result) or averaged (``ensemble``)."""
    def predict(dataset, train, test):
        torch.set_num_threads(1)
        cut = round(0.75 * len(train))
        fit, stop = train[: cut - config.PURGE_CONTRACTS], train[cut:]
        if compact:
            parts = compact_inputs(dataset, fit, fit, stop, test)
        else:
            pre = Preprocessor.fit(dataset, fit)
            parts = [pre.transform(dataset, i) for i in (fit, stop, test)]
        p = []
        for seed in SEEDS:
            model = train_mlp(parts[0], parts[1], train_config, seed, "cpu").model
            p.append(model.predict(torch.from_numpy(parts[2].X),
                                   torch.from_numpy(parts[2].reference_logit))[0].numpy())
        return np.mean(p, axis=0) if ensemble else np.array(p)
    return predict


BASE = TrainConfig()
LINEAR = replace(BASE, hidden_widths=(), max_epochs=2000)
IDEAS = (
    Idea("reference p0", reference_only),
    *(Idea(f"recalibrated reference, l2={v:g}", recalibrated(v)) for v in (0, 0.1)),
    *(Idea(f"market + diffusion blend, l2={v:g}", market_plus_diffusion(v)) for v in (0.01, 0.1)),
    *(Idea(f"ridge correction full grid, l2={v:g}", ridge_correction(v)) for v in (0.1, 1, 10)),
    *(Idea(f"ridge correction compact, l2={v:g}", ridge_compact(v)) for v in (0.01, 0.1, 1)),
    Idea("linear correction (AdamW)", network(LINEAR)),
    Idea("residual MLP (baseline)", network(BASE)),
    Idea("residual MLP, seed ensemble", network(BASE, ensemble=True)),
    Idea("residual MLP, weight decay 1", network(replace(BASE, weight_decay=1.0))),
    Idea("residual MLP, weight decay 10", network(replace(BASE, weight_decay=10.0))),
    Idea("residual MLP, dropout 0.5", network(replace(BASE, dropout=0.5))),
    Idea("residual MLP, SAM 0.1", network(replace(BASE, sam_rho=0.1))),
    Idea("residual MLP, compact features", network(BASE, compact=True)),
    Idea("residual MLP 16, compact, dropout 0.3",
         network(replace(BASE, hidden_widths=(16,), dropout=0.3), compact=True)),
    Idea("residual MLP, compact, seed ensemble", network(BASE, compact=True, ensemble=True)),
    Idea("residual MLP, h=1", network(replace(BASE, step_s=1)), 1),
    *(Idea(f"residual MLP, h={h} {how}, lr={lr:g}",
           network(replace(BASE, learning_rate=lr)), h, how)
      for h in (10, 30, 60) for how in config.AGGREGATIONS for lr in (1e-3, 3e-2)),
    *(Idea(f"ridge correction, h={h} {how}, l2=1", ridge_correction(1), h, how)
      for h in (10, 30, 60) for how in config.AGGREGATIONS),
    Idea("residual MLP, h=30 mean, lr=0.03, SAM 0.025",
         network(replace(BASE, learning_rate=3e-2, sam_rho=0.025)), 30, "mean"),
    Idea("residual MLP, h=30 mean, lr=0.03, dropout 0.5",
         network(replace(BASE, learning_rate=3e-2, dropout=0.5)), 30, "mean"),
    Idea("ordinary MLP", network(replace(BASE, market_residual=False))),
)


def development_set(step_s: int, cutoff_s: int = config.CUTOFF_S,
                    aggregation: str = "last") -> tuple[ContractDataset, np.ndarray]:
    """Dataset truncated BEFORE the test period."""
    dataset = load_dataset(step_s, cutoff_s, aggregation)
    end = split_indices(dataset.window_start_ms)["validation"][-1] + 1
    arrays = ("X", "y", "window_start_ms", "density", "market_up_mid", "market_usable", "diffusion")
    return replace(dataset, **{name: getattr(dataset, name)[:end] for name in arrays}), end


def evaluate(idea: Idea) -> tuple[str, np.ndarray]:
    """Out-of-fold loss per contract (mean over seeds for networks)."""
    dataset, end = development_set(idea.step_s, aggregation=idea.aggregation)
    losses = []
    for train, test in rolling_folds(end):
        p = np.atleast_2d(idea.predict(dataset, train, test))
        losses.append(np.mean([contract_losses(row, dataset.y[test]) for row in p], axis=0))
    return idea.name, np.concatenate(losses)


def run(n_jobs: int = -1) -> pl.DataFrame:
    results = dict(Parallel(n_jobs=n_jobs)(delayed(evaluate)(idea) for idea in IDEAS))
    reference = results["reference p0"]
    rows = []
    for name, losses in results.items():
        delta, low, high = block_bootstrap_mean(losses - reference)
        rows.append({"idea": name, "n": len(losses), "bce": float(losses.mean()),
                     "delta_vs_reference": delta, "low": low, "high": high})
    return pl.DataFrame(rows).sort("bce")


if __name__ == "__main__":
    table = run()
    path = config.RESULTS_DIR / "exploration.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(path)
    with pl.Config(tbl_rows=50, tbl_width_chars=160, fmt_str_lengths=60, float_precision=4):
        print(table)
