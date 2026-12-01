"""What does a finer or coarser sampling step h change? (rolling folds, never test data)

    python -m experiments.sampling_comparison

1. Information: how often does the sampled state change between grid points?
2. Diffusion benchmark (Eq. 9), whose volatility uses returns on the grid.
3. Residual MLP and ridge correction on the flattened grid (Eq. 6).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
from joblib import Parallel, delayed

import config
from config import TrainConfig
from data_pipeline import features as F
from data_pipeline import reference as R
from data_pipeline.dataset import ContractDataset, load_contract_events
from data_pipeline.ingest import scan_events
from experiments import exploration as X
from training.metrics import block_bootstrap_mean, contract_losses

CUTOFF_MS = config.CUTOFF_S * 1000
MODEL_STEPS_MS = (10, 100, 1000, 10_000, 60_000)
INFO_STEPS_MS = (1, *MODEL_STEPS_MS)          # 1 ms: 1.3 million inputs, not modelled
BATCH = 24


def build() -> tuple[ContractDataset, dict, dict, pl.DataFrame]:
    """Features per step for the development set (train + validation)."""
    base, end = X.development_set(config.DEFAULT_STEP_S)
    contracts = {c["window_start_ms"]: c
                 for c in pl.read_parquet(config.DATASETS_DIR / "contracts.parquet").to_dicts()}
    starts = base.window_start_ms
    inputs = {h: np.empty((end, CUTOFF_MS // h + 1, F.N_FEATURES), np.float32) for h in MODEL_STEPS_MS}
    diffusion = {h: np.empty(end) for h in INFO_STEPS_MS}
    changed = {h: {"up": [], "spot": []} for h in INFO_STEPS_MS}
    for first in range(0, end, BATCH):
        batch = starts[first:first + BATCH]
        frame = (
            scan_events()
            .filter(pl.col("recv_ms").is_between(
                int(batch[0]) - config.CONTRACT_MS, int(batch[-1]) + CUTOFF_MS))
            .select("recv_ms", "row_id", "type", "venue", "market_id",
                    "bid", "ask", "bid_size", "ask_size", "size")
            .collect().sort("recv_ms", "row_id")
        )
        for k, start in enumerate(batch, start=first):
            events = load_contract_events(frame, contracts[int(start)], CUTOFF_MS)
            for h in INFO_STEPS_MS:
                grid = np.arange(0, CUTOFF_MS + 1, h, dtype=np.int64)
                diffusion[h][k] = R.diffusion_probability(events, grid)
                for venue, quotes in (("up", events.up_quotes), ("spot", events.spot_quotes)):
                    index = F.previous_tick_index(quotes.elapsed_ms, grid)
                    changed[h][venue].append(np.mean(np.diff(index) > 0))
                if h in inputs:
                    inputs[h][k] = F.build_features(events, grid)
    information = pl.DataFrame([
        {"h_ms": h, "grid_points": CUTOFF_MS // h + 1,
         "inputs": (CUTOFF_MS // h + 1) * F.N_FEATURES + 2,
         "share_steps_new_up_quote": float(np.mean(changed[h]["up"])),
         "share_steps_new_spot_quote": float(np.mean(changed[h]["spot"]))} for h in INFO_STEPS_MS])
    return base, inputs, diffusion, information


BASE = TrainConfig()
MODELS = {
    "residual MLP": X.network(BASE),
    "residual MLP, weight decay 30": X.network(replace(BASE, weight_decay=30.0)),
    "ridge correction, l2=10": X.ridge_correction(10),
    "ridge correction, l2=100": X.ridge_correction(100),
    "ridge correction, l2=1000": X.ridge_correction(1000),
}


def score(dataset: ContractDataset, predict) -> np.ndarray:
    losses = []
    for train, test in X.rolling_folds(len(dataset)):
        p = np.atleast_2d(predict(dataset, train, test))
        losses.append(np.mean([contract_losses(row, dataset.y[test]) for row in p], axis=0))
    return np.concatenate(losses)


def run() -> tuple[pl.DataFrame, pl.DataFrame]:
    base, inputs, diffusion, information = build()
    # The grids must reproduce the stored dataset exactly.
    assert np.array_equal(inputs[10_000], base.X, equal_nan=True)
    reference = score(base, X.reference_only)
    rows = [{"h_ms": None, "model": "market reference", "bce": float(reference.mean()),
             "delta_vs_market": 0.0, "low": 0.0, "high": 0.0}]

    def add(h: int, model: str, losses: np.ndarray) -> None:
        delta, low, high = block_bootstrap_mean(losses - reference)
        rows.append({"h_ms": h, "model": model, "bce": float(losses.mean()),
                     "delta_vs_market": delta, "low": low, "high": high})

    for h in INFO_STEPS_MS:
        folds = np.concatenate([t for _, t in X.rolling_folds(len(base))])
        add(h, "diffusion benchmark",
            contract_losses(R.clip_probability(diffusion[h][folds]), base.y[folds]))
    for h in MODEL_STEPS_MS:
        dataset = replace(base, X=inputs[h], diffusion=diffusion[h])
        # The finest grid needs about 1 GB per process.
        results = Parallel(n_jobs=2 if h <= 10 else 5)(
            delayed(score)(dataset, predict) for predict in MODELS.values())
        for name, losses in zip(MODELS, results):
            add(h, name, losses)
    return information, pl.DataFrame(rows, schema_overrides={"h_ms": pl.Int64})


if __name__ == "__main__":
    information, table = run()
    information.write_csv(config.RESULTS_DIR / "sampling_information.csv")
    table.write_csv(config.RESULTS_DIR / "sampling_comparison.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=150, float_precision=4, fmt_str_lengths=40):
        print(information)
        print(table)
