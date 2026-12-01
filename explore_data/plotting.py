"""Plot functions for explore_data/plot.ipynb.

Anything involving outcomes takes TRAINING contracts only, so that exploring
the data never informs decisions with validation or test labels (Section 3.2).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import config
from data_pipeline import features as F
from data_pipeline.dataset import ContractDataset, split_indices
from data_pipeline.ingest import scan_events
from plot_style import AQUA, BLUE, MUTED, ORANGE
from training.density import density_thresholds
from training.metrics import reliability_bins


def event_counts() -> pl.DataFrame:
    """Messages and receipt lag per venue and type."""
    lag = (pl.col("recv_ms") - pl.col("server_ms")).filter(pl.col("server_ms") > 0)
    return (
        scan_events().group_by("venue", "type")
        .agg(pl.len().alias("events"), lag.median().alias("median_lag_ms"),
             lag.quantile(0.99).alias("p99_lag_ms"))
        .sort("venue", "type").collect(engine="streaming")
    )


def plot_event_rate():
    """Messages per minute: gaps mean the recorder was down."""
    rate = (
        scan_events().group_by("venue", (pl.col("recv_ms") // 60_000).alias("minute"))
        .len().sort("minute").collect(engine="streaming")
    )
    figure, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    for axis, venue, title, color in zip(
        axes, ("predictfun", "binance_spot"), ("predict.fun", "Binance spot"), (BLUE, ORANGE)
    ):
        part = rate.filter(pl.col("venue") == venue)
        axis.plot(_utc(part["minute"] * 60_000), part["len"], color=color, linewidth=1)
        axis.set(title=f"{title}: messages per minute", ylim=(0, None))
    axes[-1].set_xlabel("receipt time (UTC)")
    return figure


def plot_contract(contract: dict, step_s: int = config.DEFAULT_STEP_S):
    """One contract: Up quotes and spot, with the sampled grid of Eq. 5."""
    start = contract["window_start_ms"]
    rows = (
        scan_events()
        .filter(pl.col("recv_ms").is_between(start - 20_000, start + config.CONTRACT_MS))
        .filter((pl.col("venue") == "binance_spot") | (pl.col("market_id") == contract["market_id"]))
        .sort("recv_ms", "row_id")
        .with_columns(((pl.col("recv_ms") - start) / 1000).alias("elapsed_s"))
        .collect()
    )
    up = rows.filter((pl.col("venue") == "predictfun") & (pl.col("type") == "bbo"))
    up = up.with_columns(
        pl.when(pl.col("ask_size") > 0).then(pl.col("ask")).otherwise(1.0).alias("ask")
    )
    spot = rows.filter((pl.col("venue") == "binance_spot") & (pl.col("type") == "bbo"))
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    axes[0].fill_between(up["elapsed_s"], up["bid"], up["ask"], step="post", color=BLUE, alpha=0.25,
                         linewidth=0, label="bid-ask")
    mid = ((up["bid"] + up["ask"]) / 2).to_numpy()
    axes[0].step(up["elapsed_s"], mid, where="post", color=BLUE, linewidth=1, label="Up mid")
    grid = F.make_grid_ms(config.CUTOFF_S, step_s)
    index = F.previous_tick_index(up["elapsed_s"].to_numpy() * 1000, grid)
    seen = index >= 0
    axes[0].plot(grid[seen] / 1000, mid[index[seen]], "o", color=ORANGE, markersize=5,
                 label=f"sampled state, h = {step_s} s")
    axes[0].set(title=f"Up token, market {contract['market_id']} (outcome: {contract['outcome']})",
                ylabel="price", ylim=(-0.02, 1.02))

    axes[1].plot(spot["elapsed_s"], (spot["bid"] + spot["ask"]) / 2, color=ORANGE, linewidth=1,
                 label="Binance mid")
    if contract["strike"] is not None:
        axes[1].axhline(contract["strike"], color=MUTED, linestyle="--", linewidth=1,
                        label="strike $c_k$")
    axes[1].set(title="BTC/USDT spot", xlabel="elapsed time t (s)", ylabel="USDT")
    for axis in axes:
        axis.axvline(0, color=MUTED, linewidth=0.8)
        axis.axvline(config.CUTOFF_S, color=MUTED, linestyle=":", linewidth=1.5,
                     label=r"cutoff $\tau$")
        axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_density(dataset: ContractDataset):
    """K_k over time with the training tertiles of Section 5.2."""
    splits = split_indices(dataset.window_start_ms)
    thresholds = density_thresholds(dataset.density[splits["train"]])
    figure, axis = plt.subplots(figsize=(9, 3.5))
    for (name, index), color, marker in zip(splits.items(), (BLUE, ORANGE, AQUA), "os^"):
        axis.plot(_utc(dataset.window_start_ms[index]), dataset.density[index], marker,
                  color=color, markersize=4, label=name)
    for value in thresholds:
        axis.axhline(value, color=MUTED, linestyle="--", linewidth=1)
    axis.set(title="Observation density $K_k$ (dashed: training tertiles)", xlabel="UTC",
             ylabel="events up to τ")
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_feature_paths(dataset: ContractDataset, names: tuple[str, ...]):
    """Mean feature path by outcome; TRAINING contracts only."""
    train = split_indices(dataset.window_start_ms)["train"]
    X, y = dataset.X[train], dataset.y[train]
    seconds = np.arange(X.shape[1]) * dataset.step_s
    figure, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2))
    for axis, name in zip(np.atleast_1d(axes), names):
        column = X[:, :, F.FEATURE_NAMES.index(name)]
        for label, color, text in ((1, BLUE, "Up"), (0, ORANGE, "Down")):
            # Columns that are missing everywhere (strike at t = 0) are skipped.
            own = column[y == label]
            ok = np.isfinite(own).any(axis=0)
            axis.plot(seconds[ok], np.nanmean(own[:, ok], axis=0), color=color, label=text)
        axis.set(title=name, xlabel="elapsed time (s)")
    np.atleast_1d(axes)[0].legend()
    return figure


def plot_market_calibration(dataset: ContractDataset, n_bins: int = 5):
    """Reliability of the market-implied price at τ; TRAINING contracts only."""
    train = split_indices(dataset.window_start_ms)["train"]
    train = train[dataset.market_usable[train]]
    bins = reliability_bins(dataset.market_up_mid[train], dataset.y[train], n_bins)
    figure, axis = plt.subplots(figsize=(4.5, 4.2))
    axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    axis.plot(bins["mean_prediction"], bins["observed_frequency"], "o-", color=BLUE)
    for x, f, n in zip(*bins.values()):
        axis.annotate(f"n={n}", (x, f), textcoords="offset points", xytext=(6, -12), color=MUTED)
    axis.set(title="Market-implied Up price at τ (train)", xlabel="Up mid",
             ylabel="observed frequency", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    return figure


def _utc(milliseconds) -> np.ndarray:
    return np.asarray(milliseconds).astype("datetime64[ms]")


def plot_references(dataset: ContractDataset):
    """Market against diffusion probability at τ (no outcomes involved)."""
    figure, axis = plt.subplots(figsize=(4.5, 4.2))
    axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    axis.plot(dataset.market_up_mid, dataset.diffusion, "o", color=BLUE, markersize=4, alpha=0.6)
    axis.set(title="Reference candidates at τ", xlabel="Up mid", ylabel="diffusion probability",
             xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    return figure
