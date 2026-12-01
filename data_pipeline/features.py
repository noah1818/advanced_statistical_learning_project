"""Feature map φ_h: irregular event history -> fixed-size input (Section 2.1).

Everything here is a pure function of events received by the cutoff τ. All
times are ``elapsed_ms`` = receipt time minus T_k; pre-open events are negative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Bump when the meaning of a feature changes: cached datasets then rebuild.
FEATURE_VERSION = 3

FEATURE_NAMES = (
    "up_mid",               # m^U (Eq. 7)
    "up_spread",            # spr^U (Eq. 7)
    "up_imbalance",         # I^U (Eq. 7)
    "up_one_sided",         # 1 if one side of the Up book is empty
    "up_missing",           # 1 if no usable Up quote was received yet
    "spot_rel_strike",      # m^S / c_k - 1
    "strike_missing",       # 1 until the strike is locally available
    "spot_imbalance",       # I^S
    "spot_missing",         # 1 if no Binance quote was received yet
    "up_log_volume",        # log(1 + V^U_j) (Eq. 8)
    "spot_log_volume",      # log(1 + V^S_j) (Eq. 8)
)
N_FEATURES = len(FEATURE_NAMES)   # q


@dataclass(frozen=True)
class Quotes:
    """BBO messages of one venue, ordered by receipt time then row order."""

    elapsed_ms: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray


@dataclass(frozen=True)
class Trades:
    elapsed_ms: np.ndarray
    size: np.ndarray


@dataclass(frozen=True)
class ContractEvents:
    """Observed history H_{τ,k} of one contract."""

    up_quotes: Quotes
    up_trades: Trades
    spot_quotes: Quotes
    spot_trades: Trades
    strike: float                  # NaN if never observed
    strike_elapsed_ms: float       # inf if never observed


def make_grid_ms(cutoff_s: int, step_s: int) -> np.ndarray:
    """u_j = j h for j = 0..N, with τ/h = N an integer."""
    if cutoff_s % step_s:
        raise ValueError(f"step {step_s}s does not divide cutoff {cutoff_s}s")
    return np.arange(0, cutoff_s + 1, step_s, dtype=np.int64) * 1000


def previous_tick_index(event_ms: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """ι_k(u_j) of Eq. 5 (0-based); -1 where nothing has been observed."""
    return np.searchsorted(event_ms, grid_ms, side="right") - 1


def _interval_mean(event_ms: np.ndarray, values: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """Time-weighted mean of a carried-forward value over (u_{j-1}, u_j].

    Only the observed part of an interval counts; NaN if nothing was observed.
    The interval at j = 0 is empty, so the previous-tick value is used there.
    Nothing after u_j enters entry j.
    """
    index = previous_tick_index(event_ms, grid_ms)
    last = np.where(index >= 0, values[np.maximum(index, 0)], np.nan) if len(values) else (
        np.full(len(grid_ms), np.nan))
    if len(values) == 0:
        return last
    observed = np.isfinite(values)
    duration = np.diff(event_ms).astype(float)
    filled = np.where(observed, values, 0.0)

    def integral(height: np.ndarray) -> np.ndarray:
        """Integral of the step function from the first event to each grid point."""
        before = np.concatenate([[0.0], np.cumsum(height[:-1] * duration)])
        at = np.maximum(index, 0)
        return np.where(index >= 0, before[at] + height[at] * (grid_ms - event_ms[at]), 0.0)

    area, time = np.diff(integral(filled)), np.diff(integral(observed.astype(float)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(time > 0, area / time, last[1:])
    return np.concatenate([last[:1], mean])


def quote_features(
    quotes: Quotes, grid_ms: np.ndarray, bounded: bool, aggregation: str = "last"
) -> dict[str, np.ndarray]:
    """Mid, spread, imbalance and flags on the grid; NaN where missing.

    ``bounded``: outcome-token prices live on [0, 1], so an empty bid (ask) is
    replaced by the end point 0 (1) of the tick grid (Eq. 1) and flagged.
    ``aggregation``: "last" samples the previous tick (Eq. 5), "mean" takes the
    time-weighted mean over the grid interval. Flags always describe u_j.
    """
    bid_empty, ask_empty = quotes.bid_size <= 0, quotes.ask_size <= 0
    one_sided, unusable = bid_empty ^ ask_empty, bid_empty & ask_empty
    bid, ask = quotes.bid, quotes.ask
    if bounded:
        bid, ask = np.where(bid_empty, 0.0, bid), np.where(ask_empty, 1.0, ask)
    else:
        unusable = unusable | one_sided
    with np.errstate(invalid="ignore", divide="ignore"):
        imbalance = (quotes.bid_size - quotes.ask_size) / (quotes.bid_size + quotes.ask_size)
    per_event = {"mid": (bid + ask) / 2, "spread": ask - bid, "imbalance": imbalance}

    index = previous_tick_index(quotes.elapsed_ms, grid_ms)
    seen = index >= 0
    missing, flagged = ~seen, np.zeros(len(grid_ms), dtype=bool)
    missing[seen] = unusable[index[seen]]
    flagged[seen] = one_sided[index[seen]]
    features = {}
    for name, values in per_event.items():
        values = np.where(unusable, np.nan, values)
        if aggregation == "mean":
            features[name] = _interval_mean(quotes.elapsed_ms, values, grid_ms)
        else:
            features[name] = np.full(len(grid_ms), np.nan)
            features[name][seen] = values[index[seen]]
    features["one_sided"] = (flagged & ~missing).astype(float)
    features["missing"] = missing.astype(float)
    return features


def interval_volume(trades: Trades, grid_ms: np.ndarray) -> np.ndarray:
    """V^v_j of Eq. 8 over (u_{j-1}, u_j]; zero at j = 0. Each trade counts once."""
    cumulative = np.concatenate([[0.0], np.cumsum(trades.size)])
    up_to = cumulative[np.searchsorted(trades.elapsed_ms, grid_ms, side="right")]
    return np.concatenate([[0.0], np.diff(up_to)])


def build_features(
    events: ContractEvents, grid_ms: np.ndarray, aggregation: str = "last"
) -> np.ndarray:
    """(z_0, ..., z_N) with shape (N+1, q); Eq. 6 is its row-wise flattening.

    The reference probability is appended later (``dataset.Preprocessor``),
    because its last fallback needs the training Up rate.
    """
    up = quote_features(events.up_quotes, grid_ms, bounded=True, aggregation=aggregation)
    spot = quote_features(events.spot_quotes, grid_ms, bounded=False, aggregation=aggregation)
    strike_known = grid_ms >= events.strike_elapsed_ms
    strike = np.where(strike_known, events.strike, np.nan)
    columns = {
        "up_mid": up["mid"],
        "up_spread": up["spread"],
        "up_imbalance": up["imbalance"],
        "up_one_sided": up["one_sided"],
        "up_missing": up["missing"],
        "spot_rel_strike": spot["mid"] / strike - 1,
        "strike_missing": (~strike_known).astype(float),
        "spot_imbalance": spot["imbalance"],
        "spot_missing": spot["missing"],
        "up_log_volume": np.log1p(interval_volume(events.up_trades, grid_ms)),
        "spot_log_volume": np.log1p(interval_volume(events.spot_trades, grid_ms)),
    }
    return np.stack([columns[name] for name in FEATURE_NAMES], axis=1)


def observation_density(events: ContractEvents, cutoff_ms: int) -> int:
    """K_k: predict.fun BBO changes plus trades received in [0, τ]."""
    quotes = events.up_quotes
    state = np.stack([quotes.bid, quotes.ask, quotes.bid_size, quotes.ask_size], axis=1)
    changed = np.ones(len(state), dtype=bool)
    changed[1:] = (state[1:] != state[:-1]).any(axis=1)

    def in_window(elapsed_ms: np.ndarray) -> np.ndarray:
        return (elapsed_ms >= 0) & (elapsed_ms <= cutoff_ms)

    return int((changed & in_window(quotes.elapsed_ms)).sum()
               + in_window(events.up_trades.elapsed_ms).sum())


def max_gap_ms(event_ms: np.ndarray, cutoff_ms: int) -> int:
    """Longest silence in [0, τ], counting both ends (recorder liveness check)."""
    inside = event_ms[(event_ms >= 0) & (event_ms <= cutoff_ms)]
    return int(np.diff(np.concatenate([[0], inside, [cutoff_ms]])).max())
