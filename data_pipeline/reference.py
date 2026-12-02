"""Reference probability p⁰ (market price, diffusion fallback, Up rate). All inputs are available at τ."""

from __future__ import annotations

import math

import numpy as np

import config
from data_pipeline import features as F


def clip_probability(p: np.ndarray | float) -> np.ndarray:
    """C_ε(p) with ε = Δ/2."""
    return np.clip(p, config.PROBABILITY_EPS, 1 - config.PROBABILITY_EPS)


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def market_probability(events: F.ContractEvents, cutoff_ms: int) -> tuple[float, int | None, bool]:
    """``(m^U_τ, quote age in ms, usable)`` before clipping.

    Usable = valid and fresh. Valid: at least one side of the Up book is
    present (an empty side counts as the end point of the tick grid) and the
    book is not crossed. Fresh: the last BBO change is at most
    ``MAX_QUOTE_AGE_MS`` old.
    """
    at_cutoff = np.array([cutoff_ms])
    quote = F.quote_features(events.up_quotes, at_cutoff, bounded=True)
    mid, spread = float(quote["mid"][0]), float(quote["spread"][0])
    index = F.previous_tick_index(events.up_quotes.elapsed_ms, at_cutoff)[0]
    age = None if index < 0 else int(cutoff_ms - events.up_quotes.elapsed_ms[index])
    usable = math.isfinite(mid) and spread >= 0 and age <= config.MAX_QUOTE_AGE_MS
    return mid, age, usable


def diffusion_probability(events: F.ContractEvents, grid_ms: np.ndarray) -> float:
    """Diffusion benchmark p^dig before clipping; NaN if any input is unavailable.

    ``grid_ms`` sets the returns of the volatility estimate. The pipeline always
    uses ``config.DIFFUSION_STEP_S``, whatever the feature step h, so that the
    benchmark does not change when another h is selected.
    """
    cutoff_ms = int(grid_ms[-1])
    if not events.strike_elapsed_ms <= cutoff_ms or not events.strike > 0:
        return float("nan")
    mid = F.quote_features(events.spot_quotes, grid_ms, bounded=False)["mid"]
    if not np.isfinite(mid).all():
        return float("nan")
    variance = max(
        config.VOLATILITY_FLOOR**2, float((np.diff(np.log(mid)) ** 2).sum()) / (cutoff_ms / 1000)
    )
    remaining_s = (config.CONTRACT_MS - cutoff_ms) / 1000
    score = math.log(mid[-1] / events.strike) / math.sqrt(variance * remaining_s)
    return 0.5 * math.erfc(-score / math.sqrt(2))       # standard normal CDF


def reference_probability(
    market_up_mid: np.ndarray, market_usable: np.ndarray, diffusion: np.ndarray, train_up_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(p0, source)``: 0 = market, 1 = diffusion fallback, 2 = training Up rate."""
    source = np.where(market_usable, 0, np.where(np.isfinite(diffusion), 1, 2))
    p0 = np.choose(source, [market_up_mid, diffusion, np.full(len(source), train_up_rate)])
    return clip_probability(p0), source


def diffusion_benchmark(diffusion: np.ndarray, train_up_rate: float) -> np.ndarray:
    """Clipped p^dig with the same constant fallback."""
    return clip_probability(np.where(np.isfinite(diffusion), diffusion, train_up_rate))
