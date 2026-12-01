"""Reference probabilities (Section 2.2) and model inputs."""

import math
from dataclasses import replace

import numpy as np
import pytest

import config
from data_pipeline import features as F
from data_pipeline import reference as R
from data_pipeline.dataset import ContractDataset, Preprocessor

CUTOFF_MS = 120_000
GRID = F.make_grid_ms(120, 10)


def _quotes(elapsed, bid, ask, size=1.0):
    n = len(elapsed)
    return F.Quotes(np.array(elapsed), np.array(bid, float), np.array(ask, float),
                    np.full(n, size), np.full(n, size))


def _events(up_at=119_000, spot=(100.0, 100.0), strike=100.0, strike_at=3_000.0):
    none = F.Trades(np.array([], int), np.array([]))
    spot_quotes = _quotes([-1000, 50_000], [p - 0.01 for p in spot], [p + 0.01 for p in spot])
    return F.ContractEvents(_quotes([up_at], [0.60], [0.62]), none, spot_quotes, none,
                            strike, strike_at)


def test_clip_uses_half_a_tick():
    assert R.clip_probability(0.0) == pytest.approx(0.005)
    assert R.clip_probability(1.0) == pytest.approx(0.995)


def test_fresh_quote_is_usable_and_stale_quote_is_not():
    mid, age, usable = R.market_probability(_events(), CUTOFF_MS)
    assert (mid, age, usable) == (pytest.approx(0.61), 1000, True)
    limit = CUTOFF_MS - config.MAX_QUOTE_AGE_MS
    assert R.market_probability(_events(up_at=limit), CUTOFF_MS)[2]
    assert not R.market_probability(_events(up_at=limit - 1), CUTOFF_MS)[2]


def test_crossed_or_absent_quotes_are_not_usable():
    crossed = replace(_events(), up_quotes=_quotes([119_000], [0.7], [0.6]))
    empty = replace(_events(), up_quotes=_quotes([119_000], [0.0], [0.0], size=0.0))
    late = _events(up_at=CUTOFF_MS + 1)
    assert not any(R.market_probability(e, CUTOFF_MS)[2] for e in (crossed, empty, late))


def test_one_sided_book_counts_as_grid_end_point():
    book = F.Quotes(np.array([119_000]), np.array([0.99]), np.array([0.0]),
                    np.array([5.0]), np.array([0.0]))
    mid, _, usable = R.market_probability(replace(_events(), up_quotes=book), CUTOFF_MS)
    assert usable and mid == pytest.approx(0.995)


def test_diffusion_probability_matches_eq_9():
    start, end = 100.0, 100.1
    value = R.diffusion_probability(_events(spot=(start, end), strike=100.05), GRID)
    s = math.sqrt(math.log(end / start) ** 2 / 120)     # one jump in N*h = 120 s
    score = math.log(end / 100.05) / (s * math.sqrt(180))
    assert value == pytest.approx(0.5 * (1 + math.erf(score / math.sqrt(2))))


def test_diffusion_floor_and_missing_inputs():
    assert R.diffusion_probability(_events(), GRID) == pytest.approx(0.5)      # zero variance
    assert math.isnan(R.diffusion_probability(_events(strike_at=math.inf), GRID))
    assert math.isnan(R.diffusion_probability(_events(strike_at=120_001.0), GRID))


def test_fallback_order():
    p0, source = R.reference_probability(
        np.array([0.7, 0.7, np.nan]), np.array([True, False, False]),
        np.array([0.2, 0.2, np.nan]), 0.45)
    np.testing.assert_allclose(p0, [0.7, 0.2, 0.45])
    assert source.tolist() == [0, 1, 2]


def _dataset():
    rng = np.random.default_rng(0)
    n = 12
    return ContractDataset(
        X=rng.normal(size=(n, 3, F.N_FEATURES)).astype(np.float32),
        y=np.array([1, 0] * 6, dtype=np.float32), window_start_ms=np.arange(n),
        density=np.arange(n), market_up_mid=np.full(n, 0.7),
        market_usable=np.array([True] * 10 + [False] * 2),
        diffusion=np.array([0.3] * 11 + [np.nan]), step_s=60, fingerprint="x")


def test_preprocessor_offset_is_unstandardized_and_flag_is_included():
    dataset, train = _dataset(), np.arange(7)          # 4 of 7 are Up
    preprocessor = Preprocessor.fit(dataset, train)
    inputs = preprocessor.transform(dataset, np.arange(12))
    assert inputs.X.shape == (12, dataset.input_dim)
    expected = R.logit(np.array([0.7] * 10 + [0.3, 4 / 7]))
    np.testing.assert_allclose(inputs.reference_logit, expected, rtol=1e-6)
    # no fallback in training: constant column, so the flag keeps its raw 0/1 value
    np.testing.assert_array_equal(inputs.X[:, -1], [0] * 10 + [1, 1])


def test_preprocessing_ignores_contracts_outside_training():
    dataset, train = _dataset(), np.arange(6)
    changed = replace(dataset, X=dataset.X.copy(), y=dataset.y.copy())
    changed.X[6:] = 99.0
    changed.y[6:] = 1.0
    a, b = (Preprocessor.fit(d, train).transform(d, train) for d in (dataset, changed))
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.reference_logit, b.reference_logit)


def test_stored_diffusion_is_the_same_for_every_step_and_aggregation():
    from data_pipeline.dataset import load_dataset
    try:
        stored = [load_dataset(h, aggregation=how).diffusion
                  for h in config.STEP_CANDIDATES_S for how in config.AGGREGATIONS]
    except FileNotFoundError:
        pytest.skip("no local dataset")
    for values in stored[1:]:
        np.testing.assert_array_equal(values, stored[0])
