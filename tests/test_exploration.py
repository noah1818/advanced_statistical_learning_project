"""Exploration never sees the test period and scores only later contracts."""

import numpy as np
import pytest

import config
from data_pipeline.dataset import split_indices
from experiments import exploration as E


def test_folds_train_on_the_past_and_do_not_overlap():
    folds = E.rolling_folds(129)
    scored = np.concatenate([test for _, test in folds])
    assert scored[-1] == 128 and len(set(scored)) == len(scored)
    for train, test in folds:
        assert train[-1] + config.PURGE_CONTRACTS < test[0]


def test_development_set_excludes_the_test_period():
    try:
        dataset, end = E.development_set(config.DEFAULT_STEP_S)
    except FileNotFoundError:
        pytest.skip("no local dataset")
    full = E.load_dataset(config.DEFAULT_STEP_S)
    assert len(dataset) == end <= split_indices(full.window_start_ms)["test"][0]


def test_offset_logistic_recovers_coefficients():
    rng = np.random.default_rng(0)
    Z, offset = rng.normal(size=(20_000, 2)), rng.normal(size=20_000)
    y = rng.random(20_000) < 1 / (1 + np.exp(-(offset + Z @ [0.5, -1.0])))
    np.testing.assert_allclose(E.offset_logistic(Z, offset, y, np.zeros(2)), [0.5, -1.0], atol=0.06)
    np.testing.assert_allclose(E.offset_logistic(Z, offset, y, np.full(2, 1e6)), 0, atol=1e-4)
