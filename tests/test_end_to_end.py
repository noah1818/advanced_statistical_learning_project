"""search -> select -> final -> Table 2 on synthetic data in a temporary folder."""

import itertools

import numpy as np
import pytest

import config
from data_pipeline.features import N_FEATURES
from experiments import analysis, definitions, runner
from experiments.definitions import EXPERIMENT_NAMES, get_experiment


SEEDS = (0, 1)


@pytest.fixture
def synthetic_project(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 150
    y = rng.integers(0, 2, n)
    starts = np.arange(n) * config.CONTRACT_MS
    for h, tau, how in itertools.product(
            config.STEP_CANDIDATES_S, config.CUTOFF_CANDIDATES_S, config.AGGREGATIONS):
        X = rng.normal(size=(n, tau // h + 1, N_FEATURES))
        X[:, -1, 0] += y
        X[rng.random(X.shape) < 0.05] = np.nan
        np.savez(tmp_path / f"tau{tau}_h{h}_{how}.npz", X=X.astype(np.float32), y=y,
                 window_start_ms=starts, density=rng.integers(1000, 5000, n),
                 market_up_mid=np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.1, n), 0.01, 0.99),
                 market_usable=rng.random(n) < 0.9,
                 diffusion=np.where(rng.random(n) < 0.5, 0.5, np.nan),
                 step_s=h, fingerprint=f"synthetic-{how}")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "VALIDATION_START_MS", int(starts[90]))
    monkeypatch.setattr(config, "TEST_START_MS", int(starts[120]))
    monkeypatch.setattr(config, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(config, "INTERIM_TEST_END_MS", 0)
    monkeypatch.setattr(config, "JOINT_BUDGET", 6)
    monkeypatch.setattr(definitions, "FIXED_STEPS", 20)
    return tmp_path


def test_full_protocol(synthetic_project):
    for name in EXPERIMENT_NAMES:
        experiment = get_experiment(name)
        with pytest.raises(RuntimeError, match="Select first"):
            runner.final(experiment, SEEDS)
        # two shards together equal the full run
        for i in range(2):
            runner.search(experiment, SEEDS, n_jobs=1, shard=(i, 2))
        runner.select(experiment, SEEDS)
        runner.final(experiment, SEEDS)
        trials = runner.load_final(experiment, SEEDS)
        assert len(trials) == 2 * len(experiment.variants)
        # 30 test contracts, strictly after all training and validation contracts
        for t in trials:
            assert t["test"]["n"] == 30
            assert min(t["test"]["window_start_ms"]) > max(t["validation"]["window_start_ms"])
            assert min(t["validation"]["window_start_ms"]) > max(t["train"]["window_start_ms"])
    table = analysis.final_table(SEEDS)
    # 4 probability benchmarks + raw market + 3 networks of B0 + N1, N2, C1, C2, J
    assert table.height == 13
    assert table["test_bce"].is_finite().all()
    groups = analysis.group_table(runner.load_final(get_experiment("N1"), SEEDS), "wd0", "test")
    assert set(groups.filter(groups["variant"] == "wd0")["delta"]) == {0.0}
    intervals = analysis.group_paired_differences(
        runner.load_final(get_experiment("N1"), SEEDS), "wd0.1", "wd0", "test")
    assert intervals["n"].sum() == 30


def test_final_refuses_contracts_seen_in_the_interim_look(synthetic_project, monkeypatch):
    monkeypatch.setattr(config, "INTERIM_TEST_END_MS", config.TEST_START_MS)
    with pytest.raises(RuntimeError, match="must start after"):
        runner.final(get_experiment("N1"), SEEDS)


def test_stale_trials_are_rejected(synthetic_project):
    experiment = get_experiment("N1")
    runner.search(experiment, SEEDS, n_jobs=1)
    runner.select(experiment, SEEDS)
    config.TEST_START_MS += config.CONTRACT_MS     # moved boundary = different data
    with pytest.raises(RuntimeError, match="missing or stale"):
        runner.load_trials(experiment, SEEDS)
