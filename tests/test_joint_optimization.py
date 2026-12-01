"""Joint optimization: search space limits and no contact with validation or test."""

import numpy as np
import optuna
import pytest

from experiments import exploration
from experiments import joint_optimization as J
from experiments.definitions import is_stable


def test_search_space_respects_the_constraints():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    configs = [J.suggest(study.ask()) for _ in range(300)]
    assert all(is_stable(c.learning_rate, c.weight_decay) for c in configs)
    assert not any(c.dropout > 0 and c.sam_rho > 0 for c in configs)
    assert {c.fixed_steps is None for c in configs} == {True, False}
    assert all(c.batch_size == 128 and c.market_residual for c in configs)


def test_best_parameters_reproduce_the_configuration():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(20):
        trial = study.ask()
        c = J.suggest(trial)
        study.tell(trial, 0.0)
        assert J.suggest(optuna.trial.FixedTrial(trial.params)) == c


def test_inner_objective_only_uses_training_contracts(monkeypatch):
    seen = []

    def spy(c, train, test, seeds):
        seen.extend([train, test])
        return np.zeros(len(test))

    monkeypatch.setattr(J, "fit_and_score", spy)
    try:
        J.inner_objective(J.TrainConfig())
        n_train = len(J.split_indices(J.load_dataset().window_start_ms)["train"])
    except FileNotFoundError:
        pytest.skip("no local dataset")
    assert max(index.max() for index in seen) < n_train
    assert len(seen) == 2 * exploration.N_FOLDS
