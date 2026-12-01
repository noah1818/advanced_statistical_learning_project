"""MLP, SAM, training loop, density groups and metrics."""

from dataclasses import replace

import numpy as np
import pytest
import torch

import config
from config import TrainConfig
from data_pipeline.dataset import ModelInputs
from experiments.definitions import (
    ARCHITECTURES, EXPERIMENT_NAMES, FIXED_STEP_NAMES, LEARNING_RATES, WEIGHT_DECAYS,
    get_experiment,
    is_stable, joint_grid,
)
from experiments import runner
from model.MLP import MLP, StandardDropout, decay_parameter_groups
from model.SAM import SAM
from training.density import assign_groups, density_thresholds, group_scores
from training.metrics import block_bootstrap_mean, contract_losses, reliability_bins
from training.trainer import train_mlp


@pytest.mark.parametrize("widths", [(16,), (32, 16), (128, 64)])
def test_parameter_count_matches_eq_17(widths):
    layers = (145, *widths, 1)
    expected = sum((a + 1) * b for a, b in zip(layers, layers[1:])) - 1 + 2
    assert MLP(145, widths).parameter_count() == expected


@pytest.mark.parametrize("widths", [(), (16,), (32, 16)])
def test_residual_network_starts_exactly_at_the_reference(widths):
    model, z = MLP(8, widths), torch.randn(5)
    assert torch.equal(model(torch.randn(5, 8), z), z)


def test_ordinary_mlp_ignores_the_reference():
    model, x = MLP(8, (16,), market_residual=False), torch.randn(5, 8)
    assert torch.equal(model(x, torch.zeros(5)), model(x, torch.ones(5)))
    assert not hasattr(model, "alpha")


def test_linear_correction_is_linear():
    model = MLP(3, ())
    with torch.no_grad():
        model.output.weight.copy_(torch.tensor([[1.0, 2.0, 3.0]]))
        model.alpha.fill_(0.5)
        model.beta.fill_(0.25)
    assert model(torch.ones(1, 3), torch.tensor([2.0])).item() == pytest.approx(7.25)


def test_dropout_only_during_training_and_only_in_the_correction():
    model, x, z = MLP(8, (16,), dropout=0.5), torch.randn(4, 8), torch.randn(4)
    assert torch.equal(model(x, z), z)                  # zero output weights: offset untouched
    with torch.no_grad():
        model.output.weight.fill_(1.0)
    assert torch.equal(model.predict(x, z)[0], model.predict(x, z)[0])
    assert model.training
    assert not torch.equal(model(x, z), model(x, z))


def test_standard_dropout_masks_in_training_and_scales_at_evaluation():
    layer, x = StandardDropout(0.25), torch.ones(20_000)
    assert set(layer(x).unique().tolist()) == {0.0, 1.0}
    assert layer(x).mean().item() == pytest.approx(0.75, abs=0.02)
    assert layer.eval()(x)[0].item() == 0.75


def test_biases_and_calibration_scalars_are_not_decayed():
    model = MLP(8, (4,))
    decayed, free = decay_parameter_groups(model, 0.1)
    assert free["weight_decay"] == 0.0 and decayed["weight_decay"] == 0.1
    assert {id(p) for p in decayed["params"]} == {id(model.hidden[0].weight), id(model.output.weight)}
    assert {id(p) for p in free["params"]} == {
        id(model.hidden[0].bias), id(model.alpha), id(model.beta)}


def test_sam_step_matches_hand_computation():
    # f(w) = w^2 / 2 with SGD: ε* = ρ sign(w), update uses the gradient w + ρ sign(w).
    w = torch.nn.Parameter(torch.tensor([2.0]))
    SAM(torch.optim.SGD([w], lr=0.1), [w], rho=0.5).step(lambda: (w**2 / 2).sum())
    assert w.item() == pytest.approx(2.0 - 0.1 * 2.5)


def test_sam_leaves_calibration_in_place_but_uses_its_second_gradient():
    # f = w a: df/dw = a, df/da = w. Only w is perturbed, so a sees w + ρ, w still sees a.
    w, a = (torch.nn.Parameter(torch.tensor([v])) for v in (2.0, 3.0))
    seen = []

    def loss():
        seen.append((w.item(), a.item()))
        return (w * a).sum()

    SAM(torch.optim.SGD([w, a], lr=0.1), [w], rho=0.5).step(loss)
    assert seen == [(2.0, 3.0), (2.5, 3.0)]
    assert w.item() == pytest.approx(2.0 - 0.1 * 3.0)
    assert a.item() == pytest.approx(3.0 - 0.1 * 2.5)


def test_sam_without_gradient_is_finite():
    w = torch.nn.Parameter(torch.zeros(2))
    SAM(torch.optim.SGD([w], lr=0.1), [w], rho=0.5).step(lambda: (w**2).sum())
    assert torch.equal(w.detach(), torch.zeros(2))


def test_correction_parameters_exclude_calibration():
    model = MLP(8, (4,))
    ids = {id(p) for p in model.correction_parameters()}
    assert ids == {id(p) for n, p in model.named_parameters() if n not in ("alpha", "beta")}


def _toy_data(n=256, d=6):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(np.float32)
    z = (0.5 * X[:, 0]).astype(np.float32)
    half = n // 2
    return tuple(ModelInputs(X[s], z[s], y[s]) for s in (slice(0, half), slice(half, None)))


@pytest.mark.parametrize("rho,residual,widths", [
    (0.0, True, (32, 16)), (0.05, True, (32, 16)), (0.0, False, (32, 16)), (0.0, True, ())])
def test_training_learns_and_restores_the_best_checkpoint(rho, residual, widths):
    train, validation = _toy_data()
    result = train_mlp(train, validation, TrainConfig(
        sam_rho=rho, batch_size=32, max_epochs=60, learning_rate=3e-3,
        market_residual=residual, hidden_widths=widths), seed=0)
    p, _ = result.model.predict(torch.from_numpy(validation.X),
                                torch.from_numpy(validation.reference_logit))
    restored = contract_losses(p.numpy(), validation.y).mean()
    assert restored == pytest.approx(min(result.history["validation_bce"]), abs=1e-4)
    assert restored < 0.75 * result.history["validation_bce"][0]
    assert result.gradient_evaluations == result.epochs_run * 4 * (2 if rho else 1)
    assert len(result.history["train_bce"]) == result.epochs_run + 1


def test_useless_training_falls_back_to_the_reference():
    train, validation = _toy_data()
    flipped = ModelInputs(train.X, -train.reference_logit, 1 - train.y)   # misleading training set
    result = train_mlp(flipped, validation, TrainConfig(), seed=0)
    assert result.best_epoch == 0
    p, correction = result.model.predict(torch.from_numpy(validation.X),
                                         torch.from_numpy(validation.reference_logit))
    assert torch.equal(p, torch.sigmoid(torch.from_numpy(validation.reference_logit)))
    assert correction.abs().max() == 0


@pytest.mark.parametrize("steps,rho", [(37, 0.0), (40, 0.05)])
def test_fixed_steps_are_exact_and_keep_the_last_model(steps, rho):
    train, validation = _toy_data()
    flipped = ModelInputs(train.X, -train.reference_logit, 1 - train.y)    # gets worse every step
    result = train_mlp(flipped, validation, TrainConfig(
        fixed_steps=steps, batch_size=50, patience=1, sam_rho=rho), seed=0)
    assert result.gradient_evaluations == steps * (2 if rho else 1)
    assert result.epochs_run == -(-steps // 3)                  # 128 contracts = 3 batches
    assert len(result.history["train_bce"]) == 1 + 4            # every 10 steps
    p, _ = result.model.predict(torch.from_numpy(validation.X),
                                torch.from_numpy(validation.reference_logit))
    assert contract_losses(p.numpy(), validation.y).mean() == pytest.approx(
        result.history["validation_bce"][-1], abs=1e-4)
    assert result.history["validation_bce"][-1] > result.history["validation_bce"][0]


def test_fixed_step_companions_differ_only_in_stopping():
    for name in FIXED_STEP_NAMES:
        fixed, original = get_experiment(name), get_experiment(name[:-1])
        for variant in fixed.variants:
            assert variant.factor != "patience"
            a, b = variant.train_config, original.variant(variant.name).train_config
            assert a.fixed_steps == 1000 and replace(a, fixed_steps=None) == b


def test_training_is_reproducible():
    runs = [train_mlp(*_toy_data(), TrainConfig(max_epochs=5, dropout=0.3), seed=3) for _ in "ab"]
    assert runs[0].history == runs[1].history


def test_longer_patience_never_worsens_validation_bce():
    # Same seed = same trajectory, so selection over patience is not neutral.
    best = [min(train_mlp(*_toy_data(), TrainConfig(patience=q), seed=1)
                .history["validation_bce"]) for q in (5, 15, 30)]
    assert best[0] >= best[1] >= best[2]


def test_density_thresholds_merge_and_stay_frozen():
    assert len(density_thresholds(np.full(9, 5))) == 1
    thresholds = density_thresholds(np.arange(9))
    assert np.bincount(assign_groups(np.arange(9), thresholds)).tolist() == [3, 3, 3]


def test_empty_density_group_is_not_scored():
    scores = group_scores(np.array([0.5]), np.array([1.0]), np.array([100]), np.array([1.0, 2.0]))
    assert scores["low"] == {
        "n": 0, "bce": None, "mean_abs_correction": None} and scores["high"]["n"] == 1


def test_bce_is_finite_for_extreme_quotes():
    assert np.isfinite(contract_losses(np.array([0.0, 1.0]), np.array([1.0, 0.0]))).all()


def test_reliability_bins_cover_all_contracts():
    p = np.array([0.0, 0.05, 0.5, 1.0])
    assert reliability_bins(p, np.array([0, 0, 1, 1]))["count"].sum() == 4


def test_block_bootstrap_interval_contains_mean():
    values = np.random.default_rng(0).normal(size=200)
    mean, low, high = block_bootstrap_mean(values)
    assert low < mean < high
    assert np.isnan(block_bootstrap_mean(values[:20])[1])


def test_block_bootstrap_of_a_subgroup():
    values, members = np.arange(120.0), np.arange(120) % 3 == 0
    mean, low, high = block_bootstrap_mean(values, members)
    assert mean == pytest.approx(values[members].mean()) and low < mean < high
    assert np.isnan(block_bootstrap_mean(values, np.zeros(120, bool))[0])


def test_training_subsets_are_nested_and_span_the_period():
    splits = {"train": np.arange(100)}
    quarter, half, full = (runner._train_index(splits, f) for f in (0.25, 0.5, 1.0))
    assert (len(quarter), len(half), len(full)) == (25, 50, 100)
    assert set(quarter) < set(half) < set(full)
    assert quarter[-1] > 90


def test_grids_change_one_factor_at_a_time():
    for name in EXPERIMENT_NAMES:
        experiment = get_experiment(name)
        names = [v.name for v in experiment.variants]
        assert len(names) == len(set(names)) and experiment.reference in names
        if name in ("N1", "N2", "C1"):
            reference = experiment.variant(experiment.reference).train_config.to_dict()
            for variant in experiment.variants:
                values = variant.train_config.to_dict()
                changed = {k for k in values if values[k] != reference[k]}
                assert len(changed - {"dropout_kind"}) <= 1


def test_joint_search_covers_every_tunable_parameter():
    grid = joint_grid()
    stable = sum(is_stable(lr, wd) for lr in LEARNING_RATES for wd in WEIGHT_DECAYS)
    assert len(grid) == len(set(grid)) == 7 * 2 * len(ARCHITECTURES) * 3 * (8 + 9) * stable
    assert not any(c.dropout > 0 and c.sam_rho > 0 for c in grid)
    assert {c.batch_size for c in grid} == {128} and {c.train_fraction for c in grid} == {1.0}
    experiment = get_experiment("J")
    assert len(experiment.variants) in (config.JOINT_BUDGET, config.JOINT_BUDGET + 1)
    assert [v.name for v in experiment.variants] == [v.name for v in get_experiment("J").variants]


def test_final_stage_refuses_unfrozen_boundaries(monkeypatch):
    monkeypatch.setattr(config, "TEST_START_MS", None)
    with pytest.raises(RuntimeError, match="Freeze"):
        runner.final(get_experiment("N1"))
