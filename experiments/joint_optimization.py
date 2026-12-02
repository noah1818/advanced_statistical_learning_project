"""Joint optimization of ALL tunable parameters with a nested evaluation.

    python -m experiments.joint_optimization --trials 300

Inner loop: Optuna minimizes the mean out-of-fold BCE of rolling folds that lie
inside the TRAINING period. Outer step: the winner is refitted on the training
period and scored ONCE on the validation period, which the optimizer never saw.
The test period is not touched. TPE (Bayesian) and random search get the same
budget, and each is repeated with several optimizer seeds: if the winners
differ, the data do not identify an optimum.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import optuna
import polars as pl
import torch
from joblib import Parallel, delayed

import config
from config import TrainConfig
from data_pipeline.dataset import Preprocessor, load_dataset, split_indices
from data_pipeline.reference import clip_probability
from experiments import exploration
from experiments.definitions import ARCHITECTURES
from training.metrics import block_bootstrap_mean, contract_losses
from training.trainer import train_mlp

INNER_SEEDS = (0, 1, 2)
OUTER_SEEDS = tuple(range(10))
OPTIMIZER_SEEDS = (0, 1, 2)
BATCH = 8                        # configurations evaluated in parallel
ARCHITECTURE_NAMES = ["x".join(map(str, w)) for w in ARCHITECTURES]


def suggest(trial: optuna.Trial) -> TrainConfig:
    """The search space: ranges of ``definitions.py``, continuous where sensible."""
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    # lr * weight_decay <= 1, see definitions.is_stable; 100 * 1e-2 = 1 at the corner.
    decay = trial.suggest_float("weight_decay", 1e-5, 100.0, log=True)
    noise = trial.suggest_categorical("noise", ["none", "dropout", "sam"])
    dropout = trial.suggest_float("dropout", 0.05, 0.95) if noise == "dropout" else 0.0
    rho = trial.suggest_float("sam_rho", 0.01, 5.0, log=True) if noise == "sam" else 0.0
    if trial.suggest_categorical("stopping", ["early", "fixed"]) == "early":
        stopping = {"patience": trial.suggest_int("patience", 5, 30)}
    else:
        stopping = {"fixed_steps": trial.suggest_int("fixed_steps", 10, 1000, log=True)}
    widths = trial.suggest_categorical("hidden_widths", ARCHITECTURE_NAMES)
    return replace(
        TrainConfig(), learning_rate=lr, weight_decay=decay, dropout=dropout, sam_rho=rho,
        step_s=trial.suggest_categorical("step_s", list(config.STEP_CANDIDATES_S)),
        aggregation=trial.suggest_categorical("aggregation", list(config.AGGREGATIONS)),
        hidden_widths=tuple(int(w) for w in widths.split("x")), **stopping,
    )


def fit_and_score(c: TrainConfig, train: np.ndarray, test: np.ndarray, seeds) -> np.ndarray:
    """Per-contract loss on ``test``, mean over seeds; ``test`` is never used for fitting."""
    torch.set_num_threads(1)
    dataset = load_dataset(c.step_s, c.cutoff_s, c.aggregation)
    fit, stop = train, train[-2:]
    if c.fixed_steps is None:           # early stopping needs its own past data
        cut = round(0.75 * len(train))
        fit, stop = train[: cut - config.PURGE_CONTRACTS], train[cut:]
    preprocessor = Preprocessor.fit(dataset, fit)
    fit_inputs, stop_inputs, test_inputs = (preprocessor.transform(dataset, i)
                                            for i in (fit, stop, test))
    X, z = torch.from_numpy(test_inputs.X), torch.from_numpy(test_inputs.reference_logit)
    losses = []
    for seed in seeds:
        model = train_mlp(fit_inputs, stop_inputs, c, seed, "cpu").model
        losses.append(contract_losses(model.predict(X, z)[0].numpy(), test_inputs.y))
    return np.mean(losses, axis=0)


def inner_objective(c: TrainConfig) -> float:
    """Out-of-fold BCE on the training period only."""
    dataset = load_dataset(c.step_s, c.cutoff_s, c.aggregation)
    n = len(split_indices(dataset.window_start_ms)["train"])
    return float(np.concatenate([
        fit_and_score(c, train, test, INNER_SEEDS) for train, test in exploration.rolling_folds(n)
    ]).mean())


def optimize(sampler_name: str, seed: int, n_trials: int, parallel: Parallel) -> optuna.Study:
    sampler = (optuna.samplers.TPESampler(seed=seed, constant_liar=True, n_startup_trials=40)
               if sampler_name == "tpe" else optuna.samplers.RandomSampler(seed=seed))
    study = optuna.create_study(sampler=sampler, direction="minimize")
    done = 0
    while done < n_trials:
        trials = [study.ask() for _ in range(min(BATCH, n_trials - done))]
        values = parallel(delayed(inner_objective)(suggest(t)) for t in trials)
        for trial, value in zip(trials, values):
            study.tell(trial, value if np.isfinite(value) else 10.0)
        done += len(trials)
    return study


def outer_score(c: TrainConfig) -> np.ndarray:
    splits = split_indices(load_dataset(c.step_s, c.cutoff_s, c.aggregation).window_start_ms)
    return fit_and_score(c, splits["train"], splits["validation"], OUTER_SEEDS)


def market_losses(index_name: str) -> np.ndarray:
    dataset = load_dataset()
    splits = split_indices(dataset.window_start_ms)
    if index_name == "validation":
        index = splits["validation"]
    else:
        index = np.concatenate([t for _, t in exploration.rolling_folds(len(splits["train"]))])
    return contract_losses(clip_probability(dataset.market_up_mid[index]), dataset.y[index])


def run(n_trials: int) -> pl.DataFrame:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    market_validation = market_losses("validation")

    def row(name: str, c: TrainConfig | None, inner: float, outer: np.ndarray, **extra) -> dict:
        delta, low, high = block_bootstrap_mean(outer - market_validation, block_length=6)
        return {"method": name, "inner_bce": inner, "validation_bce": float(outer.mean()),
                "vs_market": delta, "low": low, "high": high,
                "config": "" if c is None else json.dumps(c.to_dict()), **extra}

    rows = [row("market reference", None, float(market_losses("inner").mean()), market_validation)]
    base = TrainConfig()
    rows.append(row("untuned baseline (Table 1)", base, inner_objective(base), outer_score(base)))
    trials = []
    with Parallel(n_jobs=-1) as parallel:
        for sampler in ("random", "tpe"):
            for seed in OPTIMIZER_SEEDS:
                study = optimize(sampler, seed, n_trials, parallel)
                best = suggest(optuna.trial.FixedTrial(study.best_params))
                rows.append(row(f"{sampler}, optimizer seed {seed}", best, study.best_value,
                                outer_score(best)))
                trials += [{"sampler": sampler, "seed": seed, "number": t.number, "value": t.value,
                            "params": json.dumps(t.params)} for t in study.trials]
    table = pl.DataFrame(rows)
    table.write_csv(config.RESULTS_DIR / "joint_optimization.csv")
    pl.DataFrame(trials).write_csv(config.RESULTS_DIR / "joint_optimization_trials.csv")
    return table


def score_on_test() -> pl.DataFrame:
    """Final stage: refit each stored winner on the training period, score the test period once."""
    if config.VALIDATION_START_MS is None or config.TEST_START_MS is None:
        raise RuntimeError("Freeze VALIDATION_START_MS and TEST_START_MS in config.py first.")
    dataset = load_dataset()
    splits = split_indices(dataset.window_start_ms)
    test = splits["test"]
    market = contract_losses(clip_probability(dataset.market_up_mid[test]), dataset.y[test])
    rows = []
    for entry in pl.read_csv(config.RESULTS_DIR / "joint_optimization.csv").to_dicts():
        if entry["config"]:
            c = TrainConfig.from_dict({"dropout_kind": "inverted", **json.loads(entry["config"])})
            losses = fit_and_score(c, splits["train"], test, OUTER_SEEDS)
            delta, low, high = block_bootstrap_mean(losses - market)
            rows.append({"method": entry["method"], "test_bce": float(losses.mean()),
                         "vs_market": delta, "low": low, "high": high})
    table = pl.DataFrame(rows)
    table.write_csv(config.RESULTS_DIR / "joint_optimization_test.csv")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300, help="configurations per optimizer run")
    parser.add_argument("--test", action="store_true", help="final stage: score stored winners on test")
    arguments = parser.parse_args()
    with pl.Config(tbl_rows=20, tbl_width_chars=160, float_precision=4, fmt_str_lengths=40):
        print(score_on_test() if arguments.test else run(arguments.trials).drop("config"))
