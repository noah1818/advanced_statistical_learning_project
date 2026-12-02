"""Run experiments in two separated stages (Section 3.2).

``search``  trains every (variant, seed), scores TRAIN and VALIDATION only.
``select``  picks the variant with the lowest mean validation BCE.
``final``   loads the stored checkpoints and scores the TEST period. It refuses
            to run before selection, on changed data, or while the split
            boundaries in config.py are not frozen.

Trials are cached by data, split, configuration and seed, so an interrupted run
resumes and several machines can work on shards of one experiment.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

import config
from config import TrainConfig
from data_pipeline.dataset import (
    ContractDataset, ModelInputs, Preprocessor, Standardizer, dataset_path, load_dataset, split_indices,
)
from experiments.definitions import Experiment, Variant, get_experiment
from model.MLP import MLP
from training.density import density_thresholds, group_scores
from training.metrics import binary_cross_entropy, brier_score
from training.trainer import train_mlp


# ------------------------------------------------------------------ data view
@lru_cache(maxsize=64)
def _load_version(step_s: int, cutoff_s: int, aggregation: str, path: Path,
                  mtime_ns: int) -> ContractDataset:
    return load_dataset(step_s, cutoff_s, aggregation)


def _load(train_config: TrainConfig) -> tuple[ContractDataset, dict[str, np.ndarray]]:
    """Dataset (reloaded whenever its file changes) and current splits.

    The modification time matters: joblib workers outlive a single call and
    would otherwise keep training on data from before a rebuild.
    """
    key = (train_config.step_s, train_config.cutoff_s, train_config.aggregation)
    path = dataset_path(*key)
    mtime_ns = path.stat().st_mtime_ns if path.exists() else 0
    dataset = _load_version(*key, path, mtime_ns)
    return dataset, split_indices(dataset.window_start_ms)


def _train_index(splits: dict[str, np.ndarray], train_fraction: float) -> np.ndarray:
    """Nested training subset (C2): every contract, every 2nd or every 4th.

    Evenly spaced subsets cover the same period, so M is not confounded with
    the age of the data.
    """
    stride = round(1 / train_fraction)
    if abs(stride * train_fraction - 1) > 1e-9:
        raise ValueError("train_fraction must be 1/n")
    return splits["train"][::stride]


def _split_key(dataset: ContractDataset, splits: dict[str, np.ndarray]) -> str:
    """Identifies the data, the boundaries and the h-specific inputs."""
    boundaries = {name: [int(index[0]), int(index[-1])] for name, index in splits.items()}
    content = json.dumps([dataset.fingerprint, dataset.step_s, boundaries])
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _trial_key(split_key: str, train_config: TrainConfig, seed: int) -> str:
    content = json.dumps([split_key, train_config.to_dict(), seed], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _trial_path(experiment: str, variant: str, seed: int) -> Path:
    return config.RESULTS_DIR / experiment / "trials" / f"{variant}_seed{seed}.json"


def _write_atomic(path: Path, payload: dict) -> None:
    """A trial file is either complete or absent, also when shards race."""
    staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(payload))
    os.replace(staging, path)


# ------------------------------------------------------------------- scoring
def _score(model: MLP, inputs: ModelInputs, index: np.ndarray, dataset: ContractDataset,
           thresholds: np.ndarray) -> dict:
    p, correction = (v.numpy() for v in model.predict(
        torch.from_numpy(inputs.X), torch.from_numpy(inputs.reference_logit)))
    if not model.market_residual:
        correction = None          # g_θ is then the whole logit, not a correction
    y, density = dataset.y[index], dataset.density[index]
    return {
        "bce": binary_cross_entropy(p, y),
        "brier": brier_score(p, y),
        "n": len(index),
        "groups": group_scores(p, y, density, thresholds, correction),
        "probabilities": [float(v) for v in p],
        "window_start_ms": dataset.window_start_ms[index].tolist(),
        "labels": [int(v) for v in y],
        "density": dataset.density[index].tolist(),
    }


# -------------------------------------------------------------- stage: search
def run_trial(experiment: str, variant: Variant, seed: int, device: str = "auto") -> str:
    """Train one (variant, seed) and store scores plus checkpoint."""
    torch.set_num_threads(1)       # trials run in parallel, not threads
    train_config = variant.train_config
    dataset, splits = _load(train_config)
    split_key = _split_key(dataset, splits)
    trial_key = _trial_key(split_key, train_config, seed)
    path = _trial_path(experiment, variant.name, seed)
    if path.exists() and json.loads(path.read_text())["trial_key"] == trial_key:
        return "cached"

    train = _train_index(splits, train_config.train_fraction)
    validation = splits["validation"]
    preprocessor = Preprocessor.fit(dataset, train)
    train_inputs = preprocessor.transform(dataset, train)
    validation_inputs = preprocessor.transform(dataset, validation)
    result = train_mlp(train_inputs, validation_inputs, train_config, seed, device)

    # Tertiles come from the full training split for every configuration.
    thresholds = density_thresholds(dataset.density[splits["train"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": result.model.state_dict(),
         "mean": torch.from_numpy(preprocessor.standardizer.mean),
         "scale": torch.from_numpy(preprocessor.standardizer.scale),
         "train_up_rate": preprocessor.train_up_rate},
        path.with_suffix(".pt"),
    )
    _write_atomic(path, {
        "trial_key": trial_key,
        "split_key": split_key,
        "experiment": experiment,
        "variant": variant.name,
        "factor": variant.factor,
        "value": variant.value,
        "seed": seed,
        "train_config": train_config.to_dict(),
        "n_train": len(train),
        "input_dim": dataset.input_dim,
        "parameter_count": result.model.parameter_count(),
        "density_thresholds": thresholds.tolist(),
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "train_seconds": result.train_seconds,
        "gradient_evaluations": result.gradient_evaluations,
        "history": result.history,
        "alpha": result.model.alpha.item() if train_config.market_residual else None,
        "beta": result.model.beta.item(),
        "train": _score(result.model, train_inputs, train, dataset, thresholds),
        "validation": _score(result.model, validation_inputs, validation, dataset, thresholds),
    })
    return "trained"


def search(experiment: Experiment, seeds: tuple[int, ...] = config.SEEDS, n_jobs: int = -1,
           device: str = "auto", shard: tuple[int, int] = (0, 1)) -> None:
    """Run all trials of one experiment, or shard ``i`` of ``n``."""
    trials = [(variant, seed) for variant in experiment.variants for seed in seeds]
    trials = trials[shard[0]::shard[1]]
    outcomes = Parallel(n_jobs=n_jobs)(
        delayed(run_trial)(experiment.name, variant, seed, device) for variant, seed in trials
    )
    print(f"{experiment.name}: {outcomes.count('trained')} trained, "
          f"{outcomes.count('cached')} cached")


# -------------------------------------------------------------- stage: select
def run(name: str) -> tuple[Experiment, list[dict], str]:
    """Notebook shortcut: train what is missing (cached trials are reused), then
    return the experiment, its trials and the variant selected on validation."""
    experiment = get_experiment(name)
    search(experiment)
    return experiment, load_trials(experiment), select(experiment)["selected"]


def load_trials(experiment: Experiment, seeds: tuple[int, ...] = config.SEEDS) -> list[dict]:
    """Stored trials of the CURRENT data and grid; missing or stale ones raise."""
    trials, missing = [], []
    for variant in experiment.variants:
        dataset, splits = _load(variant.train_config)
        split_key = _split_key(dataset, splits)
        for seed in seeds:
            path = _trial_path(experiment.name, variant.name, seed)
            trial = json.loads(path.read_text()) if path.exists() else None
            if trial is None or trial["trial_key"] != _trial_key(
                split_key, variant.train_config, seed
            ):
                missing.append(path.name)
            else:
                trials.append(trial)
    if missing:
        raise RuntimeError(
            f"{experiment.name}: {len(missing)} trials missing or stale (e.g. {missing[0]}). "
            f"Run: python run.py search {experiment.name}"
        )
    return trials


def select(experiment: Experiment, seeds: tuple[int, ...] = config.SEEDS) -> dict:
    """Lowest seed-averaged validation BCE, overall and per density group."""
    trials = load_trials(experiment, seeds)
    selectable = [v for v in experiment.variants if v.selectable]
    mean_bce, group_bce = {}, {}
    for variant in selectable:
        own = [t for t in trials if t["variant"] == variant.name]
        mean_bce[variant.name] = float(np.mean([t["validation"]["bce"] for t in own]))
        for group in own[0]["validation"]["groups"]:
            values = [t["validation"]["groups"][group]["bce"] for t in own]
            if None not in values:
                group_bce.setdefault(group, {})[variant.name] = float(np.mean(values))
    selected = min(mean_bce, key=mean_bce.get)
    selection = {
        "experiment": experiment.name,
        "selected": selected,
        "selected_config": experiment.variant(selected).train_config.to_dict(),
        "validation_bce": mean_bce,
        "selected_by_group": {g: min(scores, key=scores.get) for g, scores in group_bce.items()},
        "reference": experiment.reference,
        "seeds": list(seeds),
        "trial_keys": sorted(t["trial_key"] for t in trials),
    }
    path = config.RESULTS_DIR / experiment.name / "selection.json"
    path.write_text(json.dumps(selection, indent=2))
    return selection


# --------------------------------------------------------------- stage: final
def final(experiment: Experiment, seeds: tuple[int, ...] = config.SEEDS) -> Path:
    """Score the test period once. See the module docstring for the guards."""
    if config.VALIDATION_START_MS is None or config.TEST_START_MS is None:
        raise RuntimeError(
            "Freeze VALIDATION_START_MS and TEST_START_MS in config.py before touching "
            "the test set; otherwise its contracts change with every data download."
        )
    if config.TEST_START_MS <= config.INTERIM_TEST_END_MS:
        raise RuntimeError(
            "The final test period must start after INTERIM_TEST_END_MS: earlier contracts "
            "were already scored by experiments/interim_test.py."
        )
    selection_path = config.RESULTS_DIR / experiment.name / "selection.json"
    if not selection_path.exists():
        raise RuntimeError(f"Select first: python run.py search {experiment.name}")
    selection = json.loads(selection_path.read_text())
    trials = load_trials(experiment, seeds)
    if sorted(t["trial_key"] for t in trials) != selection["trial_keys"]:
        raise RuntimeError(f"{experiment.name}: selection.json belongs to other trials; rerun search")

    scored = []
    for trial in trials:
        train_config = TrainConfig.from_dict(trial["train_config"])
        dataset, splits = _load(train_config)
        stored = torch.load(
            _trial_path(experiment.name, trial["variant"], trial["seed"]).with_suffix(".pt"),
            weights_only=True,
        )
        model = MLP(trial["input_dim"], train_config.hidden_widths, train_config.dropout,
                    train_config.market_residual, train_config.dropout_kind)
        model.load_state_dict(stored["state_dict"])
        preprocessor = Preprocessor(
            Standardizer(stored["mean"].numpy(), stored["scale"].numpy()), stored["train_up_rate"]
        )
        test = splits["test"]
        score = _score(model, preprocessor.transform(dataset, test), test, dataset,
                       np.asarray(trial["density_thresholds"]))
        scored.append({"variant": trial["variant"], "seed": trial["seed"], "test": score})
    path = config.RESULTS_DIR / experiment.name / "test.json"
    _write_atomic(path, {"trial_keys": selection["trial_keys"], "trials": scored})
    return path


def load_final(experiment: Experiment, seeds: tuple[int, ...] = config.SEEDS) -> list[dict]:
    """Trials merged with their test scores."""
    path = config.RESULTS_DIR / experiment.name / "test.json"
    if not path.exists():
        raise RuntimeError(f"Not scored yet: python run.py final {experiment.name}")
    stored = json.loads(path.read_text())
    trials = load_trials(experiment, seeds)
    if sorted(t["trial_key"] for t in trials) != stored["trial_keys"]:
        raise RuntimeError(f"{path} is stale; rerun the final stage")
    test = {(t["variant"], t["seed"]): t["test"] for t in stored["trials"]}
    return [{**t, "test": test[t["variant"], t["seed"]]} for t in trials]
