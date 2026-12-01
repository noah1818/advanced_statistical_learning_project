"""ONE interim look at the current last-20% test period (requested by the authors).

    python -m experiments.interim_test --confirm

Scores every stored configuration against the market on the test contracts of
the current data. Nothing is retrained and nothing is selected here. The look
uses these contracts up: ``config.INTERIM_TEST_END_MS`` forces the final test
period to start later. Do not use this table as the result of the paper.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

import config
from data_pipeline.dataset import load_dataset, split_indices
from data_pipeline.reference import clip_probability
from experiments import exploration, joint_optimization, runner
from experiments.definitions import EXPERIMENT_NAMES, get_experiment
from model.baselines import probability_benchmarks
from training.metrics import block_bootstrap_mean, contract_losses

OUTPUT = config.RESULTS_DIR / "interim_test"


def reality_check(gain: np.ndarray, block: int = 12, n_resamples: int = 2000, seed: int = 0) -> float:
    """p-value that the best of many settings beats the market only by chance.

    ``gain`` (settings x contracts) = market loss - model loss. Moving-block
    bootstrap of the maximum of the centred means (White's reality check).
    """
    n = gain.shape[1]
    means = gain.mean(axis=1)
    rng, exceed = np.random.default_rng(seed), 0
    for _ in range(n_resamples):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        index = (starts[:, None] + np.arange(block)).ravel()[:n]
        exceed += (gain[:, index].mean(axis=1) - means).max() >= means.max()
    return (exceed + 1) / (n_resamples + 1)


def run() -> None:
    dataset = load_dataset()
    splits = split_indices(dataset.window_start_ms)
    test = splits["test"]
    if dataset.window_start_ms[test[-1]] > config.INTERIM_TEST_END_MS:
        raise RuntimeError("New data have arrived: these contracts are not part of the interim look.")
    market = contract_losses(clip_probability(dataset.market_up_mid[test]), dataset.y[test])
    # Same boundaries as the stored trials; lifted only inside this process.
    config.VALIDATION_START_MS = int(dataset.window_start_ms[splits["validation"][0]])
    config.TEST_START_MS = int(dataset.window_start_ms[test[0]])
    config.INTERIM_TEST_END_MS = 0
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def row(source: str, name: str, losses: np.ndarray, chosen: bool) -> dict:
        delta, low, high = block_bootstrap_mean(losses - market)
        return {"source": source, "setting": name, "selected": chosen, "bce": float(losses.mean()),
                "vs_market": delta, "low": low, "high": high}

    rows = [row("benchmark", name, contract_losses(p, dataset.y[test]), False)
            for name, p in probability_benchmarks(dataset, splits["train"], test).items()]
    gains, families = [], []
    for name in EXPERIMENT_NAMES:
        if name == "T":
            continue                      # other cutoffs have another market reference
        experiment = get_experiment(name)
        selected = runner.select(experiment)["selected"]
        path = runner.final(experiment)
        scored = json.loads(path.read_text())["trials"]
        path.rename(OUTPUT / f"{name}.json")      # must not look like a final result
        for variant in experiment.variants:
            own = [t["test"] for t in scored if t["variant"] == variant.name]
            losses = np.mean([contract_losses(np.array(s["probabilities"]), np.array(s["labels"]))
                              for s in own], axis=0)
            rows.append(row(name, variant.name, losses, variant.name == selected))
            gains.append(market - losses)
            families.append(name)
    for entry in pl.read_csv(config.RESULTS_DIR / "joint_optimization.csv").to_dicts():
        if entry["config"]:
            c = config.TrainConfig.from_dict({"dropout_kind": "inverted", **json.loads(entry["config"])})
            losses = joint_optimization.fit_and_score(
                c, splits["train"], test, joint_optimization.OUTER_SEEDS)
            rows.append(row("joint optimization", entry["method"], losses,
                            not entry["method"].startswith("untuned")))
    for l2 in (1, 10):
        losses = contract_losses(
            exploration.ridge_correction(l2)(dataset, splits["train"], test), dataset.y[test])
        rows.append(row("ridge", f"h=10, l2={l2}", losses, False))

    table = pl.DataFrame(rows)
    table.write_csv(OUTPUT / "interim_test.csv")
    gains, families = np.array(gains), np.array(families)
    networks = table.filter(pl.col("source").is_in(EXPERIMENT_NAMES))
    with pl.Config(tbl_rows=60, tbl_width_chars=150, float_precision=4, fmt_str_lengths=50):
        print(f"{len(test)} contracts, market BCE {market.mean():.4f}")
        print(table.filter(pl.col("selected") | ~pl.col("source").is_in(EXPERIMENT_NAMES)))
        print(networks.group_by("source", maintain_order=True).agg(
            pl.len().alias("settings"), (pl.col("vs_market") < 0).sum().alias("better"),
            (pl.col("high") < 0).sum().alias("interval_below_0"),
            (pl.col("low") > 0).sum().alias("interval_above_0"),
            pl.col("bce").min().alias("best_bce")))
        print(networks.sort("bce").head(5))
    print("reality check p-value, all settings:", round(reality_check(gains), 3))
    early = ~np.isin(families, ["N1F", "N2F", "C1F", "C2F"])
    print("reality check p-value, early-stopped settings:", round(reality_check(gains[early]), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true", required=True)
    parser.parse_args()
    run()
