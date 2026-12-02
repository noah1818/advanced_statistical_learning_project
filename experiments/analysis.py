"""Turn stored trials into the tables of the paper."""

from __future__ import annotations

import numpy as np
import polars as pl

import config
from data_pipeline.dataset import Preprocessor, load_dataset, split_indices
from data_pipeline.reference import clip_probability
from experiments import runner
from experiments.definitions import Experiment, base_config, get_experiment
from model.baselines import probability_benchmarks
from training.density import assign_groups, group_names
from training.trainer import EVALUATE_EVERY
from training.metrics import (
    binary_cross_entropy, block_bootstrap_mean, brier_score, contract_losses,
)


def trials_frame(trials: list[dict]) -> pl.DataFrame:
    """One row per (variant, seed) with scalar columns only."""
    rows = []
    for t in trials:
        row = {
            "variant": t["variant"], "factor": t["factor"], "value": str(t["value"]),
            "seed": t["seed"], "n_train": t["n_train"], "parameters": t["parameter_count"],
            "alpha": t["alpha"], "beta": t["beta"],
            "best_epoch": t["best_epoch"], "epochs_run": t["epochs_run"],
            "train_seconds": t["train_seconds"],
            "gradient_evaluations": t["gradient_evaluations"],
            "train_bce": t["train"]["bce"], "validation_bce": t["validation"]["bce"],
            "validation_brier": t["validation"]["brier"],
        }
        if "test" in t:
            row |= {"test_bce": t["test"]["bce"], "test_brier": t["test"]["brier"],
                    "gap": t["test"]["bce"] - t["train"]["bce"]}     # G, Eq. 13
        rows.append(row)
    return pl.DataFrame(rows)


def summarize(trials: list[dict]) -> pl.DataFrame:
    """Mean and across-seed standard deviation per variant."""
    frame = trials_frame(trials)
    metrics = [c for c in ("train_bce", "validation_bce", "validation_brier", "test_bce",
                           "test_brier", "gap") if c in frame.columns]
    return frame.group_by("variant", maintain_order=True).agg(
        pl.col("n_train", "parameters").first(),
        *[pl.col(c).mean().alias(c) for c in metrics],
        *[pl.col(c).std().alias(f"{c}_sd") for c in metrics],
        pl.col("alpha", "beta").mean(),
        (pl.col("best_epoch") == 0).mean().alias("share_epoch_0"),
        pl.col("best_epoch", "train_seconds", "gradient_evaluations").mean(),
    )


def group_table(trials: list[dict], reference: str, split: str = "validation") -> pl.DataFrame:
    """Density-group BCE, Δ_g against the matched baseline and group gaps (5.2).

    Differences are paired by seed. ``gap`` is split BCE minus training BCE of
    the same group.
    """
    by_key = {(t["variant"], t["seed"]): t for t in trials}
    rows = []
    for t in trials:
        for group, score in t[split]["groups"].items():
            if score["bce"] is None:
                continue
            base = by_key[reference, t["seed"]][split]["groups"][group]["bce"]
            train_bce = t["train"]["groups"][group]["bce"]
            rows.append({
                "variant": t["variant"], "group": group, "n": score["n"], "bce": score["bce"],
                "delta": score["bce"] - base,
                "mean_abs_correction": score["mean_abs_correction"],
                "gap": None if train_bce is None else score["bce"] - train_bce,
            })
    return pl.DataFrame(rows).group_by("variant", "group", maintain_order=True).agg(
        pl.col("n").first(), pl.col("bce", "delta", "gap", "mean_abs_correction").mean(),
        pl.col("delta").std().alias("delta_sd"),
    )


def mean_contract_losses(trials: list[dict], variant: str, split: str) -> np.ndarray:
    """Per-contract loss averaged over seeds, chronological order."""
    own = [t[split] for t in trials if t["variant"] == variant]
    return np.mean(
        [contract_losses(np.array(s["probabilities"]), np.array(s["labels"])) for s in own], axis=0
    )


def paired_difference(
    trials: list[dict], variant: str, reference: str, split: str = "validation"
) -> tuple[float, float, float]:
    """BCE(variant) - BCE(reference) with a block-bootstrap 95% interval."""
    return block_bootstrap_mean(
        mean_contract_losses(trials, variant, split) - mean_contract_losses(trials, reference, split)
    )


def market_contract_losses(step_s: int, split: str = "validation") -> np.ndarray:
    """Per-contract loss of the market reference p⁰ alone, chronological order."""
    dataset = load_dataset(step_s)
    splits = split_indices(dataset.window_start_ms)
    p = Preprocessor.fit(dataset, splits["train"]).reference(dataset, splits[split])[0]
    return contract_losses(p, dataset.y[splits[split]])


def question_table(names: tuple[str, ...], split: str = "validation") -> pl.DataFrame:
    """One row per experiment: baseline, selected setting, and both against the market.

    ``Δ`` columns are BCE differences with 95% block-bootstrap intervals
    (negative = better). An interval that contains 0 means: no reliable difference.
    On validation the selected setting won on the same contracts, so its Δ is optimistic.
    """
    rows = []
    for name in names:
        experiment = get_experiment(name)
        trials = runner.load_trials(experiment) if split == "validation" else runner.load_final(experiment)
        selected, reference = runner.select(experiment)["selected"], experiment.reference
        market = market_contract_losses(experiment.variant(reference).train_config.step_s, split)
        row = {"experiment": name, "baseline": reference, "selected": selected}
        for label, variant in (("baseline", reference), ("selected", selected)):
            losses = mean_contract_losses(trials, variant, split)
            mean, low, high = block_bootstrap_mean(losses - market)
            row |= {f"{label}_bce": float(losses.mean()),
                    f"{label}_vs_market": f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"}
        mean, low, high = paired_difference(trials, selected, reference, split)
        row["selected_vs_baseline"] = f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"
        row["market_bce"] = float(market.mean())
        rows.append(row)
    return pl.DataFrame(rows)


def test_reality_check(names: tuple[str, ...]) -> dict:
    """White's reality check over EVERY stored setting of ``names`` on the test period."""
    from experiments.interim_test import reality_check
    market = market_contract_losses(config.DEFAULT_STEP_S, "test")
    gains = []
    for name in names:
        experiment = get_experiment(name)
        trials = runner.load_final(experiment)          # load once per experiment
        gains += [market - mean_contract_losses(trials, v.name, "test") for v in experiment.variants]
    gains = np.array(gains)
    upper = np.array([block_bootstrap_mean(-g)[2] for g in gains])
    return {"settings": len(gains), "better_than_market": int((gains.mean(axis=1) > 0).sum()),
            "interval_below_0": int((upper < 0).sum()), "p_value": reality_check(gains)}


def group_paired_differences(
    trials: list[dict], variant: str, reference: str, split: str = "validation"
) -> pl.DataFrame:
    """Δ_g with paired block-bootstrap intervals per density group (Section 5.2)."""
    first = next(t for t in trials if t["variant"] == variant)
    thresholds = np.asarray(first["density_thresholds"])
    groups = assign_groups(np.asarray(first[split]["density"]), thresholds)
    difference = (mean_contract_losses(trials, variant, split)
                  - mean_contract_losses(trials, reference, split))
    rows = []
    for index, name in enumerate(group_names(thresholds)):
        members = groups == index
        if members.any():
            mean, low, high = block_bootstrap_mean(difference, members)
            rows.append({"variant": variant, "group": name, "n": int(members.sum()),
                         "delta": mean, "low": low, "high": high})
    return pl.DataFrame(rows)


def benchmark_table(split: str = "validation", step_s: int | None = None,
                    cutoff_s: int | None = None,
                    aggregation: str = "last") -> pl.DataFrame:
    """Probability-only benchmarks of Section 3.1 on ``split``.

    The last row is the raw market comparison: fresh quotes only, so its ``n``
    may be smaller than for the other rows.
    """
    if split == "test" and (config.VALIDATION_START_MS is None or config.TEST_START_MS is None):
        raise RuntimeError("Freeze the split boundaries in config.py before scoring the test set")
    if step_s is None or cutoff_s is None:
        base = base_config()
        step_s, cutoff_s = step_s or base.step_s, cutoff_s or base.cutoff_s
    dataset = load_dataset(step_s, cutoff_s, aggregation)
    splits = split_indices(dataset.window_start_ms)
    train, target = splits["train"], splits[split]
    on_train = probability_benchmarks(dataset, train, train)
    on_target = probability_benchmarks(dataset, train, target)

    def row(method: str, p: np.ndarray, index: np.ndarray, p_train: np.ndarray,
            train_index: np.ndarray) -> dict:
        bce = binary_cross_entropy(p, dataset.y[index])
        return {"method": method, "n": len(index), f"{split}_bce": bce,
                f"{split}_brier": brier_score(p, dataset.y[index]),
                "gap": bce - binary_cross_entropy(p_train, dataset.y[train_index])}

    rows = [row(m, p, target, on_train[m], train) for m, p in on_target.items()]
    fresh, fresh_train = (i[dataset.market_usable[i]] for i in (target, train))
    if len(fresh) and len(fresh_train):
        rows.append(row("Raw market mid (fresh quotes)",
                        clip_probability(dataset.market_up_mid[fresh]), fresh,
                        clip_probability(dataset.market_up_mid[fresh_train]), fresh_train))
    return pl.DataFrame(rows)


def boundary_report(names: tuple[str, ...]) -> pl.DataFrame:
    """Is the validation optimum of each ordered factor at the edge of its grid?

    'interior' means both neighbours are worse. At an edge the true optimum may
    lie outside the grid. An edge at 0 (no regularization) is a natural limit.
    ``spread`` is the range of mean BCE over the grid and ``seed_sd`` the typical
    across-seed sd: a spread well below the sd means the factor hardly matters.
    """
    rows = []
    for name in names:
        experiment = get_experiment(name)
        trials = runner.load_trials(experiment)
        reference = experiment.variant(experiment.reference)
        factors = (["step_s", "learning_rate"] if name == "R0" else
                   ["weight_decay"] if name.startswith("N1") else
                   ["sam_rho"] if name.startswith("N2") else
                   ["dropout"] if name.startswith("C1") else ["parameters"])
        for factor in factors:
            pool = [v for v in experiment.variants if v.selectable
                    and (v.factor == factor or name in ("R0", "C2", "C2F") or v is reference)]
            levels: dict[float, list[float]] = {}
            sds = []
            for v in pool:
                own = [t for t in trials if t["variant"] == v.name]
                bce = [t["validation"]["bce"] for t in own]
                level = (own[0]["parameter_count"] if factor == "parameters"
                         else getattr(v.train_config, factor))
                levels.setdefault(level, []).append(float(np.mean(bce)))
                sds.append(float(np.std(bce, ddof=1)))
            # R0 is a two-way grid: profile each factor over the other one.
            profile = {level: min(values) for level, values in sorted(levels.items())}
            best = min(profile, key=profile.get)
            ordered = list(profile)
            position = ("lower edge" if best == ordered[0] else
                        "upper edge" if best == ordered[-1] else "interior")
            rows.append({"experiment": name, "factor": factor, "best": float(best),
                         "position": position, "best_bce": profile[best],
                         "spread": max(profile.values()) - min(profile.values()),
                         "seed_sd": float(np.median(sds))})
    return pl.DataFrame(rows)


def stopping_diagnostic(trials: list[dict]) -> pl.DataFrame:
    """Fixed-step runs: where along the run was validation BCE lowest?

    ``bce_at_best_step`` is an ORACLE value (chosen on the same validation
    data), shown only to relate each setting to the length of training.
    """
    rows = []
    for t in trials:
        curve = np.array(t["history"]["validation_bce"])
        rows.append({"variant": t["variant"], "final_bce": t["validation"]["bce"],
                     "best_step": int(curve.argmin()) * EVALUATE_EVERY,
                     "bce_at_best_step": float(curve.min())})
    return pl.DataFrame(rows).group_by("variant", maintain_order=True).mean()


JOINT_FACTORS = ("step_s", "aggregation", "learning_rate", "hidden_widths", "weight_decay", "dropout",
                 "sam_rho", "patience")


def factor_marginals(trials: list[dict]) -> pl.DataFrame:
    """Joint search: validation BCE by factor level, averaged over everything else."""
    frame = pl.DataFrame([
        {**{f: str(t["train_config"][f]) for f in JOINT_FACTORS}, "bce": t["validation"]["bce"],
         "variant": t["variant"]} for t in trials
    ])
    return pl.concat([
        frame.group_by(pl.col(f).alias("level"), maintain_order=True).agg(
            pl.lit(f).alias("factor"), pl.col("variant").n_unique().alias("configurations"),
            pl.col("bce").mean().alias("mean_bce"), pl.col("bce").min().alias("best_bce"))
        for f in JOINT_FACTORS
    ]).select("factor", "level", "configurations", "mean_bce", "best_bce").sort(
        "factor", "mean_bce")


def selection_optimism(trials: list[dict], reference: str) -> pl.DataFrame:
    """How much does picking the best of many configurations flatter it?

    Select on one half of the validation period, score on the other half, and
    vice versa. ``chosen_bce`` is what selection sees, ``held_out_bce`` what it
    gets. Early stopping still used the whole validation period, so even this
    is somewhat optimistic.
    """
    losses = {v: mean_contract_losses(trials, v, "validation")
              for v in dict.fromkeys(t["variant"] for t in trials)}
    n = len(losses[reference])
    first, second = np.arange(n) < n // 2, np.arange(n) >= n // 2
    rows = []
    for name, choose, score in (("first", first, second), ("second", second, first)):
        best = min(losses, key=lambda v: losses[v][choose].mean())
        rows.append({
            "selected_on_half": name, "selected": best,
            "chosen_bce": losses[best][choose].mean(), "held_out_bce": losses[best][score].mean(),
            "reference_chosen_bce": losses[reference][choose].mean(),
            "reference_held_out_bce": losses[reference][score].mean(),
        })
    return pl.DataFrame(rows)


def cutoff_table(trials: list[dict]) -> pl.DataFrame:
    """Experiment T: each τ against its OWN reference on the validation period."""
    rows = []
    for t in summarize(trials).to_dicts():
        train_config = next(x["train_config"] for x in trials if x["variant"] == t["variant"])
        benchmarks = {r["method"]: r["validation_bce"] for r in benchmark_table(
            "validation", train_config["step_s"], train_config["cutoff_s"]).to_dicts()}
        rows.append({"cutoff_s": train_config["cutoff_s"], "residual_mlp": t["validation_bce"],
                     "residual_mlp_sd": t["validation_bce_sd"],
                     "reference": benchmarks["Reference probability"],
                     "diffusion": benchmarks["Diffusion benchmark"],
                     "share_epoch_0": t["share_epoch_0"]})
    return pl.DataFrame(rows).sort("cutoff_s")


def final_table(seeds: tuple[int, ...] = config.SEEDS) -> pl.DataFrame:
    """Table 2: benchmarks, common baseline and the selected variant of each question."""
    rows = benchmark_table("test").rename({"test_bce": "bce", "test_brier": "brier"}).to_dicts()

    def network_row(method: str, experiment: Experiment, variant: str) -> dict:
        summary = summarize(runner.load_final(experiment, seeds)).filter(
            pl.col("variant") == variant).to_dicts()[0]
        return {"method": method, "bce": summary["test_bce"], "brier": summary["test_brier"],
                "gap": summary["gap"], "bce_sd": summary["test_bce_sd"],
                "seconds": summary["train_seconds"]}

    b0 = get_experiment("B0")
    for variant, method in (("linear_correction", "Linear correction"),
                            ("ordinary_mlp", "Ordinary MLP"),
                            ("residual_mlp", "Market-residual MLP + AdamW")):
        rows.append(network_row(method, b0, variant))
    labels = {"N1": "Selected weight decay", "N2": "Selected SAM",
              "C1": "Selected dropout / stopping", "C2": "Selected capacity", "J": "Selected joint configuration"}
    for name, label in labels.items():
        experiment = get_experiment(name)
        selected = runner.select(experiment, seeds)["selected"]
        rows.append(network_row(f"{label} ({name}): {selected}", experiment, selected))
    return pl.DataFrame(rows, infer_schema_length=None).rename(
        {"bce": "test_bce", "brier": "test_brier"})
