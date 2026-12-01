"""Figures of the paper. ``split`` is 'validation' until the final stage has run."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from experiments import analysis
from experiments.definitions import ARCHITECTURES, TRAIN_FRACTIONS, Experiment
from plot_style import AQUA, BLUE, MARKERS, MUTED, ORANGE, SERIES
from training.metrics import reliability_bins
from training.trainer import EVALUATE_EVERY

SPLIT_COLORS = {"train": BLUE, "validation": ORANGE, "test": AQUA}


def save(figure, name: str) -> None:
    directory = config.RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.pdf")


def _mean_sd(trials: list[dict], variant: str, get) -> tuple[float, float]:
    values = [get(t) for t in trials if t["variant"] == variant]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def plot_learning_curves(trials: list[dict], variants: list[str]):
    """BCE per epoch, epoch 0 = untrained; thin lines are seeds, thick lines their mean.

    The mean is drawn only where every seed is still training, because early
    stopping would otherwise change the set being averaged.
    """
    figure, axes = plt.subplots(1, len(variants), figsize=(4.5 * len(variants), 3.4),
                                sharey=True, squeeze=False)
    for axis, variant in zip(axes[0], variants):
        own = [t for t in trials if t["variant"] == variant]
        shortest = min(len(t["history"]["train_bce"]) for t in own)
        for split in ("train", "validation"):
            curves = [t["history"][f"{split}_bce"] for t in own]
            for curve in curves:
                axis.plot(range(len(curve)), curve, color=SPLIT_COLORS[split],
                          alpha=0.2, linewidth=0.8)
            axis.plot(range(shortest), np.mean([c[:shortest] for c in curves], axis=0),
                      color=SPLIT_COLORS[split], label=split)
        fixed = own[0]["train_config"]["fixed_steps"] is not None
        axis.set(title=variant, xlabel=f"evaluation (every {EVALUATE_EVERY} steps)" if fixed else "epoch")
    axes[0][0].set_ylabel("BCE")
    axes[0][0].legend()
    return figure


def plot_factor(trials: list[dict], experiment: Experiment, factor: str, label: str,
                split: str = "validation"):
    """Figure 2 style: BCE, Brier score and runtime against one factor (mean ± sd)."""
    variants = [v for v in experiment.variants if v.factor == factor]
    # Reference-valued variants of another arm still belong on this axis.
    reference = experiment.variant(experiment.reference)
    if reference not in variants:
        variants.append(reference)
    variants.sort(key=lambda v: getattr(v.train_config, factor))
    ticks = [f"{getattr(v.train_config, factor):g}" for v in variants]
    x = np.arange(len(variants))
    panels = (
        ("BCE", lambda t: t[split]["bce"]),
        ("Brier score", lambda t: t[split]["brier"]),
        ("training time (s)", lambda t: t["train_seconds"]),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for axis, (title, get) in zip(axes, panels):
        mean, sd = zip(*(_mean_sd(trials, v.name, get) for v in variants))
        axis.errorbar(x, mean, yerr=sd, color=SPLIT_COLORS[split] if "time" not in title else MUTED,
                      marker="o", capsize=3)
        axis.set(title=title if "time" in title else f"{split} {title}", xlabel=label)
        axis.set_xticks(x, ticks)
    return figure


def plot_capacity(trials: list[dict], split: str = "validation"):
    """Figure 3, left panel: BCE against the number of training contracts."""
    figure, axis = plt.subplots(figsize=(6.5, 3.8))
    for widths, color, marker in zip(ARCHITECTURES, SERIES, MARKERS):
        name = "x".join(map(str, widths))
        variants = [f"{name}_M{fraction:g}" for fraction in TRAIN_FRACTIONS]
        n_train = [next(t["n_train"] for t in trials if t["variant"] == v) for v in variants]
        mean, sd = zip(*(_mean_sd(trials, v, lambda t: t[split]["bce"]) for v in variants))
        axis.errorbar(n_train, mean, yerr=sd, color=color, marker=marker, capsize=3,
                      label=f"d → {name.replace('x', ' → ')} → 1")
    axis.set(title=f"{split} BCE by capacity", xlabel="training contracts M", ylabel="BCE")
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_density_effects(trials: list[dict], reference: str, variants: list[str],
                         split: str = "validation"):
    """Δ_g against the matched baseline per density group (Section 5.2)."""
    table = analysis.group_table(trials, reference, split).to_dicts()
    groups = list(dict.fromkeys(row["group"] for row in table))
    figure, axis = plt.subplots(figsize=(1.1 * len(variants) + 4, 3.6))
    for i, (group, color, marker) in enumerate(zip(groups, SERIES, MARKERS)):
        rows = {row["variant"]: row for row in table if row["group"] == group}
        x = np.arange(len(variants)) + (i - (len(groups) - 1) / 2) * 0.15
        axis.errorbar(x, [rows[v]["delta"] for v in variants],
                      yerr=[rows[v]["delta_sd"] for v in variants], linestyle="none", capsize=3,
                      color=color, marker=marker,
                      label=f"{group} density (n={rows[variants[0]]['n']})")
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.set_xticks(np.arange(len(variants)), variants)
    axis.set(title=f"{split} BCE change vs {reference}", ylabel=r"$\Delta_g$")
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_reliability(trials: list[dict], variants: list[str], split: str = "validation",
                     n_bins: int = 5):
    """Reliability diagram of the seed-averaged probability."""
    figure, axis = plt.subplots(figsize=(6, 4.2))
    axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    for variant, color, marker in zip(variants, SERIES, MARKERS):
        own = [t[split] for t in trials if t["variant"] == variant]
        p = np.mean([s["probabilities"] for s in own], axis=0)
        bins = reliability_bins(p, np.array(own[0]["labels"]), n_bins)
        axis.plot(bins["mean_prediction"], bins["observed_frequency"], marker=marker, color=color,
                  label=variant)
    axis.set(title=f"{split} calibration", xlabel="mean predicted probability",
             ylabel="observed frequency", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_correction_size(trials: list[dict], variants: list[str], split: str = "validation"):
    """Mean |g_θ| per density group (Section 4.1), averaged over seeds."""
    table = analysis.group_table(trials, variants[0], split).to_dicts()
    groups = list(dict.fromkeys(row["group"] for row in table))
    figure, axis = plt.subplots(figsize=(1.1 * len(variants) + 4, 3.4))
    for group, color, marker in zip(groups, SERIES, MARKERS):
        rows = {row["variant"]: row for row in table if row["group"] == group}
        axis.plot(variants, [rows[v]["mean_abs_correction"] for v in variants], marker=marker,
                  color=color, label=f"{group} density (n={rows[variants[0]]['n']})")
    axis.set(title=f"{split}: mean absolute correction", ylabel=r"mean $|g_\theta|$ (log-odds)",
             ylim=(0, None))
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure
