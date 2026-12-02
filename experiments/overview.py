"""Summary figures over all experiments (validation and rolling folds, never test).

    python -m experiments.overview        writes results/figures/overview_*.png and .pdf
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

import config
from experiments import analysis, plots, runner
from experiments.definitions import ARCHITECTURES, get_experiment
from plot_style import AQUA, BLUE, MUTED, ORANGE, SERIES, apply_style
from training.trainer import EVALUATE_EVERY

# One hue, light = low (good) BCE, dark = high (bad) BCE.
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#e8f2fe", "#84b9f3", "#257de0", "#0e3d7e"])


def _trials(name: str) -> tuple:
    experiment = get_experiment(name)
    return experiment, runner.load_trials(experiment)


def _values(trials: list[dict], variant: str, key: str = "validation") -> list[float]:
    return [t[key]["bce"] for t in trials if t["variant"] == variant]


def _reference_bce() -> float:
    table = analysis.benchmark_table("validation")
    return table.filter(pl.col("method") == "Reference probability")["validation_bce"][0]


def _reference_line(axis, value: float) -> None:
    axis.axhline(value, color=MUTED, linestyle="--", linewidth=1, label="market reference")


FACTORS = {"N1": ("weight_decay", "weight decay λ"), "N2": ("sam_rho", "SAM radius ρ"),
           "C1": ("dropout", "dropout p")}


def plot_regularization_strength(questions: tuple[str, ...] = ("N1", "N2", "C1")):
    """Validation BCE per setting, with early stopping and with 1000 fixed steps."""
    figure, axes = plt.subplots(1, len(questions), figsize=(4.4 * len(questions) + 0.8, 3.8),
                                sharey=True, squeeze=False)
    axes = axes[0]
    reference = _reference_bce()
    for axis, name in zip(axes, questions):
        factor, label = FACTORS[name]
        for suffix, color, marker, text in (("", BLUE, "o", "early stopping"),
                                            ("F", ORANGE, "s", "1000 fixed steps")):
            experiment, trials = _trials(name + suffix)
            base = experiment.variant(experiment.reference)
            variants = sorted([v for v in experiment.variants if v.factor == factor],
                              key=lambda v: getattr(v.train_config, factor))
            assert base in variants
            values = [_values(trials, v.name) for v in variants]
            x = np.arange(len(variants))
            axis.plot(x, [np.mean(v) for v in values], color=color, marker=marker, label=text)
            axis.fill_between(x, [min(v) for v in values], [max(v) for v in values],
                              color=color, alpha=0.15, linewidth=0)
        axis.set_xticks(x, [f"{getattr(v.train_config, factor):g}" for v in variants], rotation=45)
        _reference_line(axis, reference)
        axis.set(yscale="log", xlabel=label, title=f"{name}: {label}")
    axes[0].set_ylabel("validation BCE (log scale)")
    low, high = axes[0].get_ylim()
    ticks = [t for t in (0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3) if low <= t <= high]
    axes[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].set_ylim(low, high)
    for axis in axes:
        axis.minorticks_off()
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_decay_trajectories(variants: tuple[str, ...] = ("wd0", "wd1", "wd10")):
    """Training and validation BCE along 1000 steps for three decay strengths."""
    _, trials = _trials("N1F")
    reference = _reference_bce()
    figure, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.4), sharey=True)
    for axis, variant in zip(axes, variants):
        own = [t for t in trials if t["variant"] == variant]
        for split, color in (("train", BLUE), ("validation", ORANGE)):
            curves = np.array([t["history"][f"{split}_bce"] for t in own])
            steps = np.arange(curves.shape[1]) * EVALUATE_EVERY
            axis.plot(steps, curves.mean(axis=0), color=color, label=split)
            axis.fill_between(steps, curves.min(axis=0), curves.max(axis=0), color=color,
                              alpha=0.15, linewidth=0)
        _reference_line(axis, reference)
        axis.set(title=f"λ = {variant[2:]}", xlabel="optimizer step")
    axes[0].set_ylabel("BCE")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_decay_heatmap():
    """Validation BCE by weight decay and number of steps."""
    experiment, trials = _trials("N1F")
    checkpoints = np.array([0, 20, 50, 100, 200, 400, 700, 1000])
    rows = [np.mean([t["history"]["validation_bce"] for t in trials if t["variant"] == v.name],
                    axis=0)[checkpoints // EVALUATE_EVERY] for v in experiment.variants]
    return _heatmap(np.array(rows), [f"{v.train_config.weight_decay:g}" for v in experiment.variants],
                    checkpoints, "weight decay λ", "optimizer steps",
                    "N1F: validation BCE, mean of 5 seeds", vmax=1.2)


def plot_capacity_gap():
    """C2F at full M: training against validation BCE by architecture."""
    _, trials = _trials("C2F")
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(ARCHITECTURES))
    names = ["x".join(map(str, w)) for w in ARCHITECTURES]
    for split, color, marker in (("train", BLUE, "o"), ("validation", ORANGE, "s")):
        values = [_values(trials, f"{name}_M1", split) for name in names]
        axis.plot(x, [np.mean(v) for v in values], color=color, marker=marker, label=split)
        axis.fill_between(x, [min(v) for v in values], [max(v) for v in values], color=color,
                          alpha=0.15, linewidth=0)
    _reference_line(axis, _reference_bce())
    axis.set_xticks(x, names)
    axis.set(title="C2F: capacity without early stopping", xlabel="hidden widths", ylabel="BCE")
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_recipe_heatmaps():
    """R0: validation BCE by step h and learning rate, for both aggregations."""
    experiment, trials = _trials("R0")
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    matrices = {}
    for how in config.AGGREGATIONS:
        own = [v for v in experiment.variants if v.train_config.aggregation == how]
        steps = sorted({v.train_config.step_s for v in own})
        rates = sorted({v.train_config.learning_rate for v in own})
        matrix = np.empty((len(steps), len(rates)))
        for v in own:
            matrix[steps.index(v.train_config.step_s), rates.index(v.train_config.learning_rate)] = (
                np.mean(_values(trials, v.name)))
        matrices[how] = matrix
    low, high = (f(m.min() if f is min else m.max() for m in matrices.values()) for f in (min, max))
    for axis, (how, matrix) in zip(axes, matrices.items()):
        _heatmap(matrix, steps, [f"{r:g}" for r in rates], "step h (s)", "learning rate",
                 f"R0: {'previous tick' if how == 'last' else 'interval mean'}",
                 vmin=low, vmax=high, axis=axis, digits=4)
    return figure


def plot_joint_search():
    """J: every configuration, sorted; the winner is the tail of a distribution."""
    experiment, trials = _trials("J")
    means = {v.name: np.mean(_values(trials, v.name)) for v in experiment.variants}
    ordered = np.sort(list(means.values()))
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.plot(np.arange(1, len(ordered) + 1), ordered, color=BLUE, label="configurations, sorted")
    _reference_line(axis, _reference_bce())
    base = means[experiment.reference]
    axis.plot(np.searchsorted(ordered, base) + 1, base, "s", color=ORANGE, label="untuned baseline")
    axis.plot(1, ordered[0], "^", color=AQUA, markersize=9, label="selected configuration")
    axis.set(title="J: joint search, validation BCE", xlabel="rank", ylabel="validation BCE")
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def plot_selected_vs_rolling():
    """Selected joint configuration: validation against rolling folds."""
    from experiments import exploration as X
    experiment, trials = _trials("J")
    selected = runner.select(experiment)["selected"]
    rows = []
    for text, name in (("untuned", experiment.reference), ("selected", selected)):
        c = experiment.variant(name).train_config
        idea = X.Idea(text, X.network(c), c.step_s, c.aggregation)
        rows.append((text, float(np.mean(_values(trials, name))), X.evaluate(idea)[1].mean()))
    c = experiment.variant(selected).train_config
    market = X.evaluate(X.Idea("market", X.reference_only, c.step_s, c.aggregation))[1].mean()
    rows.append(("market reference", _reference_bce(), market))
    # Both periods differ in difficulty, so only differences to the market compare.
    _, market_validation, market_rolling = rows.pop()
    figure, axis = plt.subplots(figsize=(7, 2.6))
    y = np.arange(len(rows))[::-1]
    for (column, market, color, marker, text) in (
            (1, market_validation, ORANGE, "s", "validation (used to select)"),
            (2, market_rolling, BLUE, "o", "rolling folds (later contracts)")):
        values = [r[column] - market for r in rows]
        axis.plot(values, y, marker, linestyle="none", color=color, label=text)
        for value, row in zip(values, y):
            axis.annotate(f"{value:+.3f}", (value, row), xytext=(0, 9), ha="center",
                          textcoords="offset points", fontsize=9)
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks(y, [r[0] for r in rows])
    axis.set(title="Does the tuned configuration hold up?", ylim=(-0.5, 1.6),
             xlabel="BCE difference to the market (negative = better)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2)
    return figure


def plot_rolling_ranking(top: int | None = None):
    """Forest plot of exploration.csv: BCE difference to the market reference."""
    table = pl.read_csv(config.RESULTS_DIR / "exploration.csv").filter(
        ~pl.col("idea").str.contains("reference p0")).unique("idea", maintain_order=True)
    keep = ["ridge correction, h=30 last, l2=1", "recalibrated reference, l2=0.1",
            "residual MLP, SAM 0.1", "residual MLP, h=60 mean, lr=0.03",
            "residual MLP, h=30 mean, lr=0.001", "residual MLP (baseline)",
            "residual MLP, dropout 0.5", "residual MLP, weight decay 10", "residual MLP, h=1",
            "linear correction (AdamW)", "market + diffusion blend, l2=0.1", "ordinary MLP"]
    table = table.filter(pl.col("idea").is_in(keep)).sort("delta_vs_reference", descending=True)
    figure, axis = plt.subplots(figsize=(8, 4.2))
    y = np.arange(table.height)
    axis.errorbar(table["delta_vs_reference"], y,
                  xerr=[table["delta_vs_reference"] - table["low"],
                        table["high"] - table["delta_vs_reference"]],
                  fmt="o", color=BLUE, capsize=3, markersize=6)
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks(y, table["idea"])
    axis.set(title=f"Rolling folds (n = {table['n'][0]}): BCE difference to the market, 95% interval",
             xlabel="negative = better than the market")
    return figure


def plot_dropout_and_steps():
    """Dropout rate against training length on rolling folds (fixed epochs, τ = 120 s)."""
    table = pl.read_csv(config.RESULTS_DIR / "dropout_by_rate.csv").filter(
        (pl.col("tau") == 120) & pl.col("kind").is_in(["none", "inverted"])).sort("p", "epochs")
    rates, epochs = (table[c].unique().sort().to_list() for c in ("p", "epochs"))
    matrix = table["bce"].to_numpy().reshape(len(rates), len(epochs))
    return _heatmap(matrix, [f"{p:g}" for p in rates], epochs, "dropout p", "epochs",
                    "Inverted dropout: out-of-fold BCE")


def plot_joint_optimization():
    """Nested joint optimization: tuned score against the untouched validation score."""
    table = pl.read_csv(config.RESULTS_DIR / "joint_optimization.csv")
    # The two periods differ in difficulty: compare differences to the market.
    inner = table["inner_bce"].to_numpy() - table["inner_bce"][0]
    outer = table["validation_bce"].to_numpy() - table["validation_bce"][0]
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(table.height - 1)[::-1]
    for low, high, row in zip(inner[1:], outer[1:], y):
        axis.plot([low, high], [row, row], color="#c2c2c2", linewidth=2, zorder=1)
    axis.plot(inner[1:], y, "o", linestyle="none", color=BLUE,
              label="rolling folds in training (tuned on)")
    axis.plot(outer[1:], y, "s", linestyle="none", color=ORANGE,
              label="validation (not used by the tuner)")
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks(y, table["method"][1:])
    axis.set(title="Joint optimization of all parameters",
             xlabel="BCE difference to the market (negative = better)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2)
    return figure


def plot_cutoffs():
    """T: residual MLP and references by prediction cutoff."""
    table = analysis.cutoff_table(_trials("T")[1])
    figure, axis = plt.subplots(figsize=(6.5, 3.4))
    for column, text, color, marker in (("residual_mlp", "residual MLP", BLUE, "o"),
                                        ("reference", "market reference", ORANGE, "s"),
                                        ("diffusion", "diffusion benchmark", AQUA, "^")):
        axis.plot(table["cutoff_s"], table[column], color=color, marker=marker, label=text)
    axis.set(title="T: later cutoffs are easier for everyone", xlabel="cutoff τ (s)",
             ylabel="validation BCE")
    axis.set_xticks(table["cutoff_s"])
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def _heatmap(matrix, row_labels, column_labels, y_label, x_label, title, vmin=None, vmax=None,
             axis=None, digits=3):
    figure = None
    if axis is None:
        figure, axis = plt.subplots(figsize=(1.0 * len(column_labels) + 2, 0.42 * len(row_labels) + 1.4))
    image = axis.imshow(matrix, aspect="auto", cmap=SEQUENTIAL, vmin=vmin, vmax=vmax)
    low, high = image.get_clim()
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, f"{value:.{digits}f}", ha="center", va="center", fontsize=8,
                  color="#ffffff" if value > low + 0.55 * (high - low) else "#191919")
    axis.set_xticks(range(len(column_labels)), column_labels)
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.grid(False)
    axis.set(title=title, xlabel=x_label, ylabel=y_label)
    return figure


def plot_c2_capacity():
    """C2: validation BCE against training-set size, one line per architecture."""
    return plots.plot_capacity(_trials("C2")[1])


def plot_c2_density():
    """C2: BCE change per density group against the baseline architecture."""
    experiment, trials = _trials("C2")
    return plots.plot_density_effects(trials, experiment.reference,
                                      [v.name for v in experiment.variants if v.selectable])


FIGURES = {
    "regularization_strength": plot_regularization_strength,
    "c2_capacity": plot_c2_capacity,
    "c2_density": plot_c2_density,
    "decay_trajectories": plot_decay_trajectories,
    "decay_steps_heatmap": plot_decay_heatmap,
    "capacity_gap": plot_capacity_gap,
    "recipe_heatmaps": plot_recipe_heatmaps,
    "joint_search": plot_joint_search,
    "selected_vs_rolling": plot_selected_vs_rolling,
    "joint_optimization": plot_joint_optimization,
    "rolling_ranking": plot_rolling_ranking,
    "dropout_steps_heatmap": plot_dropout_and_steps,
    "cutoffs": plot_cutoffs,
}


def save_all() -> None:
    apply_style()
    directory = config.RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for name, plot in FIGURES.items():
        figure = plot()
        for suffix in ("png", "pdf"):
            figure.savefig(directory / f"overview_{name}.{suffix}")
        plt.close(figure)


if __name__ == "__main__":
    save_all()
