"""Predeclared search grids (Table 1, Sections 3.1, 4 and 5).

R0, N1, N2, C1 and C2 change ONE factor of the base recipe at a time. J searches
all tunable parameters jointly. The
base recipe is the market-residual MLP of Table 1, with h and the learning rate
replaced by the validation choice of R0 once R0 has been run.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, replace

import config
from config import TrainConfig

# Capped at 1e-2: with few validation contracts, larger rates win only because early
# stopping catches a lucky epoch, and lr * λ <= 1 would truncate the λ grid.
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)           # Table 1, widened
WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0)   # N1
SAM_RADII = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)  # N2
DROPOUT_RATES = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)   # C1
PATIENCES = (5, 15, 30)                                   # C1
ARCHITECTURES = ((1,), (2,), (4,), (8,), (16,), (32, 16), (128, 64))              # C2
LINEAR_MAX_EPOCHS = 2000                                  # B0: convex, converges slowly
FIXED_STEPS = 1000                                        # N1F, N2F, C1F, C2F
TRAIN_FRACTIONS = (0.25, 0.5, 1.0)                        # C2, nested


@dataclass(frozen=True)
class Variant:
    """One configuration a; trained once per seed."""

    name: str
    factor: str                # which factor this variant changes
    value: float | str         # its value, used as plot axis
    train_config: TrainConfig
    selectable: bool = True    # may win the validation-based selection


@dataclass(frozen=True)
class Experiment:
    name: str
    title: str
    variants: tuple[Variant, ...]
    reference: str             # matched baseline θ_0 (Δ_g in Section 5.2)

    def variant(self, name: str) -> Variant:
        return next(v for v in self.variants if v.name == name)


def is_stable(learning_rate: float, weight_decay: float) -> bool:
    """AdamW multiplies weights by 1 - lr·λ per step: above 1 the sign would flip.

    At exactly 1 the weights are reset to zero before every update, which is the
    strongest decay that still makes sense.
    """
    return learning_rate * weight_decay <= 1 + 1e-12


def base_config() -> TrainConfig:
    """Common recipe: validation choice of R0 if available, else Table 1 defaults."""
    path = config.RESULTS_DIR / "R0" / "selection.json"
    if path.exists():
        stored = json.loads(path.read_text())["selected_config"]
        if stored.keys() == TrainConfig().to_dict().keys():
            return TrainConfig.from_dict(stored)
        print("[note] The stored R0 selection predates a change of TrainConfig; rerun R0.")
    print("[note] No valid R0 selection: using the Table 1 defaults for h and learning rate.")
    return TrainConfig()


def _r0() -> Experiment:
    default = TrainConfig()
    variants = tuple(
        Variant(f"h{h}_{how}_lr{lr:g}", "step_s", h,
                replace(default, step_s=h, aggregation=how, learning_rate=lr))
        for h in config.STEP_CANDIDATES_S for how in config.AGGREGATIONS for lr in LEARNING_RATES
    )
    reference = f"h{default.step_s}_{default.aggregation}_lr{default.learning_rate:g}"
    return Experiment("R0", "Common recipe: grid step h, aggregation and learning rate", variants, reference)


def _b0(base: TrainConfig) -> Experiment:
    """Trained benchmarks of Section 3.1 at the common recipe. Nothing is tuned here."""
    variants = (
        Variant("residual_mlp", "model", "residual_mlp", base),
        Variant("ordinary_mlp", "model", "ordinary_mlp", replace(base, market_residual=False)),
        Variant("linear_correction", "model", "linear_correction", replace(base, hidden_widths=(), max_epochs=LINEAR_MAX_EPOCHS)),
    )
    return Experiment("B0", "Residual MLP against trained benchmarks", variants, "residual_mlp")


def _n1(base: TrainConfig) -> Experiment:
    variants = tuple(
        Variant(f"wd{wd:g}", "weight_decay", wd, replace(base, weight_decay=wd))
        for wd in WEIGHT_DECAYS if is_stable(base.learning_rate, wd)
    )
    return Experiment("N1", "Decoupled weight decay", variants, "wd0")


def _n2(base: TrainConfig) -> Experiment:
    variants = tuple(
        Variant(f"rho{rho:g}", "sam_rho", rho, replace(base, sam_rho=rho, dropout=0.0))
        for rho in SAM_RADII
    )
    return Experiment("N2", "Sharpness-aware minimization", variants, "rho0")


def _c1(base: TrainConfig) -> Experiment:
    dropout_arm = tuple(
        Variant(f"p{p:g}", "dropout", p, replace(base, dropout=p)) for p in DROPOUT_RATES
    )
    # The base patience is already covered by the variant p0.
    patience_arm = tuple(
        Variant(f"q{q}", "patience", q, replace(base, patience=q))
        for q in PATIENCES if q != base.patience
    )
    kind_arm = tuple(
        Variant(f"standard_p{p:g}", "dropout_kind", p, replace(base, dropout=p, dropout_kind="standard"), selectable=False)   # not in the paper
        for p in DROPOUT_RATES if p > 0
    )
    return Experiment("C1", "Dropout and early stopping", dropout_arm + kind_arm + patience_arm, "p0")


def _t(base: TrainConfig) -> Experiment:
    """Cutoff τ. An analysis factor, not a tuned one: a later cutoff gives the
    model AND the reference more information, so BCE falls almost by itself."""
    variants = tuple(
        Variant(f"tau{tau}", "cutoff_s", tau, replace(base, cutoff_s=tau),
                selectable=tau == base.cutoff_s)
        for tau in sorted({base.cutoff_s, *config.CUTOFF_CANDIDATES_S})
    )
    return Experiment("T", "Prediction cutoff", variants, f"tau{base.cutoff_s}")


def _c2(base: TrainConfig) -> Experiment:
    variants = tuple(
        Variant(
            f"{'x'.join(map(str, widths))}_M{fraction:g}", "hidden_widths",
            "x".join(map(str, widths)),
            replace(base, hidden_widths=widths, train_fraction=fraction),
            # Smaller M is an analysis factor, not something to select.
            selectable=fraction == max(TRAIN_FRACTIONS),
        )
        for widths in ARCHITECTURES for fraction in TRAIN_FRACTIONS
    )
    return Experiment("C2", "Capacity and data availability", variants, "32x16_M1")


def _fixed(experiment: Experiment) -> Experiment:
    """Companion of N1, N2, C1 or C2 without early stopping.

    Same grid, seeds and recipe, but exactly ``FIXED_STEPS`` optimizer updates
    and the last model. Early stopping is itself a regularizer and can hide the effect of the
    others; here they act alone. The patience arm of C1 has no meaning here.
    """
    variants = tuple(
        replace(v, train_config=replace(v.train_config, fixed_steps=FIXED_STEPS))
        for v in experiment.variants if v.factor != "patience"
    )
    return Experiment(f"{experiment.name}F", f"{experiment.title}, {FIXED_STEPS} fixed steps",
                      variants, experiment.reference)


def joint_grid() -> list[TrainConfig]:
    """Every combination of the tunable parameters of the paper.

    h, aggregation, learning rate, architecture, weight decay, patience, and either dropout
    or SAM (Section 4.2 disables dropout under SAM). The batch size is fixed
    (Table 1) and M is an analysis factor, so neither is tuned.
    """
    noise = [(p, 0.0) for p in DROPOUT_RATES] + [(0.0, rho) for rho in SAM_RADII if rho > 0]
    return [
        replace(TrainConfig(), step_s=h, aggregation=how, learning_rate=lr, hidden_widths=widths,
                weight_decay=wd, patience=q, dropout=p, sam_rho=rho)
        for h, how, lr, widths, wd, q, (p, rho) in itertools.product(
            config.STEP_CANDIDATES_S, config.AGGREGATIONS, LEARNING_RATES, ARCHITECTURES,
            WEIGHT_DECAYS, PATIENCES, noise)
        if is_stable(lr, wd)
    ]


def _joint_name(c: TrainConfig) -> str:
    widths = "x".join(map(str, c.hidden_widths))
    return (f"h{c.step_s}_{c.aggregation}_lr{c.learning_rate:g}_{widths}_wd{c.weight_decay:g}"
            f"_p{c.dropout:g}_rho{c.sam_rho:g}_q{c.patience}")


def _j(base: TrainConfig) -> Experiment:
    """Random search with a predeclared budget (or the full grid) around no fixed point."""
    grid = joint_grid()
    if config.JOINT_BUDGET is not None and config.JOINT_BUDGET < len(grid):
        grid = random.Random(config.JOINT_SEED).sample(grid, config.JOINT_BUDGET)
    grid = [base] + [c for c in grid if c != base]      # the matched baseline always takes part
    variants = tuple(Variant(_joint_name(c), "joint", _joint_name(c), c) for c in grid)
    return Experiment("J", "Joint search over all tunable parameters", variants, variants[0].name)


FIXED_STEP_NAMES = ("N1F", "N2F", "C1F", "C2F")
EXPERIMENT_NAMES = ("R0", "B0", "N1", "N2", "C1", "C2", *FIXED_STEP_NAMES, "T", "J")


def get_experiment(name: str) -> Experiment:
    if name == "R0":
        return _r0()
    builders = {"B0": _b0, "N1": _n1, "N2": _n2, "C1": _c1, "C2": _c2, "T": _t, "J": _j}
    if name in FIXED_STEP_NAMES:
        return _fixed(builders[name[:-1]](base_config()))
    return builders[name](base_config())
