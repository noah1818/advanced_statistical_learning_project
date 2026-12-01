"""Observation-density groups shared by all four questions (Section 5.2, Eq. 18)."""

from __future__ import annotations

import numpy as np

from training.metrics import binary_cross_entropy


def density_thresholds(density_train: np.ndarray) -> np.ndarray:
    """Tertiles of K_k on the training set; coinciding thresholds are merged."""
    return np.unique(np.quantile(density_train, [1 / 3, 2 / 3]))


def group_names(thresholds: np.ndarray) -> list[str]:
    return ["low", "medium", "high"] if len(thresholds) == 2 else ["low", "high"]


def assign_groups(density: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Group index per contract; thresholds stay frozen for validation and test."""
    return np.searchsorted(thresholds, density, side="left")


def group_scores(
    p: np.ndarray, y: np.ndarray, density: np.ndarray, thresholds: np.ndarray,
    correction: np.ndarray | None = None,
) -> dict[str, dict]:
    """R̂_{D,g} and |D_g| per group; empty groups are not scored.

    With ``correction`` also the mean absolute correction |g_θ| (Section 4.1).
    """
    groups = assign_groups(density, thresholds)
    scores = {}
    for index, name in enumerate(group_names(thresholds)):
        members = groups == index
        scores[name] = {
            "n": int(members.sum()),
            "bce": binary_cross_entropy(p[members], y[members]) if members.any() else None,
            "mean_abs_correction": (
                float(np.abs(correction[members]).mean())
                if correction is not None and members.any() else None
            ),
        }
    return scores
