"""Inverted against standard dropout, outside the prespecified protocol.

    python -m experiments.dropout_comparison

Rolling-origin folds of ``exploration.py`` (train + validation period only).
Every (kind, p, τ) is trained for a FIXED number of epochs and scored on later
contracts, so early stopping cannot hide the effect. For each τ and number of
epochs, the rate of each kind is also chosen on the first half of the scored
contracts and evaluated on the second half, and vice versa: comparing both
kinds at the same p is unfair, because the same p regularizes them differently.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from joblib import Parallel, delayed
from torch.nn.functional import binary_cross_entropy_with_logits

import config
from data_pipeline.dataset import Preprocessor
from experiments import exploration
from model.MLP import MLP, decay_parameter_groups
from training.metrics import block_bootstrap_mean, contract_losses

RATES = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
CHECKPOINTS = (20, 50, 100, 150)          # epochs
BASE = exploration.BASE
SETTINGS = [("none", 0.0)] + [(k, p) for k in ("inverted", "standard") for p in RATES]


def fold_losses(cutoff_s: int, kind: str, p: float, fold: int, seed: int) -> dict[int, np.ndarray]:
    torch.set_num_threads(1)
    dataset, end = exploration.development_set(BASE.step_s, cutoff_s)
    train, test = exploration.rolling_folds(end)[fold]
    preprocessor = Preprocessor.fit(dataset, train)
    a, b = preprocessor.transform(dataset, train), preprocessor.transform(dataset, test)
    X, z, y = (torch.from_numpy(v) for v in (a.X, a.reference_logit, a.y))
    X_test, z_test = torch.from_numpy(b.X), torch.from_numpy(b.reference_logit)
    torch.manual_seed(seed)
    model = MLP(X.shape[1], BASE.hidden_widths, p, dropout_kind="inverted" if p == 0 else kind)
    optimizer = torch.optim.AdamW(decay_parameter_groups(model, BASE.weight_decay),
                                  lr=BASE.learning_rate)
    shuffle, losses = torch.Generator().manual_seed(seed), {}
    for epoch in range(1, max(CHECKPOINTS) + 1):
        model.train()
        for batch in torch.randperm(len(y), generator=shuffle).split(BASE.batch_size):
            optimizer.zero_grad(set_to_none=True)
            binary_cross_entropy_with_logits(model(X[batch], z[batch]), y[batch]).backward()
            optimizer.step()
        if epoch in CHECKPOINTS:
            losses[epoch] = contract_losses(model.predict(X_test, z_test)[0].numpy(), b.y)
    return losses


def run() -> tuple[pl.DataFrame, pl.DataFrame]:
    jobs = [(tau, kind, p, fold, seed) for tau in config.CUTOFF_CANDIDATES_S
            for kind, p in SETTINGS for fold in range(exploration.N_FOLDS)
            for seed in exploration.SEEDS]
    stored = dict(zip(jobs, Parallel(n_jobs=-1)(delayed(fold_losses)(*job) for job in jobs)))

    def oof(tau, kind, p, epoch):
        return np.concatenate([
            np.mean([stored[tau, kind, p, f, s][epoch] for s in exploration.SEEDS], axis=0)
            for f in range(exploration.N_FOLDS)])

    by_rate, best = [], []
    for tau in config.CUTOFF_CANDIDATES_S:
        for epoch in CHECKPOINTS:
            losses = {setting: oof(tau, *setting, epoch) for setting in SETTINGS}
            for (kind, p), values in losses.items():
                by_rate.append({"tau": tau, "epochs": epoch, "kind": kind, "p": p,
                                "bce": float(values.mean())})
            half = np.arange(len(losses["none", 0.0])) < len(losses["none", 0.0]) // 2
            chosen = {}
            for kind in ("inverted", "standard"):
                values = np.empty(len(half))
                for choose in (half, ~half):
                    rate = min(RATES, key=lambda p: losses[kind, p][choose].mean())
                    values[~choose] = losses[kind, rate][~choose]
                chosen[kind] = values
            delta, low, high = block_bootstrap_mean(chosen["standard"] - chosen["inverted"])
            best.append({"tau": tau, "epochs": epoch, "no_dropout": float(losses["none", 0.0].mean()),
                         "inverted": float(chosen["inverted"].mean()),
                         "standard": float(chosen["standard"].mean()),
                         "standard_minus_inverted": delta, "low": low, "high": high})
    return pl.DataFrame(by_rate), pl.DataFrame(best)


if __name__ == "__main__":
    by_rate, best = run()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    by_rate.write_csv(config.RESULTS_DIR / "dropout_by_rate.csv")
    best.write_csv(config.RESULTS_DIR / "dropout_best_rate.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=160, float_precision=4):
        print(best)
        print(by_rate.filter(pl.col("epochs") == 100).pivot(on=["kind"], index=["tau", "p"], values="bce"))
