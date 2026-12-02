"""Assemble, cache, split and standardize D_M = {(X_k, Y_k)} (Sections 2-3.2)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

import config
from data_pipeline import features as F
from data_pipeline import reference as R
from data_pipeline.contracts import build_contracts, label_report, tick_report
from data_pipeline.ingest import scan_events

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class ContractDataset:
    """All valid binary contracts for one step h, in chronological order."""

    X: np.ndarray                  # (M, N+1, q), NaN where missing
    y: np.ndarray                  # (M,) in {0, 1}
    window_start_ms: np.ndarray    # T_k
    density: np.ndarray            # K_k
    market_up_mid: np.ndarray      # m^U at τ, NaN without any usable book side
    market_usable: np.ndarray      # quote valid and fresh at τ (Section 2.2)
    diffusion: np.ndarray          # p^dig of Eq. 9, unclipped, NaN if unavailable
    step_s: int
    fingerprint: str               # hash of data and configuration

    def __len__(self) -> int:
        return len(self.y)

    @property
    def input_dim(self) -> int:
        """d: grid features plus reference probability and fallback flag."""
        return self.X.shape[1] * self.X.shape[2] + 2


# ------------------------------------------------------------------- building
def _quotes(frame: pl.DataFrame, start_ms: int) -> F.Quotes:
    return F.Quotes(
        frame["recv_ms"].to_numpy() - start_ms,
        *(frame[name].to_numpy() for name in ("bid", "ask", "bid_size", "ask_size")),
    )


def _trades(frame: pl.DataFrame, start_ms: int) -> F.Trades:
    return F.Trades(frame["recv_ms"].to_numpy() - start_ms, frame["size"].to_numpy())


def load_contract_events(
    events: pl.DataFrame, contract: dict, cutoff_ms: int
) -> F.ContractEvents:
    """Extract H_{τ,k} from a frame sorted by ``recv_ms, row_id``.

    Pre-open quotes of the same market are kept: they are a demonstrably
    available pre-round state. Nothing received after τ is kept.
    """
    start = contract["window_start_ms"]
    first = events["recv_ms"].search_sorted(start - config.CONTRACT_MS, side="left")
    last = events["recv_ms"].search_sorted(start + cutoff_ms, side="right")
    window = events[first:last]
    up = window.filter(pl.col("market_id") == contract["market_id"])
    spot = window.filter(pl.col("venue") == "binance_spot")
    is_bbo = pl.col("type") == "bbo"
    strike_recv = contract["strike_recv_ms"]
    return F.ContractEvents(
        up_quotes=_quotes(up.filter(is_bbo), start),
        up_trades=_trades(up.filter(~is_bbo), start),
        spot_quotes=_quotes(spot.filter(is_bbo), start),
        spot_trades=_trades(spot.filter(~is_bbo), start),
        strike=float("nan") if contract["strike"] is None else contract["strike"],
        strike_elapsed_ms=float("inf") if strike_recv is None else strike_recv - start,
    )


def _invalid_reason(events: F.ContractEvents, cutoff_ms: int) -> str | None:
    """Prespecified exclusion; does not look at the outcome.

    Only recorder outages are excluded. Stale or missing quotes of one venue
    stay in the sample and use the fallbacks of Section 2.2.
    """
    received = np.sort(np.concatenate([
        part.elapsed_ms
        for part in (events.up_quotes, events.up_trades, events.spot_quotes, events.spot_trades)
    ]))
    if F.max_gap_ms(received, cutoff_ms) > config.MAX_RECORDER_GAP_MS:
        return "recorder_gap"
    return None


def _fingerprint(events_dir: Path, contracts: pl.DataFrame, cutoff_s: int) -> str:
    content = {
        "n_rows": json.loads((events_dir / "meta.json").read_text())["n_rows"],
        "contracts": contracts.select("window_start_ms", "market_id", "strike", "outcome").rows(),
        "cutoff_s": cutoff_s,
        "rules": (config.MAX_RECORDER_GAP_MS, config.MAX_QUOTE_AGE_MS, config.VOLATILITY_FLOOR,
                  config.DIFFUSION_STEP_S),
        "feature_version": F.FEATURE_VERSION,
    }
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()[:16]


def build_datasets(
    step_candidates_s: tuple[int, ...] = config.STEP_CANDIDATES_S,
    cutoff_s: int = config.CUTOFF_S,
    events_dir: Path = config.EVENTS_DIR,
    datasets_dir: Path = config.DATASETS_DIR,
    batch_contracts: int = 24,
) -> dict:
    """Build one cached dataset per step h and aggregation for ONE cutoff τ.

    Validity is always judged up to the largest candidate τ, so every cutoff
    uses exactly the same contracts and splits.
    """
    events_dir, datasets_dir = Path(events_dir), Path(datasets_dir)
    cutoff_ms = cutoff_s * 1000
    validity_ms = max(*config.CUTOFF_CANDIDATES_S, cutoff_s) * 1000
    grids = {h: F.make_grid_ms(cutoff_s, h) for h in step_candidates_s}
    diffusion_grid = F.make_grid_ms(cutoff_s, config.DIFFUSION_STEP_S)
    contracts = build_contracts(events_dir)
    fingerprint = _fingerprint(events_dir, contracts, cutoff_s)

    X = {(h, how): [] for h in grids for how in config.AGGREGATIONS}
    diffusion: list[float] = []
    y, starts, density, market_mid, market_usable = [], [], [], [], []
    excluded: dict[str, int] = {}
    rows = contracts.to_dicts()
    for first in range(0, len(rows), batch_contracts):
        batch = rows[first:first + batch_contracts]
        # Rows are pruned by parquet statistics, so memory stays bounded.
        frame = (
            scan_events(events_dir)
            .filter(pl.col("recv_ms").is_between(
                batch[0]["window_start_ms"] - config.CONTRACT_MS,
                batch[-1]["window_start_ms"] + validity_ms,
            ))
            .select("recv_ms", "row_id", "type", "venue", "market_id",
                    "bid", "ask", "bid_size", "ask_size", "size")
            .collect()
            .sort("recv_ms", "row_id")
        )
        for contract in batch:
            events = load_contract_events(frame, contract, cutoff_ms)
            reason = _invalid_reason(
                load_contract_events(frame, contract, validity_ms), validity_ms)
            if reason is None and contract["label"] is None:
                reason = "flat" if contract["outcome"] == "flat" else "unlabelled"
            if reason is not None:
                excluded[reason] = excluded.get(reason, 0) + 1
                continue
            for h, grid in grids.items():
                for how in config.AGGREGATIONS:
                    X[h, how].append(F.build_features(events, grid, how))
            diffusion.append(R.diffusion_probability(events, diffusion_grid))
            mid, _, usable = R.market_probability(events, cutoff_ms)
            y.append(contract["label"])
            starts.append(contract["window_start_ms"])
            density.append(F.observation_density(events, cutoff_ms))
            market_mid.append(mid)
            market_usable.append(usable)

    datasets_dir.mkdir(parents=True, exist_ok=True)
    for h, how in X:
        np.savez_compressed(
            dataset_path(h, cutoff_s, how, datasets_dir),
            X=np.asarray(X[h, how], dtype=np.float32),
            y=np.asarray(y, dtype=np.int8),
            window_start_ms=np.asarray(starts, dtype=np.int64),
            density=np.asarray(density, dtype=np.int64),
            market_up_mid=np.asarray(market_mid, dtype=np.float64),
            market_usable=np.asarray(market_usable, dtype=bool),
            diffusion=np.asarray(diffusion, dtype=np.float64),
            step_s=h,
            fingerprint=f"{fingerprint}-{how}",
        )
    contracts.write_parquet(datasets_dir / "contracts.parquet")
    report = {
        "valid_binary_contracts": len(y),
        "excluded": excluded,
        "reference_source": {       # fallback frequencies, Section 2.2
            "market": int(np.sum(market_usable)),
            "diffusion_fallback": int(np.sum(
                ~np.asarray(market_usable, bool) & np.isfinite(diffusion))),
            "constant_fallback": int(np.sum(
                ~np.asarray(market_usable, bool) & ~np.isfinite(diffusion))),
        },
        "labels": label_report(contracts),
        "fingerprint": fingerprint,
    }
    return report


def build_all_datasets(datasets_dir: Path = config.DATASETS_DIR, **options) -> dict:
    """Every (τ, h) combination; the main report is for ``config.CUTOFF_S``."""
    tick = tick_report(scan_events(options.get("events_dir", config.EVENTS_DIR)))
    reports = {
        cutoff_s: build_datasets(cutoff_s=cutoff_s, datasets_dir=datasets_dir, **options)
        for cutoff_s in sorted({config.CUTOFF_S, *config.CUTOFF_CANDIDATES_S})
    }
    report = reports[config.CUTOFF_S]
    report["tick"] = tick
    report["reference_source_by_cutoff"] = {
        str(c): r["reference_source"] for c, r in reports.items()}
    (Path(datasets_dir) / "report.json").write_text(json.dumps(report, indent=2))
    return report


def dataset_path(step_s: int, cutoff_s: int = config.CUTOFF_S, aggregation: str = "last",
                 datasets_dir: Path | None = None) -> Path:
    return Path(datasets_dir or config.DATASETS_DIR) / f"tau{cutoff_s}_h{step_s}_{aggregation}.npz"


def load_dataset(
    step_s: int = config.DEFAULT_STEP_S,
    cutoff_s: int = config.CUTOFF_S,
    aggregation: str = "last",
    datasets_dir: Path | None = None,
) -> ContractDataset:
    path = dataset_path(step_s, cutoff_s, aggregation, datasets_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python run.py prepare")
    with np.load(path) as file:
        return ContractDataset(
            X=file["X"], y=file["y"].astype(np.float32),
            window_start_ms=file["window_start_ms"], density=file["density"],
            market_up_mid=file["market_up_mid"], market_usable=file["market_usable"],
            diffusion=file["diffusion"], step_s=int(file["step_s"]),
            fingerprint=str(file["fingerprint"]),
        )


# ------------------------------------------------------------------ splitting
def split_indices(window_start_ms: np.ndarray) -> dict[str, np.ndarray]:
    """Disjoint chronological index sets with a purge at each boundary (3.2).

    While data are still being collected the boundaries are fractions and MOVE
    with every new download. Freeze them in config.py before the final runs.
    """
    n = len(window_start_ms)
    if np.any(np.diff(window_start_ms) <= 0):
        raise ValueError("contracts must be in strictly increasing time order")
    if config.VALIDATION_START_MS is not None and config.TEST_START_MS is not None:
        validation_start, test_start = np.searchsorted(
            window_start_ms, [config.VALIDATION_START_MS, config.TEST_START_MS]
        )
    else:
        validation_start = round(n * config.SPLIT_FRACTIONS[0])
        test_start = round(n * (config.SPLIT_FRACTIONS[0] + config.SPLIT_FRACTIONS[1]))
    purge = config.PURGE_CONTRACTS
    test_end = n
    if getattr(config, "TEST_END_MS", None) is not None:
        test_end = int(np.searchsorted(window_start_ms, config.TEST_END_MS, side="right"))
    splits = {
        "train": np.arange(0, validation_start - purge),
        "validation": np.arange(validation_start, test_start - purge),
        "test": np.arange(test_start, test_end),       # later contracts are not used
    }
    if min(len(index) for index in splits.values()) < 1:
        raise ValueError(f"Too few contracts to split: {n}")
    return splits


# ------------------------------------------------------------ standardization
@dataclass(frozen=True)
class Standardizer:
    """Per-input z-scores with mean imputation, fitted on training data ONLY."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray) -> "Standardizer":
        flat = X_train.reshape(len(X_train), -1).astype(np.float64)
        observed = np.isfinite(flat)
        count = np.maximum(observed.sum(axis=0), 1)
        filled = np.where(observed, flat, 0.0)
        mean = filled.sum(axis=0) / count
        variance = (np.where(observed, flat - mean, 0.0) ** 2).sum(axis=0) / count
        scale = np.sqrt(variance)
        # Constant inputs (e.g. strike_missing at j = 0) carry no information.
        return cls(mean, np.where(scale < 1e-12, 1.0, scale))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Flatten (Eq. 6) and scale; missing values become the training mean (0)."""
        flat = X.reshape(len(X), -1).astype(np.float64)
        return np.nan_to_num((flat - self.mean) / self.scale, nan=0.0).astype(np.float32)


# ---------------------------------------------------------------- model inputs
@dataclass(frozen=True)
class ModelInputs:
    """What a network sees for a set of contracts."""

    X: np.ndarray                  # (M, d) standardized X_k
    reference_logit: np.ndarray    # (M,) z^0_k, NOT standardized (Section 3.1)
    y: np.ndarray                  # (M,)

    def __len__(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class Preprocessor:
    """Everything fitted on training data: scaling, imputation, Up rate."""

    standardizer: Standardizer
    train_up_rate: float

    @classmethod
    def fit(cls, dataset: ContractDataset, train: np.ndarray) -> "Preprocessor":
        train_up_rate = float(dataset.y[train].mean())
        p0, source = cls._reference(dataset, train, train_up_rate)
        return cls(Standardizer.fit(cls._raw(dataset, train, p0, source)), train_up_rate)

    def reference(self, dataset: ContractDataset, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """p^0_k and its source (0 market, 1 diffusion, 2 constant)."""
        return self._reference(dataset, index, self.train_up_rate)

    def transform(self, dataset: ContractDataset, index: np.ndarray) -> ModelInputs:
        p0, source = self.reference(dataset, index)
        return ModelInputs(
            X=self.standardizer.transform(self._raw(dataset, index, p0, source)),
            reference_logit=R.logit(p0).astype(np.float32),
            y=dataset.y[index],
        )

    @staticmethod
    def _reference(dataset, index, train_up_rate):
        return R.reference_probability(
            dataset.market_up_mid[index], dataset.market_usable[index],
            dataset.diffusion[index], train_up_rate,
        )

    @staticmethod
    def _raw(dataset, index, p0, source) -> np.ndarray:
        """Grid features, then p^0_k and the fallback flag (Section 2.2)."""
        grid = dataset.X[index].reshape(len(index), -1)
        return np.column_stack([grid, p0, source != 0])
