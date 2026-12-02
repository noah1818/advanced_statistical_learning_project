"""Central configuration. Every prespecified constant of the paper lives here.

Notation follows the report "Regularization of Market-Residual Neural Networks
under Variable Observation Density" (Boss & Behrmann). Experiments are named by
question: R0, B0, T (common), N1, N2 (Noah), C1, C2 (Carl), J (joint search);
an F suffix (N1F, ...) means 1,000 fixed steps without early stopping.

Notation used consistently in code and paper
--------------------------------------------
=====================  ========================================================
``contract`` (k)       one five-minute Up/Down market = one labelled unit
``window_start_ms``    T_k, opening time of contract k (Unix milliseconds)
``elapsed_ms``         t, time since T_k (here in milliseconds, so δ = 300 000)
``cutoff_s``           τ, prediction cutoff
``step_s``             h, grid step of the regular-time representation
``density``            K_k, predict.fun BBO changes + trades up to τ
``up`` / ``spot``      venue index v = U (predict.fun Up token) / S (Binance)
``reference``          p^0_k, its logit is the network's offset
``correction``         g_θ(X_k), what the network adds to the reference logit
=====================  ========================================================
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

# --------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
# The recording; set BTC5M_DATA=/path/to/btc5m_data.csv.gz to read it from elsewhere.
RAW_PATH = Path(os.environ.get("BTC5M_DATA", DATA_DIR / "raw" / "btc5m_data.csv.gz"))
EVENTS_DIR = DATA_DIR / "events"                    # parquet copy of RAW_PATH
DATASETS_DIR = DATA_DIR / "datasets"                # (X_k, Y_k, K_k) per step h
RESOLUTIONS_PATH = DATA_DIR / "resolutions.csv"     # official outcomes, run.py resolutions
COLLECTOR_ENV_PATH = Path.home() / "btc-updown-data" / ".env"   # holds PREDICT_API_KEY
RESULTS_DIR = PROJECT_ROOT / "results"

# ------------------------------------------- contract and cutoff
CONTRACT_MS = 300_000          # δ
CUTOFF_S = 120                 # τ of the main experiments
CUTOFF_CANDIDATES_S = (120, 180, 240)   # τ compared in experiment T
STEP_CANDIDATES_S = (1, 2, 5, 10, 20, 30, 60)   # h, chosen on validation
DEFAULT_STEP_S = 10
AGGREGATIONS = ("last", "mean")        # previous tick | time-weighted interval mean

# ------------------------------------------ reference probability
TICK = 0.01                    # Δ, observed predict.fun tick
PROBABILITY_EPS = TICK / 2     # ε
MAX_QUOTE_AGE_MS = 5_000       # older Up quote at τ = stale (largest seen: 0.4 s)
DIFFUSION_STEP_S = 1           # grid of the returns in the diffusion benchmark, independent of h
VOLATILITY_FLOOR = 5e-6        # s_min per sqrt(second), below all observed values

# --------------------------- validity rule, fixed before looking at outcomes
MAX_RECORDER_GAP_MS = 10_000   # silence of BOTH venues in [0, τ] = recorder down

# ----------------------------------------------- chronological split (3.2)
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)     # train, validation, test
PURGE_CONTRACTS = 1                   # contracts dropped at each boundary
# Set both (Unix ms) to FREEZE the boundaries once data collection has ended.
VALIDATION_START_MS: int | None = 1796134500000   # 2026-12-01 14:15 UTC, frozen for hand-in
TEST_START_MS: int | None = 1796178600000         # 2026-12-02 02:30 UTC
# Last contract of the scored test period; newer downloads cannot enter it.
TEST_END_MS: int | None = 1796223300000           # 2026-12-02 14:55 UTC

# --------------------------------------------------------- search protocol
JOINT_BUDGET: int | None = 1000  # configurations of the joint search; None = full grid
JOINT_SEED = 0                   # fixes WHICH configurations are drawn
SEEDS = tuple(range(5))       # predeclared, identical for every configuration


@dataclass(frozen=True)
class TrainConfig:
    """One training recipe. Defaults are the baseline recipe (baseline column of the grid table)."""

    cutoff_s: int = CUTOFF_S                     # τ
    step_s: int = DEFAULT_STEP_S                 # h
    aggregation: str = "last"                    # see AGGREGATIONS
    hidden_widths: tuple[int, ...] = (32, 16)    # d -> 32 -> 16 -> 1; () = linear
    learning_rate: float = 1e-3
    batch_size: int = 128                        # contracts
    weight_decay: float = 1e-3                   # λ, decoupled (N1)
    dropout: float = 0.0                         # p (C1)
    dropout_kind: str = "inverted"               # inverted | standard
    patience: int = 15                           # q (C1)
    max_epochs: int = 150
    fixed_steps: int | None = None               # exactly this many updates, last model
    sam_rho: float = 0.0                         # ρ, 0 = ordinary AdamW (N2)
    train_fraction: float = 1.0                  # 1, 1/2 or 1/4, nested (C2)
    market_residual: bool = True                 # False = ordinary MLP, no offset

    def to_dict(self) -> dict:
        return {**asdict(self), "hidden_widths": list(self.hidden_widths)}

    @classmethod
    def from_dict(cls, values: dict) -> "TrainConfig":
        return cls(**{**values, "hidden_widths": tuple(values["hidden_widths"])})
