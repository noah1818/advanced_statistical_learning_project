"""One row per contract: market assignment, strike and outcome (Section 1).

Two properties of the recording matter here and are easy to get wrong:

1. ``window_start_ms`` is the window active when the message was RECEIVED. For
   roughly 90 s before and a few seconds after each boundary, messages of the
   next or previous market appear in the window. Contracts must therefore be
   identified by ``market_id``; using the window alone would show the settled
   price of the previous market at the start of the next one.
2. No outcome is recorded. Official outcomes come from ``resolutions.py``. Where
   they are missing, the strike of round k+1, which is the closing reference of
   round k, gives the label (``label_contracts``).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

import config
from data_pipeline.ingest import scan_events


def assign_markets(events: pl.LazyFrame) -> pl.DataFrame:
    """Map every window to its own ``market_id`` (one-to-one).

    A market's window is the one holding most of its messages (it receives
    about 20 times more there than in its pre-open phase). If two markets claim
    a window, e.g. at the truncated end of the file, the busier one wins.
    """
    counts = (
        events.filter(pl.col("venue") == "predictfun")
        .group_by("market_id", "window_start_ms")
        .agg(pl.len().alias("n_messages"))
        .collect(engine="streaming")
    )
    busiest_window = counts.sort(
        ["n_messages", "window_start_ms"], descending=[True, False]
    ).unique("market_id", keep="first", maintain_order=True)
    return (
        busiest_window.sort(["n_messages", "market_id"], descending=[True, False])
        .unique("window_start_ms", keep="first", maintain_order=True)
        .select("window_start_ms", "market_id")
        .sort("window_start_ms")
    )


def extract_strikes(events: pl.LazyFrame) -> pl.DataFrame:
    """c_k and the time at which it first became locally available."""
    return (
        events.filter(pl.col("strike") > 0)
        .group_by("window_start_ms")
        .agg(
            pl.col("strike").sort_by("recv_ms", "row_id").first(),
            pl.col("strike").n_unique().alias("n_strikes"),
            pl.col("recv_ms").min().alias("strike_recv_ms"),
        )
        .collect(engine="streaming")
        .sort("window_start_ms")
    )


def final_up_quotes(events: pl.LazyFrame, markets: pl.DataFrame) -> pl.DataFrame:
    """Last Up midquote inside each contract. Label diagnostics ONLY, never a feature."""
    return (
        events.filter((pl.col("venue") == "predictfun") & (pl.col("type") == "bbo"))
        .join(markets.lazy(), on=["window_start_ms", "market_id"], how="inner")
        .group_by("window_start_ms")
        .agg(
            ((pl.col("bid") + pl.when(pl.col("ask") > 0).then(pl.col("ask")).otherwise(1.0)) / 2)
            .sort_by("recv_ms", "row_id").last().alias("final_up_mid")
        )
        .collect(engine="streaming")
    )


def label_contracts(contracts: pl.DataFrame, resolutions_path: Path | None = None) -> pl.DataFrame:
    """Add ``outcome`` ('up' | 'down' | 'flat' | null), its source, and Y_k (Eq. 3).

    The strike of the immediately following window proxies P_k^CL(δ) and c_k
    proxies P_k^CL(0). A missing next window gives no label rather than a guess.
    If ``resolutions_path`` exists (columns ``market_id,outcome``), official
    resolutions take precedence.
    """
    next_strike = contracts.select(
        (pl.col("window_start_ms") - config.CONTRACT_MS).alias("window_start_ms"),
        pl.col("strike").alias("next_strike"),
    )
    labelled = contracts.join(next_strike, on="window_start_ms", how="left").with_columns(
        pl.when(pl.col("next_strike") > pl.col("strike")).then(pl.lit("up"))
        .when(pl.col("next_strike") < pl.col("strike")).then(pl.lit("down"))
        .when(pl.col("next_strike") == pl.col("strike")).then(pl.lit("flat"))
        .alias("outcome")
    ).with_columns(
        pl.when(pl.col("outcome").is_not_null()).then(pl.lit("strike_chain")).alias("label_source")
    )
    if resolutions_path is not None and Path(resolutions_path).exists():
        official = pl.read_csv(
            resolutions_path, schema_overrides={"market_id": pl.String, "outcome": pl.String}
        ).select("market_id", pl.col("outcome").str.to_lowercase().alias("official"))
        unknown = set(official["official"].unique()) - {"up", "down", "flat"}
        if unknown:
            raise ValueError(f"Unknown outcomes in {resolutions_path}: {unknown}")
        labelled = labelled.join(official, on="market_id", how="left").with_columns(
            (pl.col("official") == pl.col("outcome")).alias("chain_agrees"),
            pl.when(pl.col("official").is_not_null()).then(pl.lit("official"))
            .otherwise(pl.col("label_source")).alias("label_source"),
            pl.coalesce("official", "outcome").alias("outcome"),
        ).drop("official")
    else:
        labelled = labelled.with_columns(pl.lit(None, dtype=pl.Boolean).alias("chain_agrees"))
    return labelled.with_columns(
        pl.when(pl.col("outcome") == "up").then(1)
        .when(pl.col("outcome") == "down").then(0)
        .cast(pl.Int8).alias("label")
    )


def build_contracts(
    events_dir: Path = config.EVENTS_DIR,
    resolutions_path: Path | None = config.RESOLUTIONS_PATH,
) -> pl.DataFrame:
    """Contract table sorted by opening time."""
    events = scan_events(events_dir)
    markets = assign_markets(events)
    contracts = (
        markets.join(extract_strikes(events), on="window_start_ms", how="left")
        .join(final_up_quotes(events, markets), on="window_start_ms", how="left")
        .sort("window_start_ms")
    )
    return label_contracts(contracts, resolutions_path)


def tick_report(events: pl.LazyFrame, tick: float = config.TICK) -> dict:
    """Count predict.fun quotes and trades off the tick grid (Eq. 1).

    ε = Δ/2 relies on a fixed tick, so a change by the exchange must not pass
    unnoticed. Down-token prices lie on the same grid.
    """
    def off_grid(column: str) -> pl.Expr:
        ticks = pl.col(column) / tick
        return ((ticks - ticks.round()).abs() > 1e-6).fill_null(False)

    counts = (
        events.filter(pl.col("venue") == "predictfun")
        .select(
            pl.len().alias("rows_checked"),
            (off_grid("bid") | off_grid("ask") | off_grid("price")).sum().alias("rows_off_grid"),
        )
        .collect(engine="streaming").to_dicts()[0]
    )
    if counts["rows_off_grid"]:
        print(f"[warning] {counts['rows_off_grid']} of {counts['rows_checked']} predict.fun rows are "
              f"off the {tick:g} tick grid: check TICK in config.py")
    return {"tick": tick, **counts}


def label_report(contracts: pl.DataFrame) -> dict:
    """Counts for the paper, including agreement with the final Up quote."""
    binary = contracts.filter(pl.col("label").is_not_null() & pl.col("final_up_mid").is_not_null())
    agrees = (binary["final_up_mid"] > 0.5).cast(pl.Int8) == binary["label"]
    return {
        "contracts": contracts.height,
        "up": contracts.filter(pl.col("outcome") == "up").height,
        "down": contracts.filter(pl.col("outcome") == "down").height,
        "flat_excluded": contracts.filter(pl.col("outcome") == "flat").height,
        "unlabelled": contracts.filter(pl.col("outcome").is_null()).height,
        "official_labels": contracts.filter(pl.col("label_source") == "official").height,
        "strike_chain_agrees_with_official": contracts.filter(pl.col("chain_agrees")).height,
        "strike_chain_compared_with_official": contracts["chain_agrees"].count(),
        "final_quote_agrees": int(agrees.sum()),
        "final_quote_compared": binary.height,
    }
