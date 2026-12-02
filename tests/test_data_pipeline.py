"""Data pipeline: damaged files, market assignment, causality, splits."""

import gzip
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

import config
from data_pipeline import features as F
from data_pipeline.contracts import assign_markets, label_contracts, tick_report
from data_pipeline.dataset import Standardizer, load_contract_events, split_indices
from data_pipeline.ingest import EVENT_SCHEMA, ingest, scan_events
from data_pipeline.resolutions import parse_resolution, update_resolutions

HEADER = ",".join(EVENT_SCHEMA) + "\n"


def _line(recv_ms: int) -> str:
    return f"{recv_ms},0,bbo,binance_spot,0,300000,100.5,,99,1,101,2,,,\n"


def _ingest(tmp_path, payload: bytes):
    raw = tmp_path / "raw.csv.gz"
    raw.write_bytes(payload)
    meta = ingest(raw, tmp_path / "events")
    return meta, scan_events(tmp_path / "events").collect()


def test_truncated_gzip_keeps_complete_rows(tmp_path):
    rng = np.random.default_rng(0)
    lines = [_line(int(v)) for v in rng.integers(1, 10**12, 5000)]
    payload = gzip.compress((HEADER + "".join(lines)).encode())
    meta, events = _ingest(tmp_path, payload[: len(payload) // 2])
    assert 0 < events.height < 5000
    assert meta["n_damaged_or_truncated_members"] == 1
    expected = [int(line.split(",")[0]) for line in lines[: events.height]]
    assert events["recv_ms"].to_list() == expected


def test_several_gzip_members_and_repeated_headers(tmp_path):
    members = [gzip.compress((HEADER + _line(i)).encode()) for i in (1, 2, 3)]
    meta, events = _ingest(tmp_path, b"".join(members))
    assert events["recv_ms"].to_list() == [1, 2, 3]
    assert events["row_id"].to_list() == [0, 1, 2]
    assert meta["n_dropped_rows"] == 0 and meta["n_damaged_or_truncated_members"] == 0


def test_malformed_rows_are_counted(tmp_path):
    body = HEADER + _line(1) + "2,0,bbo,binance_spot,0,300000,,,,,,,,,\n" + _line(3)
    meta, events = _ingest(tmp_path, gzip.compress(body.encode()))
    assert events["recv_ms"].to_list() == [1, 3]
    assert meta["n_dropped_rows"] == 1


def test_market_is_assigned_by_activity_not_by_first_appearance():
    rows = [("A", 0)] * 50 + [("B", 0)] * 5 + [("A", 300_000)] * 2 + [("B", 300_000)] * 40
    rows += [("C", 300_000)] * 4           # only its pre-open phase was recorded
    events = pl.DataFrame(rows, schema=["market_id", "window_start_ms"], orient="row")
    events = events.with_columns(pl.lit("predictfun").alias("venue")).lazy()
    assert assign_markets(events).rows() == [(0, "A"), (300_000, "B")]


def _contracts(strikes, starts=None):
    starts = starts or [i * config.CONTRACT_MS for i in range(len(strikes))]
    return pl.DataFrame({"window_start_ms": starts, "strike": strikes,
                         "market_id": [str(i) for i in range(len(strikes))]})


def test_strike_chain_labels():
    labelled = label_contracts(_contracts([100.0, 101.0, 101.0, 99.0]))
    assert labelled["outcome"].to_list() == ["up", "flat", "down", None]
    assert labelled["label"].to_list() == [1, None, 0, None]


def test_missing_next_window_gives_no_label():
    labelled = label_contracts(_contracts([100.0, 101.0], starts=[0, 2 * config.CONTRACT_MS]))
    assert labelled["label"].to_list() == [None, None]


def test_official_resolution_overrides(tmp_path):
    path = tmp_path / "resolutions.csv"
    path.write_text("market_id,outcome\n0,Down\n2,Up\n")
    labelled = label_contracts(_contracts([100.0, 101.0, 102.0]), path)
    assert labelled["label"].to_list() == [0, 1, 1]
    assert labelled["label_source"].to_list() == ["official", "strike_chain", "official"]


def _category(market_id, winners, start=100.0, end=101.0, status="RESOLVED"):
    outcomes = [{"name": n, "status": "WON" if n in winners else "LOST"} for n in ("Up", "Down")]
    return {"slug": "s", "markets": [{
        "id": market_id, "status": status, "outcomes": outcomes, "resolution": {"name": "Up"},
        "variantData": {"startPrice": start, "endPrice": end}}]}


def test_tie_is_flat_although_the_resolution_is_named_up():
    tie = _category(7, {"Up", "Down"}, end=100.0)
    assert parse_resolution(tie, 0, "7")["outcome"] == "flat"
    assert parse_resolution(_category(7, {"Down"}, end=99.0), 0, "7")["outcome"] == "down"
    assert parse_resolution(_category(7, set(), status="OPEN"), 0, "7") is None
    with pytest.raises(ValueError, match="recorded market"):
        parse_resolution(tie, 0, "8")


def test_resolutions_are_fetched_once_and_survive_a_failure(tmp_path):
    path, calls = tmp_path / "resolutions.csv", []
    markets = pl.DataFrame({"window_start_ms": [0, 300_000], "market_id": ["1", "2"]})

    def fetch(start):
        calls.append(start)
        if start and len(calls) == 2:
            raise RuntimeError("HTTP 429")
        return _category(1 + start // 300_000, {"Up"})

    with pytest.raises(RuntimeError):
        update_resolutions(markets, path, fetch, interval_s=0)
    assert update_resolutions(markets, path, fetch, interval_s=0) == {
        "already_known": 1, "fetched": 1, "unresolved": 0}
    assert calls == [0, 300_000, 300_000]
    assert label_contracts(_contracts([5.0, 1.0]).with_columns(
        pl.Series("market_id", ["1", "2"])), path)["label"].to_list() == [1, 1]


def test_tick_check_flags_off_grid_rows_of_predictfun_only(capsys):
    events = pl.DataFrame({
        "venue": ["predictfun"] * 4 + ["binance_spot"],
        "bid": [0.29, 0.57, None, 0.505, 59_000.123], "ask": [0.30, 0.58, None, 0.51, 59_001.0],
        "price": [None, None, 0.07, None, None]})
    assert tick_report(events.lazy()) == {"tick": 0.01, "rows_checked": 4, "rows_off_grid": 1}
    assert "off the 0.01 tick grid" in capsys.readouterr().out
    assert tick_report(events[:3].lazy())["rows_off_grid"] == 0
    assert capsys.readouterr().out == ""


# ------------------------------------------------------------------- features
def _events() -> F.ContractEvents:
    quotes = F.Quotes(
        np.array([-500, 4_000, 10_000, 10_001]),
        np.array([0.40, 0.45, 0.50, 0.00]), np.array([0.42, 0.47, 0.52, 0.01]),
        np.array([10.0, 30.0, 20.0, 0.0]), np.array([10.0, 10.0, 20.0, 5.0]),
    )
    spot = replace(quotes, bid=np.array([99.0, 100, 101, 102]), ask=np.array([101.0, 102, 103, 104]),
                   bid_size=np.ones(4), ask_size=np.ones(4))
    trades = F.Trades(np.array([0, 1, 10_000, 10_001]), np.array([1.0, 2.0, 4.0, 8.0]))
    return F.ContractEvents(quotes, trades, spot, trades, 100.0, 3_000.0)


def _column(features, name):
    return features[:, F.FEATURE_NAMES.index(name)]


def test_previous_tick_sampling():
    X = F.build_features(_events(), F.make_grid_ms(20, 10))
    # j=0 uses the pre-open quote; j=1 includes the event exactly at u_1;
    # j=2 sees an empty bid, i.e. the lower end point of the tick grid.
    np.testing.assert_allclose(_column(X, "up_mid"), [0.41, 0.51, 0.005])
    np.testing.assert_allclose(_column(X, "up_one_sided"), [0, 0, 1])
    np.testing.assert_allclose(_column(X, "up_imbalance"), [0, 0, -1])
    np.testing.assert_allclose(_column(X, "strike_missing"), [1, 0, 0])
    np.testing.assert_allclose(_column(X, "spot_rel_strike"), [np.nan, 0.02, 0.03])


def test_interval_mean_is_time_weighted_and_causal():
    X = F.build_features(_events(), F.make_grid_ms(20, 10), "mean")
    # (0,10]: mid 0.41 for 4 s, then 0.46 for 6 s (the event AT 10 s has no duration yet).
    # (10,20]: 0.51 for 1 ms, then 0.005 for 9.999 s. Entry 0 is the previous tick.
    expected = [0.41, 0.4 * 0.41 + 0.6 * 0.46, (0.51 * 1 + 0.005 * 9999) / 10_000]
    np.testing.assert_allclose(_column(X, "up_mid"), expected)
    np.testing.assert_allclose(_column(X, "up_log_volume"),
                               _column(F.build_features(_events(), F.make_grid_ms(20, 10)), "up_log_volume"))


def test_interval_mean_matches_brute_force_and_ignores_the_future():
    rng = np.random.default_rng(0)
    times = np.sort(rng.choice(np.arange(-5_000, 60_000), 300, replace=False))
    values = np.where(rng.random(300) < 0.1, np.nan, rng.random(300))
    grid = F.make_grid_ms(60, 10)
    result = F._interval_mean(times, values, grid)
    for j in range(1, len(grid)):
        ms = np.arange(grid[j - 1], grid[j])
        state = values[np.searchsorted(times, ms, side="right") - 1]
        assert result[j] == pytest.approx(np.nanmean(state))
    past = times <= grid[3]
    np.testing.assert_allclose(F._interval_mean(times[past], values[past], grid)[:4], result[:4])


def test_interval_mean_without_observations_is_missing():
    grid = F.make_grid_ms(20, 10)
    assert np.isnan(F._interval_mean(np.array([], int), np.array([]), grid)).all()
    late = F._interval_mean(np.array([15_000]), np.array([0.3]), grid)
    np.testing.assert_allclose(late, [np.nan, np.nan, 0.3])


def test_each_trade_counts_once():
    volume = F.interval_volume(_events().up_trades, F.make_grid_ms(20, 10))
    np.testing.assert_allclose(volume, [0, 6, 8])     # (0,10] and (10,20]


def test_unobserved_state_is_missing_not_zero():
    events = _events()
    late = F.Quotes(*(getattr(events.up_quotes, f)[2:] for f in
                      ("elapsed_ms", "bid", "ask", "bid_size", "ask_size")))
    X = F.build_features(replace(events, up_quotes=late), F.make_grid_ms(20, 10))
    assert np.isnan(_column(X, "up_mid")[0]) and _column(X, "up_missing")[0] == 1


def test_density_counts_changes_and_trades_up_to_cutoff():
    # 3 post-open quotes + 4 trades by 10.001 s; one quote and one trade fewer at 10 s
    assert F.observation_density(_events(), 10_001) == 7
    assert F.observation_density(_events(), 10_000) == 5


def test_step_must_divide_cutoff():
    with pytest.raises(ValueError):
        F.make_grid_ms(120, 7)


def test_no_information_after_cutoff_or_from_other_markets():
    """Changing anything after τ, or any other market, must not change X or K."""
    rng = np.random.default_rng(1)
    n, cutoff_ms = 4000, 120_000
    recv = np.sort(rng.integers(-60_000, 300_000, n))
    predictfun = rng.random(n) < 0.5
    trade = rng.random(n) < 0.3
    frame = pl.DataFrame({
        "recv_ms": recv, "row_id": np.arange(n),
        "type": np.where(trade, "trade", "bbo"),
        "venue": np.where(predictfun, "predictfun", "binance_spot"),
        "market_id": [None if not p else ("own" if rng.random() < 0.7 else "other")
                      for p in predictfun],
        **{c: rng.random(n) for c in ("bid", "ask", "bid_size", "ask_size", "size")},
    })
    contract = {"window_start_ms": 0, "market_id": "own", "strike": 100.0, "strike_recv_ms": 3000}
    tampered = frame.with_columns(
        pl.when((pl.col("recv_ms") > cutoff_ms) | (pl.col("market_id") == "other").fill_null(False))
        .then(999.0).otherwise(pl.col(c)).alias(c)
        for c in ("bid", "ask", "bid_size", "ask_size", "size")
    )
    grid = F.make_grid_ms(120, 10)
    results = []
    for candidate in (frame, tampered):
        events = load_contract_events(candidate, contract, cutoff_ms)
        X = np.stack([F.build_features(events, grid, how) for how in config.AGGREGATIONS])
        results.append((X, F.observation_density(events, cutoff_ms)))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1] == results[1][1]


# --------------------------------------------------------- split and scaling
def test_chronological_purged_split():
    starts = np.arange(100) * config.CONTRACT_MS
    splits = split_indices(starts)
    assert splits["train"][-1] + 1 + config.PURGE_CONTRACTS == splits["validation"][0]
    assert splits["validation"][-1] + 1 + config.PURGE_CONTRACTS == splits["test"][0]
    # training labels are settled before the first validation contract opens
    assert starts[splits["train"][-1]] + config.CONTRACT_MS <= starts[splits["validation"][0]]


def test_frozen_boundaries_do_not_move_with_new_data(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_START_MS", 60 * config.CONTRACT_MS)
    monkeypatch.setattr(config, "TEST_START_MS", 80 * config.CONTRACT_MS)
    monkeypatch.setattr(config, "TEST_END_MS", None)
    for n in (100, 500):
        splits = split_indices(np.arange(n) * config.CONTRACT_MS)
        assert splits["validation"][0] == 60 and splits["test"][0] == 80


def test_test_period_ends_where_it_was_scored(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_START_MS", 60 * config.CONTRACT_MS)
    monkeypatch.setattr(config, "TEST_START_MS", 80 * config.CONTRACT_MS)
    monkeypatch.setattr(config, "TEST_END_MS", 99 * config.CONTRACT_MS)
    splits = split_indices(np.arange(500) * config.CONTRACT_MS)
    assert splits["test"][0] == 80 and splits["test"][-1] == 99


def test_standardizer_imputes_with_training_mean_and_handles_constants():
    X = np.array([[[1.0, 5.0]], [[3.0, 5.0]], [[np.nan, 5.0]]])
    standardizer = Standardizer.fit(X)
    Z = standardizer.transform(X)
    np.testing.assert_allclose(Z, [[-1, 0], [1, 0], [0, 0]])
