"""Download official outcomes from the predict.fun API (Section 1.2).

The API key is read from the environment variable ``PREDICT_API_KEY`` or from
the collector's ``.env`` file. It is sent to predict.fun only and never stored
or printed here. The live recorder shares the key, so requests are slow on
purpose: a rate-limit error would make the recorder pause and lose trades.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import polars as pl

import config

API_BASE = "https://api.predict.fun"
KEY_NAME = "PREDICT_API_KEY"
REQUEST_INTERVAL_S = 1.5            # 40 per minute; recorder: 150; limit: about 250
RESOLUTION_SCHEMA = {
    "market_id": pl.String, "window_start_ms": pl.Int64, "outcome": pl.String,
    "start_price": pl.Float64, "end_price": pl.Float64,
}


def read_api_key(env_file: Path = config.COLLECTOR_ENV_PATH) -> str:
    if os.environ.get(KEY_NAME):
        return os.environ[KEY_NAME]
    if Path(env_file).exists():
        for line in Path(env_file).read_text().splitlines():
            name, separator, value = line.strip().partition("=")
            if separator and name.strip() == KEY_NAME:
                return value.strip().strip("\"'")
    raise RuntimeError(f"Set {KEY_NAME} or provide it in {env_file}")


def fetch_category(window_start_ms: int, api_key: str) -> dict | None:
    """One BTC five-minute category; None if predict.fun does not list it."""
    slug = f"btc-updown-5m-{window_start_ms // 1000}"
    request = urllib.request.Request(
        f"{API_BASE}/v1/categories/{slug}",
        headers={"x-api-key": api_key, "User-Agent": "python-client"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)["data"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(f"predict.fun returned HTTP {error.code} for {slug}") from None


def parse_resolution(category: dict, window_start_ms: int, market_id: str) -> dict | None:
    """Official outcome, or None while the market is unresolved.

    A tie settles 50/50: BOTH outcomes then have status WON, although
    ``resolution.name`` still says "Up". The statuses are therefore decisive.
    """
    if len(category["markets"]) != 1:
        raise ValueError(f"{category['slug']}: expected exactly one market")
    market = category["markets"][0]
    if str(market["id"]) != market_id:
        raise ValueError(
            f"{category['slug']}: recorded market {market_id}, predict.fun lists {market['id']}"
        )
    if market["status"] != "RESOLVED":
        return None
    won = {o["name"] for o in market["outcomes"] if o["status"] == "WON"}
    outcome = {("Up",): "up", ("Down",): "down", ("Down", "Up"): "flat"}.get(tuple(sorted(won)))
    if outcome is None:
        raise ValueError(f"{category['slug']}: unexpected winners {sorted(won)}")
    start, end = market["variantData"]["startPrice"], market["variantData"]["endPrice"]
    if start is not None and end is not None:
        start, end = float(start), float(end)
        by_price = "up" if end > start else "down" if end < start else "flat"
        if by_price != outcome:
            # The settlement decides; the mismatch must not pass unnoticed.
            print(f"[warning] {category['slug']}: settled {outcome}, prices say {by_price}")
    return {"market_id": market_id, "window_start_ms": window_start_ms, "outcome": outcome,
            "start_price": start, "end_price": end}


def update_resolutions(
    markets: pl.DataFrame,
    path: Path = config.RESOLUTIONS_PATH,
    fetch: Callable[[int], dict | None] | None = None,
    interval_s: float = REQUEST_INTERVAL_S,
) -> dict:
    """Fetch what is missing in ``path``; known outcomes are never requested again.

    ``markets`` needs ``window_start_ms, market_id``. Progress is written every
    20 markets and also when a request fails, so an interruption loses little.
    """
    path = Path(path)
    if fetch is None:
        api_key = read_api_key()

        def fetch(window_start_ms: int) -> dict | None:
            return fetch_category(window_start_ms, api_key)

    known = (pl.read_csv(path, schema_overrides=RESOLUTION_SCHEMA) if path.exists()
             else pl.DataFrame(schema=RESOLUTION_SCHEMA))
    finished_before = int(time.time() * 1000) - 2 * config.CONTRACT_MS
    todo = markets.join(known, on="market_id", how="anti").filter(
        pl.col("window_start_ms") <= finished_before
    ).sort("window_start_ms")
    fetched, pending = [], 0

    def write() -> None:
        if fetched:
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = path.with_suffix(".tmp")
            # Hand-made files may contain only market_id and outcome.
            pl.concat([known, pl.DataFrame(fetched, schema=RESOLUTION_SCHEMA)],
                      how="diagonal_relaxed").write_csv(staging)
            os.replace(staging, path)

    try:
        for i, (start, market_id) in enumerate(
            todo.select("window_start_ms", "market_id").iter_rows()
        ):
            if i:
                time.sleep(interval_s)
            category = fetch(start)
            row = None if category is None else parse_resolution(category, start, market_id)
            if row is None:
                pending += 1
            else:
                fetched.append(row)
            if (i + 1) % 20 == 0:
                write()
                print(f"  {i + 1}/{todo.height} markets")
    finally:
        write()
    return {"already_known": known.height, "fetched": len(fetched), "unresolved": pending}
