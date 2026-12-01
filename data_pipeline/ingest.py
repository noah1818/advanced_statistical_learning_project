"""Stream the recorder's gzip CSV into parquet (bounded memory).

The recorder appends while we copy, so the last gzip block is usually
incomplete. Plain readers reject such a file; this one keeps every complete
row. It also survives several gzip members in one file (recorder restarts).
"""

from __future__ import annotations

import io
import json
import shutil
import zlib
from pathlib import Path
from typing import Iterator

import polars as pl

import config

EVENT_SCHEMA = {
    "recv_ms": pl.Int64,           # local receipt time: the ONLY clock we model on
    "server_ms": pl.Int64,         # venue time, diagnostics only (Section 2.1)
    "type": pl.String,             # bbo | trade
    "venue": pl.String,            # predictfun | binance_spot
    "window_start_ms": pl.Int64,   # window active at RECEIPT, see contracts.py
    "window_end_ms": pl.Int64,
    "strike": pl.Float64,          # c_k, empty until known (about 3 s after open)
    "market_id": pl.String,        # predict.fun market, empty for Binance
    "bid": pl.Float64,
    "bid_size": pl.Float64,
    "ask": pl.Float64,
    "ask_size": pl.Float64,
    "price": pl.Float64,
    "size": pl.Float64,
    "side": pl.String,
}
_GZIP_MAGIC = b"\x1f\x8b\x08"


def decompress_stream(path: Path, read_bytes: int = 1 << 16) -> Iterator[tuple[bytes, bool]]:
    """Yield ``(data, is_clean)`` pieces; ``is_clean`` is False after damage.

    Truncated files end silently with a final ``(b"", False)``. A damaged
    member is skipped up to the next gzip header.
    """
    with open(path, "rb") as file:
        decoder = zlib.decompressobj(wbits=31)
        pending = b""
        member_open = False        # inside a member whose end is still missing
        resyncing = False
        while True:
            if not pending:
                pending = file.read(read_bytes)
                if not pending:
                    break
            if resyncing:
                # The magic may straddle two reads: always top up the buffer.
                position = pending.find(_GZIP_MAGIC)
                if position < 0:
                    more = file.read(read_bytes)
                    if not more:
                        break
                    pending = pending[-(len(_GZIP_MAGIC) - 1):] + more
                    continue
                pending = pending[position:]
                resyncing = False
            chunk = pending
            try:
                data = decoder.decompress(chunk)
            except zlib.error:
                yield b"", False
                decoder = zlib.decompressobj(wbits=31)
                member_open, resyncing = False, True
                pending = chunk[1:]
                continue
            yield data, True
            member_open = not decoder.eof
            pending = decoder.unused_data if decoder.eof else b""
            if decoder.eof:
                decoder = zlib.decompressobj(wbits=31)
        if member_open or resyncing:
            yield b"", False


def _line_blocks(path: Path, block_bytes: int) -> Iterator[tuple[bytes, bool]]:
    """Group the stream into blocks of complete lines."""
    buffer = bytearray()
    for data, is_clean in decompress_stream(path):
        if not is_clean:
            # Cut the half-written row so it cannot merge with the next member.
            complete = bytes(buffer[: buffer.rfind(b"\n") + 1])
            buffer.clear()
            yield complete, False
            continue
        buffer += data
        if len(buffer) >= block_bytes:
            end = buffer.rfind(b"\n") + 1
            yield bytes(buffer[:end]), True
            del buffer[:end]
    end = buffer.rfind(b"\n") + 1
    yield bytes(buffer[:end]), True


def parse_rows(block: bytes) -> tuple[pl.DataFrame, int]:
    """Parse complete CSV lines; return valid events and the dropped-row count."""
    frame = pl.read_csv(
        io.BytesIO(block),
        has_header=False,
        schema={name: pl.String for name in EVENT_SCHEMA},
        truncate_ragged_lines=True,
    )
    # Recorder restarts may repeat the header; that is not a data error.
    frame = frame.filter(pl.col("recv_ms").ne_missing("recv_ms"))
    parsed = frame.with_columns(
        pl.col(name).cast(dtype, strict=False)
        for name, dtype in EVENT_SCHEMA.items() if dtype != pl.String
    )
    valid = parsed.filter(
        pl.col("recv_ms").is_not_null()
        & pl.col("window_start_ms").is_not_null()
        & pl.col("venue").is_in(["predictfun", "binance_spot"])
        & (
            (
                (pl.col("type") == "bbo")
                & pl.all_horizontal(pl.col("bid", "ask", "bid_size", "ask_size").is_not_null())
            )
            | (
                (pl.col("type") == "trade")
                & pl.all_horizontal(pl.col("price", "size").is_not_null())
            )
        )
        & ((pl.col("venue") != "predictfun") | pl.col("market_id").is_not_null())
    )
    return valid, frame.height - valid.height


def ingest(
    raw_path: Path = config.RAW_PATH,
    events_dir: Path = config.EVENTS_DIR,
    block_bytes: int = 1 << 27,
    force: bool = False,
) -> dict:
    """Convert ``raw_path`` to parquet parts; skip if it has not changed."""
    raw_path, events_dir = Path(raw_path), Path(events_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found. See 'Get the data' in README.md.")
    stat = raw_path.stat()
    source = {"path": str(raw_path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    meta_path = events_dir / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta["source"] == source:
            return meta

    # Write next to the target and swap, so a crash never leaves half a dataset.
    staging = events_dir.with_name(events_dir.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    n_rows = n_dropped = n_parts = n_damaged = 0
    for block, is_clean in _line_blocks(raw_path, block_bytes):
        n_damaged += not is_clean
        if not block:
            continue
        events, dropped = parse_rows(block)
        n_dropped += dropped
        if events.is_empty():
            continue
        # row_id = recorded row order, the tie breaker of Section 2.1.
        events = events.with_row_index("row_id", offset=n_rows).cast({"row_id": pl.Int64})
        events.write_parquet(staging / f"part-{n_parts:05d}.parquet")
        n_rows += events.height
        n_parts += 1
    if n_rows == 0:
        raise ValueError(f"No valid events in {raw_path}")
    meta = {
        "source": source,
        "n_rows": n_rows,
        "n_dropped_rows": n_dropped,
        "n_damaged_or_truncated_members": n_damaged,
    }
    (staging / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(events_dir, ignore_errors=True)
    staging.rename(events_dir)
    return meta


def scan_events(events_dir: Path = config.EVENTS_DIR) -> pl.LazyFrame:
    """Lazy view of all events. Filter before ``collect()``: this gets large."""
    return pl.scan_parquet(Path(events_dir) / "part-*.parquet")
