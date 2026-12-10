# free signals: https://194-242-56-10.sslip.io/m/gh
"""Binance USDT-M futures data: the public data.binance.vision archive, plus REST for recent hours.

- Candles: monthly zips (finished months), daily zips (current month), REST (hours not yet archived).
- Open interest: daily `metrics` zips (5-minute), REST `openInterestHist` for the last 30 days.

Every zip is verified against its .CHECKSUM (sha256) and kept under <data dir>/binance/raw.

    liquidus fetch binance --symbol BTCUSDT --start 2025-07-01
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pandas as pd

from . import store

ARCHIVE = "https://data.binance.vision/data/futures/um"
REST = "https://fapi.binance.com"
SOURCE = "binance"
INTERVALS = {"1m": "1min", "5m": "5min", "1h": "1hour"}  # Binance name -> store name
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]  # fmt: skip


def _raw_dir():
    return store.root() / SOURCE / "raw"


def _http(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "liquidus"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (418, 429) or e.code >= 500:
                time.sleep(2**attempt * 5)
                continue
            raise
        except OSError:  # URLError, read timeouts, reset connections: retry
            time.sleep(2**attempt)
    raise RuntimeError(f"download failed: {url}")


def archive_file(rel: str) -> bytes | None:
    """Download one archive zip (or read it from the local copy) and verify its checksum."""
    local = _raw_dir() / rel
    if local.exists():
        return local.read_bytes()
    data = _http(f"{ARCHIVE}/{rel}")
    if data is None:
        return None
    chk = _http(f"{ARCHIVE}/{rel}.CHECKSUM")
    if chk is not None and hashlib.sha256(data).hexdigest() != chk.decode().split()[0]:
        raise RuntimeError(f"checksum mismatch: {rel}")
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(f".{local.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(local)
    return data


def _read_zip_csv(data: bytes, names: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        raw = z.read(z.namelist()[0])
    has_header = not raw[:1].isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else names)


def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _days(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def _normalize_klines(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "t": df["open_time"].astype("int64") // 1000,
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float), "quote_volume": df["quote_volume"].astype(float),
        "trades": df["count"].astype("int64"), "taker_buy_volume": df["taker_buy_volume"].astype(float),
    })  # fmt: skip
    out["taker_sell_volume"] = out["volume"] - out["taker_buy_volume"]
    return out


def klines(symbol: str, interval: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Candles for the UTC days [start, end] (inclusive); the still-open candle is dropped."""
    today = dt.datetime.now(dt.UTC).date()
    frames = []
    for y, m in _months(start, end):
        month_start = dt.date(y, m, 1)
        month_end = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
        data = None
        if month_end < today:
            data = archive_file(f"monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{y}-{m:02d}.zip")
        if data is not None:
            frames.append(_read_zip_csv(data, KLINE_COLS))
            continue
        for d in _days(max(month_start, start), min(month_end, end, today)):
            data = archive_file(f"daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d}.zip") if d < today else None
            if data is not None:
                frames.append(_read_zip_csv(data, KLINE_COLS))
    df = _normalize_klines(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=["t"])

    step = store.INTERVAL_SECONDS[INTERVALS[interval]]
    start_ts = int(dt.datetime.combine(start, dt.time(), dt.UTC).timestamp())
    last = int(df["t"].max()) + step if len(df) else start_ts
    end_ts = int(dt.datetime.combine(end + dt.timedelta(days=1), dt.time(), dt.UTC).timestamp())
    rest = []
    while last < min(end_ts, time.time()):
        q = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "startTime": last * 1000, "limit": 1500})
        rows = json.loads(_http(f"{REST}/fapi/v1/klines?{q}"))
        if not rows:
            break
        rest.extend(rows)
        last = rows[-1][0] // 1000 + step
    if rest:
        df = pd.concat([df, _normalize_klines(pd.DataFrame(rest, columns=KLINE_COLS))], ignore_index=True)
    df = df[df["t"] + step <= time.time()]
    return df.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def open_interest(symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """5-minute open interest: `oi` (base asset) and `oi_value` (USD), stamped at the measurement time."""
    today = dt.datetime.now(dt.UTC).date()
    days = [d for d in _days(start, min(end, today)) if d < today]
    if len(days) > 3:  # download in parallel first; the loop below then reads the local copies
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda d: archive_file(f"daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"), days))
    frames, missing = [], []
    for d in _days(start, min(end, today)):
        data = archive_file(f"daily/metrics/{symbol}/{symbol}-metrics-{d}.zip") if d < today else None
        if data is None:
            missing.append(d)
        else:
            frames.append(_read_zip_csv(data))
    df = pd.DataFrame(columns=["t", "oi", "oi_value"])
    if frames:
        m = pd.concat(frames, ignore_index=True)
        df = pd.DataFrame({
            "t": (pd.to_datetime(m["create_time"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s"),
            "oi": m["sum_open_interest"].astype(float),
            "oi_value": m["sum_open_interest_value"].astype(float),
        })  # fmt: skip
    # REST only serves the last 30 days; older missing days stay missing
    recent = [d for d in missing if d >= today - dt.timedelta(days=29)]
    if recent:
        a = int(dt.datetime.combine(recent[0], dt.time(), dt.UTC).timestamp()) * 1000
        rows, window = [], 499 * 300_000  # 500 points x 5 minutes
        while a < time.time() * 1000:
            # with only startTime the endpoint returns the LATEST rows; endTime is required
            q = urllib.parse.urlencode(
                {"symbol": symbol, "period": "5m", "startTime": a, "endTime": a + window, "limit": 500}
            )
            rows.extend(json.loads(_http(f"{REST}/futures/data/openInterestHist?{q}")))
            a += window + 1
        if rows:
            r = pd.DataFrame(rows)
            df = pd.concat([df, pd.DataFrame({
                "t": r["timestamp"].astype("int64") // 1000,
                "oi": r["sumOpenInterest"].astype(float),
                "oi_value": r["sumOpenInterestValue"].astype(float),
            })], ignore_index=True)  # fmt: skip
    df["t"] = df["t"].astype("int64")
    return df.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def listing_date(symbol: str) -> dt.date | None:
    """First UTC day with a daily candle (one REST call), or None if Binance does not answer."""
    q = urllib.parse.urlencode({"symbol": symbol, "interval": "1d", "startTime": 0, "limit": 1})
    try:
        rows = json.loads(_http(f"{REST}/fapi/v1/klines?{q}") or b"[]")
    except (RuntimeError, ValueError, urllib.error.URLError):
        return None
    return dt.datetime.fromtimestamp(rows[0][0] // 1000, dt.UTC).date() if rows else None


def update(symbol: str, start: dt.date, intervals: list[str], with_oi: bool = True) -> None:
    end = dt.datetime.now(dt.UTC).date()
    listed = listing_date(symbol)
    if listed and listed > start:  # don't probe the archive day by day for the years before listing
        print(f"  {symbol} listed {listed}: starting there", flush=True)
        start = listed
    for iv in intervals:
        merged, gaps = store.merge_save(klines(symbol, iv, start, end), SOURCE, symbol, "klines", INTERVALS[iv])
        print(f"  {symbol} klines {iv}: {len(merged)} rows, gaps: {len(gaps)}")
    if with_oi:
        merged, gaps = store.merge_save(open_interest(symbol, start, end), SOURCE, symbol, "oi", "5min")
        print(f"  {symbol} oi 5m: {len(merged)} rows, gaps: {len(gaps)}")
