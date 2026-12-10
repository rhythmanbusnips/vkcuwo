# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Coinalyze API client (https://api.coinalyze.net/v1/doc/).

The key is read from `COINALYZE_API_KEY` (environment or a `.env` file in the working directory) and
sent in the `api_key` header. Rate limit: 40 calls per minute; on 429 the client waits `Retry-After`.

Intraday intervals keep only the last 1500-2000 points (about 80 days of hourly data), so a long hourly
history has to be built by running `update` regularly.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import store

BASE_URL = "https://api.coinalyze.net/v1"
SOURCE = "coinalyze"
MAX_POINTS = 1500  # points per request (below the retention limit)

KINDS = {  # kind -> (endpoint, column renames)
    "liq": ("liquidation-history", {"l": "liq_long", "s": "liq_short"}),
    "oi": ("open-interest-history", {"o": "oi_open", "h": "oi_high", "l": "oi_low", "c": "oi_close"}),
    "ohlcv": ("ohlcv-history", {}),
}


def api_key() -> str:
    key = os.environ.get("COINALYZE_API_KEY")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "COINALYZE_API_KEY":
                key = v.strip().strip("\"'")
    if not key:
        sys.exit("COINALYZE_API_KEY not found: set it in the environment or in a .env file.")
    return key


def get(endpoint: str, params: dict | None = None, retries: int = 5):
    url = f"{BASE_URL}/{endpoint}" + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"api_key": api_key(), "User-Agent": "liquidus"})
    for _ in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(float(e.headers.get("Retry-After", "10"))) + 1)
                continue
            raise RuntimeError(f"Coinalyze {e.code}: {e.read()[:300]!r}") from e
    raise RuntimeError("Coinalyze: too many 429 responses")


def fetch_history(kind: str, symbol: str, interval: str, start: int, end: int) -> pd.DataFrame:
    """Fetch [start, end] (UNIX seconds) in chunks. Units are those of the market (not converted)."""
    endpoint, rename = KINDS[kind]
    step = store.INTERVAL_SECONDS[interval]
    rows, a = [], start
    while a <= end:
        b = min(end, a + step * (MAX_POINTS - 1))
        for item in get(endpoint, {"symbols": symbol, "interval": interval, "from": a, "to": b}):
            rows.extend(item.get("history", []))
        a = b + step
    df = pd.DataFrame(rows)
    return df.rename(columns=rename) if len(df) else df


def update(symbol: str, interval: str, kind: str, now: int | None = None) -> None:
    """Fetch from the last stored point (or the start of retention) up to now and merge."""
    now = now or int(time.time())
    step = store.INTERVAL_SECONDS[interval]
    old = store.load(SOURCE, symbol, kind, interval)
    if len(old):
        start = int(old["t"].max())  # re-fetch the last (possibly partial) interval
        if start < now - step * 1500:
            print(f"  warning: {symbol} {kind} {interval}: retention may have been exceeded, a gap can appear")
    else:
        start = now - step * 2000
    merged, gaps = store.merge_save(fetch_history(kind, symbol, interval, start, now), SOURCE, symbol, kind, interval)
    print(f"  {symbol} {kind} {interval}: {len(merged)} rows, gaps: {len(gaps)}")
