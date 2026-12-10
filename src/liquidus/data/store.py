# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Plain CSV store for time series keyed by `t` (UNIX seconds, interval start).

Layout: <data dir>/<source>/<symbol>/<kind>-<interval>.csv. The data directory is `$LIQUIDUS_DATA`, or
`./data` if unset. When new rows are merged, a row with an existing `t` replaces the old one (the last
interval may have been fetched before it closed).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

INTERVAL_SECONDS = {
    "1min": 60, "5min": 300, "15min": 900, "30min": 1800, "1hour": 3600, "2hour": 7200,
    "4hour": 14400, "6hour": 21600, "12hour": 43200, "daily": 86400,
}  # fmt: skip


def root() -> Path:
    return Path(os.environ.get("LIQUIDUS_DATA", "data")).resolve()


def path_for(source: str, symbol: str, kind: str, interval: str) -> Path:
    return root() / source / symbol / f"{kind}-{interval}.csv"


def load(source: str, symbol: str, kind: str, interval: str) -> pd.DataFrame:
    p = path_for(source, symbol, kind, interval)
    if not p.exists():
        return pd.DataFrame(columns=["t"])
    return pd.read_csv(p)


def save(df: pd.DataFrame, source: str, symbol: str, kind: str, interval: str) -> None:
    """Atomic write: a concurrent reader never sees a half-written file."""
    p = path_for(source, symbol, kind, interval)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def find_gaps(df: pd.DataFrame, interval: str) -> list[tuple[int, int]]:
    """Consecutive rows further apart than one interval: [(last t, next t), ...]."""
    if len(df) < 2:
        return []
    step = INTERVAL_SECONDS[interval]
    t = df["t"].to_numpy()
    idx = (t[1:] - t[:-1] > step).nonzero()[0]
    return [(int(t[i]), int(t[i + 1])) for i in idx]


def merge_save(
    df_new: pd.DataFrame, source: str, symbol: str, kind: str, interval: str
) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """Merge new rows into the stored file and save. Returns (merged table, gaps)."""
    old = load(source, symbol, kind, interval)
    df = pd.concat([old, df_new], ignore_index=True) if len(old) else df_new.copy()
    if len(df):
        df["t"] = df["t"].astype("int64")
        df = df.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)
    save(df, source, symbol, kind, interval)
    return df, find_gaps(df, interval)
