# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Public liquidation archive from cryptohftdata.com (free account; Binance, Bybit and OKX from 2025-06-28).

This is the reproducible source for evaluation: anyone can download the same events. Each event is a
single liquidation (time, side, quantity); `reduce` sums them per venue and hour in the coin's base
unit (Binance contract units: 1000PEPE counts thousands of PEPE).

    liquidus fetch chd --symbol BTCUSDT,ETHUSDT         # download events (needs CRYPTOHFTDATA_API_KEY)
    (fetch also reduces; `liquidus reduce-chd --raw DIR` reduces an existing download)

Stored as <data>/chd/<SYMBOL>/liq_<venue>-1hour.csv with columns t, liq_long, liq_short. A missing hour
inside the archive's coverage means no liquidations. Days on which the archive itself is incomplete
are listed in `chd_gaps.json` (found by comparing daily totals of all coins against Coinalyze; a day
counts as missing when the archive has less than half); they are excluded from evaluation.
"""

from __future__ import annotations

import glob
import json
import os
import urllib.request
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import store

START = "2025-06-28"
FIRST_FULL_DAY = 1751155200  # 2025-06-29 00:00 UTC
EXCHANGES = {"binance": "binance_futures", "bybit": "bybit", "okx": "okx_futures"}


def _api_key() -> str:
    key = os.environ.get("CRYPTOHFTDATA_API_KEY")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("CRYPTOHFTDATA_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit(
            "CRYPTOHFTDATA_API_KEY missing (free account at cryptohftdata.com; set it in the environment or .env)"
        )
    return key


def candidates(symbol: str, exchange: str) -> list[str]:
    """Archive symbol names to try for a Binance symbol on one exchange."""
    base = symbol[:-4]
    plain = base.replace("1000", "")
    if exchange == "okx_futures":
        return [f"{base}-USDT-SWAP", f"{plain}-USDT-SWAP"]
    return [symbol, f"{plain}USDT"]


def raw_dir() -> Path:
    return store.root() / "chd" / "raw"


def fetch(symbols: list[str], end: str, dest: Path | None = None, workers: int = 32) -> None:
    """Download liquidation events (parquet, hive layout) for the given Binance symbols."""
    try:
        import cryptohftdata as chd_sdk
    except ImportError as e:
        raise SystemExit('cryptohftdata is not installed: pip install "liquidus[chd]"') from e
    client = chd_sdk.CryptoHFTDataClient(api_key=_api_key())
    dest = dest or raw_dir()
    for ex in EXCHANGES.values():
        available = set(client.list_symbols(ex, "liquidations"))
        names = [next((c for c in candidates(s, ex) if c in available), None) for s in symbols]
        names = [n for n in names if n]
        if names:
            client.download_bulk(
                ex, "liquidations", start=START, end=end, symbols=names, dest=str(dest),
                decompress=True, max_workers=workers, confirm=True,
            )  # fmt: skip


@lru_cache(maxsize=1)
def _okx_contract_values() -> dict[str, float]:
    """OKX quantities are contracts; ctVal converts to coins. Cached in <data>/chd/okx_ctval.json."""
    p = store.root() / "chd" / "okx_ctval.json"
    if not p.exists():
        req = urllib.request.Request(
            "https://www.okx.com/api/v5/public/instruments?instType=SWAP", headers={"User-Agent": "liquidus"}
        )
        data = json.load(urllib.request.urlopen(req, timeout=60))["data"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({x["instId"]: float(x["ctVal"]) for x in data}))
    return json.loads(p.read_text())


def reduce(symbol: str, raw: Path | None = None) -> dict[str, int]:
    """Events -> hourly totals per venue (stored). Returns {venue: hours stored}."""
    raw = raw or raw_dir()
    out = {}
    for venue, ex in EXCHANGES.items():
        files = []
        for name in candidates(symbol, ex):
            files = glob.glob(str(raw / f"exchange={ex}/data_type=liquidations/date=*/hour=*/{name}.parquet"))
            if files:
                break
        if not files:
            continue
        x = pd.concat(
            [pd.read_parquet(f, columns=["event_time", "side", "quantity"]) for f in files], ignore_index=True
        )
        q = pd.to_numeric(x["quantity"], errors="coerce").fillna(0.0)
        if ex == "okx_futures":
            q = q * _okx_contract_values().get(name, 1.0)
        if name != symbol and symbol.startswith("1000") and "1000" not in name:
            q = q / 1000.0  # Binance 1000PEPE unit
        t = (pd.to_numeric(x["event_time"]) // 3_600_000 * 3600).astype("int64")
        side = x["side"].str.upper()
        g = (
            pd.DataFrame({"t": t, "liq_long": q.where(side == "SELL", 0.0), "liq_short": q.where(side == "BUY", 0.0)})
            .groupby("t").sum().reset_index()
        )  # fmt: skip
        store.save(g, "chd", symbol, f"liq_{venue}", "1hour")
        out[venue] = len(g)
    return out


@lru_cache(maxsize=1)
def gap_days() -> dict[str, frozenset[int]]:
    """{venue: day starts (UNIX s) on which the archive is incomplete}."""
    raw = json.loads(resources.files("liquidus").joinpath("data/chd_gaps.json").read_text())
    return {v: frozenset(int(pd.Timestamp(d, tz="UTC").timestamp()) for d in days) for v, days in raw.items()}


def hourly(symbol: str) -> dict[str, pd.DataFrame]:
    """Stored hourly liquidations per venue (venues not in the archive are absent)."""
    out = {}
    for venue in EXCHANGES:
        df = store.load("chd", symbol, f"liq_{venue}", "1hour")
        if len(df):
            out[venue] = df
    return out


def target(symbol: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three-venue liquidations at hours t: (long, short, covered). Hours before the archive starts,
    after its last stored hour, or on a gap day of any of the coin's venues are not covered."""
    venues = hourly(symbol)
    L = np.zeros(len(t))
    S = np.zeros(len(t))
    end = 0
    holes = set()
    for venue, df in venues.items():
        x = df.set_index("t").reindex(t)
        L += np.nan_to_num(x["liq_long"].to_numpy(float))
        S += np.nan_to_num(x["liq_short"].to_numpy(float))
        end = max(end, int(df["t"].max()))
        holes |= gap_days()[venue]
    day = t // 86400 * 86400
    ok = (t >= FIRST_FULL_DAY) & (t <= end) & ~np.isin(day, sorted(holes)) if venues else np.zeros(len(t), bool)
    return L, S, ok
