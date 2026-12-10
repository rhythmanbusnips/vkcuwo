"""Multi-venue liquidation target: Binance + Bybit + OKX (main USDT perpetuals, from Coinalyze).

The model's INPUT stays Binance (`liq_*_flow`). The fitting and calibration TARGET is the sum over the
three venues, because a position opened on Binance can be liquidated anywhere the price moves.

Bybit (Coinalyze exchange code 6) and OKX (3) are stored under their own Coinalyze symbols. Coverage of
a venue starts at its first stored hour; if the venue's daily series starts on the same date (a newly
listed market), earlier hours count as zero, otherwise they are outside coverage. Coinalyze skips hours
without liquidations, so a missing hour inside coverage is zero.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import store

VENUES = {"bybit": "6", "okx": "3"}


def _markets_file() -> Path:
    return store.root() / "coinalyze" / "markets.json"


def _mult(base: str) -> float:
    m = re.match(r"^(\d+)(.*)$", base)
    return float(m.group(1)) if m and m.group(2) else 1.0


def _norm(base: str) -> str:
    m = re.match(r"^(\d+)(.*)$", base)
    return m.group(2) if m and m.group(2) else base


def markets(refresh: bool = False) -> list[dict]:
    """Coinalyze perpetual markets (refreshed at most daily; no network access when refresh=False)."""
    path = _markets_file()
    if refresh and (not path.exists() or time.time() - path.stat().st_mtime > 86400):
        from . import coinalyze

        rows = [
            m for m in coinalyze.get("future-markets")
            if m.get("is_perpetual") and m.get("exchange") in ("A", *VENUES.values())
        ]  # fmt: skip
        keep = ("symbol", "exchange", "base_asset", "quote_asset", "oi_lq_vol_denominated_in")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([{k: m.get(k) for k in keep} for m in rows]))
        tmp.replace(path)
    return json.loads(path.read_text()) if path.exists() else []


def symbols(sym: str, refresh: bool = False) -> dict[str, tuple[str, float]]:
    """Binance symbol -> {venue: (Coinalyze symbol, unit factor)}. The factor converts the venue's contract
    unit to Binance's base unit (e.g. OKX PEPE -> 1000PEPE: 1/1000). USDT-quoted, base-denominated only."""
    mk = markets(refresh)
    bn = next((m for m in mk if m["symbol"] == f"{sym}_PERP.A"), None)
    if bn is None:
        return {}
    out = {}
    for name, code in VENUES.items():
        cand = [
            m for m in mk
            if m["exchange"] == code and m.get("quote_asset") == "USDT"
            and m.get("oi_lq_vol_denominated_in") == "BASE_ASSET" and _norm(m["base_asset"]) == _norm(bn["base_asset"])
        ]  # fmt: skip
        if cand:
            m = next((c for c in cand if c["base_asset"] == bn["base_asset"]), cand[0])
            out[name] = (m["symbol"], _mult(m["base_asset"]) / _mult(bn["base_asset"]))
    return out


def update(sym: str, intervals=("1hour",)) -> None:
    """Fetch Bybit / OKX liquidations (on the first call: everything Coinalyze still keeps)."""
    from . import coinalyze

    for name, (vs, _) in symbols(sym, refresh=True).items():
        for iv in intervals:
            try:
                coinalyze.update(vs, iv, "liq")
            except (Exception, SystemExit) as e:  # one venue failing must not stop the others
                print(f"  {sym}: {name} liquidations not updated ({type(e).__name__}: {e})", flush=True)


def attach(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Replace the target columns by the three-venue sum; Binance originals are kept as `*_bn`.

    Can be called again on a merged table: only rows not yet converted copy their Binance values.
    """
    df = df.copy()
    raw = ~df["_x"].fillna(False).astype(bool).to_numpy() if "_x" in df else np.ones(len(df), bool)
    for c in ("liq_long", "liq_short", "has_liq"):
        if f"{c}_bn" not in df:
            df[f"{c}_bn"] = df[c]
        df.loc[raw, f"{c}_bn"] = df.loc[raw, c]
    t = df["t"].to_numpy()
    has = df["has_liq_bn"].fillna(False).astype(bool).to_numpy()
    L = np.nan_to_num(df["liq_long_bn"].to_numpy(float))
    S = np.nan_to_num(df["liq_short_bn"].to_numpy(float))
    start = -np.inf
    for _name, (vs, f) in symbols(sym).items():
        h = store.load("coinalyze", vs, "liq", "1hour")
        if not len(h):
            continue  # not fetched yet: venue not included
        d = store.load("coinalyze", vs, "liq", "daily")
        first = int(h["t"].min())
        if not (len(d) and abs(int(d["t"].min()) // 86400 - first // 86400) <= 2):
            start = max(start, first)  # retention limit: earlier hours are outside coverage
        x = h.set_index("t").reindex(t)
        L = L + np.nan_to_num(x["liq_long"].to_numpy(float)) * f
        S = S + np.nan_to_num(x["liq_short"].to_numpy(float)) * f
    ok = has & (t >= start)
    df["liq_long"] = np.where(ok, L, np.nan)
    df["liq_short"] = np.where(ok, S, np.nan)
    df["has_liq"] = ok
    df["_x"] = True
    return df
