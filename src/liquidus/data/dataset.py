# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Per-step tables the model runs on.

`hourly(symbol)` columns (t = bar start, UNIX seconds, UTC):
    open, high, low, close, volume, taker_buy_volume, taker_sell_volume, trades   Binance, base asset
    oi_start, oi_end        open interest at the start / end of the hour (from the 5-minute series)
    liq_long, liq_short     Binance liquidations (base asset), NaN where unknown; `liq_source` says where from
    liq_long_flow, ...      liquidations used for the opening flow (never NaN, see below)
    has_oi, has_liq         masks

`fivemin(hourly_df, symbol)` is the 5-minute simulation table aligned with the hourly one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import store

__all__ = ["clean_oi", "fivemin", "hourly"]

# Known exchange errors in the Binance OI archive: the whole window is replaced by interpolation.
# 2026-10-15 10:50-16:00 UTC: about 46 symbols jumped between two levels at once (ETH 19 %, XRP 40 %) and hit 0.
KNOWN_BAD = [(1792061400, 1792080000)]


def clean_oi(oi: pd.DataFrame) -> pd.Series:
    """Clean the Binance 5-minute OI series; returns t -> oi with bad points interpolated.

    The archive has rare but destructive errors. The model derives position openings from changes in OI,
    so a jump from 0 back to the true value would open a whole market's worth of fake positions in five
    minutes. The rules are deliberately narrow, so real moves (crashes) are untouched:
      1. oi <= 0 or oi_value <= 0
      2. frozen: the same value repeated 3+ times in a row (all but the first)
      3. one-point spikes that revert: > 2 % away from both neighbours in the same direction while the
         neighbours are within 1 % of each other
      4. known exchange errors (KNOWN_BAD)
    """
    s = oi.set_index("t")["oi"].astype(float).copy()
    for a, b in KNOWN_BAD:
        s[(s.index >= a) & (s.index <= b)] = np.nan
    bad = s <= 0
    if "oi_value" in oi:
        bad |= oi.set_index("t")["oi_value"] <= 0
    s[bad] = np.nan
    same = s.diff() == 0
    run_len = same.groupby((~same).cumsum()).transform("sum")
    s[same & (run_len >= 2)] = np.nan
    prev, nxt = s.shift(1), s.shift(-1)
    up = (s / prev - 1 > 0.02) & (s / nxt - 1 > 0.02)
    dn = (s / prev - 1 < -0.02) & (s / nxt - 1 < -0.02)
    s[(up | dn) & ((nxt / prev - 1).abs() < 0.01)] = np.nan
    return s.interpolate("index", limit_area="inside")


def _to_base(values: pd.Series, unit: str, price: pd.Series) -> pd.Series:
    if unit == "base":
        return values
    if unit == "usd":
        return values / price
    raise ValueError(unit)


def hourly(symbol: str, coinalyze_symbol: str | None = None, coinalyze_unit: str = "base",
           source: str = "binance", liquidations: str = "coinalyze") -> pd.DataFrame:  # fmt: skip
    """Hourly table: Binance candles and OI, Binance liquidations.

    liquidations="coinalyze" (live server: recent hours) or "chd" (public cryptohftdata archive, used by
    `liquidus evaluate` so that anyone can reproduce the numbers).
    """
    if liquidations not in ("coinalyze", "chd"):
        raise ValueError(liquidations)
    coinalyze_symbol = coinalyze_symbol or f"{symbol}_PERP.A"
    k = store.load(source, symbol, "klines", "1hour")
    if not len(k):
        raise RuntimeError(f"no candles for {symbol}: run `liquidus fetch binance --symbol {symbol}`")
    df = k.set_index("t").sort_index()
    typical = (df["high"] + df["low"] + df["close"]) / 3

    oi = store.load(source, symbol, "oi", "5min")
    if len(oi):
        s = clean_oi(oi)
        df["oi_start"] = s.reindex(df.index).to_numpy()
        df["oi_end"] = s.reindex(df.index + 3600).to_numpy()
    else:
        df["oi_start"] = df["oi_end"] = np.nan
    df["has_oi"] = df["oi_start"].notna() & df["oi_end"].notna()

    df["liq_long"] = np.nan
    df["liq_short"] = np.nan
    df["liq_source"] = ""
    if liquidations == "chd":
        from . import chd

        t = df.index.to_numpy()
        bn = chd.hourly(symbol).get("binance")
        if bn is not None:
            x = bn.set_index("t").reindex(t)
            ok = (t >= chd.FIRST_FULL_DAY) & (t <= int(bn["t"].max()))
            ok &= ~np.isin(t // 86400 * 86400, sorted(chd.gap_days()["binance"]))
            for side in ("liq_long", "liq_short"):
                df[side] = np.where(ok, np.nan_to_num(x[side].to_numpy(float)), np.nan)
            df.loc[ok, "liq_source"] = "chd"
        df["has_liq"] = df["liq_long"].notna()
        df["liq_long_flow"] = df["liq_long"].fillna(0.0)
        df["liq_short_flow"] = df["liq_short"].fillna(0.0)
        return df.reset_index()

    cz = store.load("coinalyze", coinalyze_symbol, "liq", "1hour")
    cz_oi = store.load("coinalyze", coinalyze_symbol, "oi", "1hour")
    if len(cz):
        # Coinalyze skips hours without liquidations: inside the endpoint's coverage (hours where its OI
        # series exists) a missing hour means zero
        covered = set(cz_oi["t"]) | set(cz["t"]) if len(cz_oi) else set(cz["t"])
        cz = cz.set_index("t").reindex(df.index)
        inside = df.index.isin(sorted(covered))
        cz.loc[inside, ["liq_long", "liq_short"]] = cz.loc[inside, ["liq_long", "liq_short"]].fillna(0.0)
        m = cz["liq_long"].notna()
        df.loc[m, "liq_long"] = _to_base(cz.loc[m, "liq_long"], coinalyze_unit, typical[m])
        df.loc[m, "liq_short"] = _to_base(cz.loc[m, "liq_short"], coinalyze_unit, typical[m])
        df.loc[m, "liq_source"] = "coinalyze"
    df["has_liq"] = df["liq_long"].notna()

    # The opening flow (A = dOI + h*OI + liquidations) needs a value every hour. Where hourly data is
    # missing, Coinalyze daily liquidations are spread over the day's hours by volume. These columns
    # are only used for the flow; fitting and validation always use the has_liq mask.
    df["liq_long_flow"] = df["liq_long"]
    df["liq_short_flow"] = df["liq_short"]
    daily = store.load("coinalyze", coinalyze_symbol, "liq", "daily")
    if len(daily):
        day = (df.index // 86400) * 86400
        share = df["volume"] / df["volume"].groupby(day).transform("sum")
        d = daily.set_index("t").reindex(day)
        need = ~df["has_liq"]
        for side in ("long", "short"):
            est = _to_base(pd.Series(d[f"liq_{side}"].to_numpy(), index=df.index), coinalyze_unit, typical) * share
            df.loc[need, f"liq_{side}_flow"] = est[need]
    df[["liq_long_flow", "liq_short_flow"]] = df[["liq_long_flow", "liq_short_flow"]].fillna(0.0)
    return df.reset_index()


def continuous_start(symbol: str, source: str = "binance") -> int:
    """First UTC day after the last hole longer than one hour in the 1- / 5-minute candles (Binance's archive
    has a few, e.g. ZECUSDT in 2022). A simulation must not run across a hole: the price would jump."""
    return (first_continuous(symbol, source) + 86399) // 86400 * 86400


def first_continuous(symbol: str, source: str = "binance") -> int:
    """First 5-minute bar after the last hole longer than one hour in the 1- / 5-minute candles."""
    t = []
    for interval in ("5min", "1min"):
        m = store.load(source, symbol, "klines", interval)
        if len(m):
            t.append(m["t"].to_numpy() // 300 * 300)
    if not t:
        raise RuntimeError(f"no 1- or 5-minute candles for {symbol}")
    t = np.unique(np.concatenate(t))
    holes = np.flatnonzero(np.diff(t) > 3600)
    return int(t[holes[-1] + 1]) if len(holes) else int(t[0])


def fivemin(hourly_df: pd.DataFrame, symbol: str, source: str = "binance") -> pd.DataFrame:
    """5-minute simulation table covering the hours of `hourly_df`.

    Columns: t, hour, open/high/low/close/volume (from 1-minute candles where stored, else 5-minute ones),
    oi_start/oi_end (5-minute OI),
    liq_long_flow/liq_short_flow (the hour's flow liquidations spread over its 5-minute bars by volume).
    """
    hours = hourly_df["t"].to_numpy()
    lo, hi = hours[0], hours[-1] + 3600
    parts = []
    for interval in ("5min", "1min"):  # 1-minute candles win where both exist (later part of the history)
        m = store.load(source, symbol, "klines", interval)
        if not len(m):
            continue
        m = m[(m["t"] >= lo) & (m["t"] < hi)]
        g = m.groupby(m["t"] // 300 * 300)
        parts.append(pd.DataFrame({
            "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
            "volume": g["volume"].sum(), "taker_buy_volume": g["taker_buy_volume"].sum(),
        }))  # fmt: skip
    if not parts:
        raise RuntimeError(f"no 1- or 5-minute candles for {symbol}: run `liquidus fetch binance --symbol {symbol}`")
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    full = np.arange(hours[0], hours[-1] + 3600, 300)
    missing = len(full) - int(np.isin(full, d.index.to_numpy()).sum())
    if missing > max(12, len(full) // 1000):
        # filling a large hole would freeze the price and corrupt the model: fail instead
        raise RuntimeError(f"{symbol}: 1-minute data incomplete ({missing} / {len(full)} 5-minute bars missing)")
    d = d.reindex(full)  # bars without trades: previous close, zero volume
    d["close"] = d["close"].ffill()
    for c in ("open", "high", "low"):
        d[c] = d[c].fillna(d["close"])
    d[["volume", "taker_buy_volume"]] = d[["volume", "taker_buy_volume"]].fillna(0.0)
    d.index.name = "t"
    d["hour"] = (d.index // 3600) * 3600

    oi = store.load(source, symbol, "oi", "5min")
    s = clean_oi(oi) if len(oi) else pd.Series(dtype=float)
    d["oi_start"] = s.reindex(d.index).interpolate(limit_area="inside").to_numpy()
    d["oi_end"] = s.reindex(d.index + 300).interpolate(limit_area="inside").to_numpy()

    h = hourly_df.set_index("t")
    vol_h = d.groupby("hour")["volume"].transform("sum").replace(0, np.nan)
    share = (d["volume"] / vol_h).fillna(1.0 / 12)
    for side in ("long", "short"):
        d[f"liq_{side}_flow"] = h[f"liq_{side}_flow"].reindex(d["hour"]).to_numpy() * share.to_numpy()
    return d.reset_index()
