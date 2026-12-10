# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Out-of-sample validation against real liquidations.

For every coin, side (long / short liquidations) and timeframe, the model's predicted liquidations are
compared with the liquidations that actually happened on Binance + Bybit + OKX (public cryptohftdata
archive, so anyone can reproduce the numbers).

How a prediction is made (identical to the live chart's calibration, no look-ahead):

1. The model simulates positions from Binance candles, open interest and liquidations, and reports, for
   every hour, how much simulated position mass the price swept through (the heatmap "liquidated").
2. Each UTC day, a small non-negative Poisson regression is refit on the previous 120 days only
   (half-life 10 days) and predicts that day's hourly liquidations:
       v1        [model sweep, OI x intrahour move, OI x move^2, constant, volume]
   Baselines use the same procedure with the model sweep replaced:
       price     [breakout below the 24 h / 240 h low (above the high for shorts), breakout x volume, ...]
       volume    [constant, volume] (previous 60 days)
   So "v1 minus price" is exactly what the liquidation map adds beyond price action and volume.
3. Hours are summed into full UTC candles (1h, 4h, 12h, 24h). Score: Poisson pseudo-R^2
   (1 - deviance / deviance of a constant) per coin and side, averaged over coins and sides.
   95% confidence intervals for the differences: bootstrap over whole days.
"""

from __future__ import annotations

import calendar
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import chd, dataset
from .fit import fit_nonneg, pseudo_r2
from .model import Grid, simulate
from .model.spec import load_model

MODELS = ("v1", "price", "volume")
TIMEFRAMES = (1, 4, 12, 24)
SEED, N_BOOT = 20261129, 2000


def ts(day: str) -> int:
    y, m, d = (int(x) for x in day.split("-"))
    return calendar.timegm((y, m, d, 0, 0, 0))


@dataclass
class CoinData:
    symbol: str
    t: np.ndarray  # hour starts
    has: np.ndarray  # target known
    y: dict  # side -> real liquidations (three venues)
    Z: dict  # (model, side) -> hourly design matrix


def sweeps(model, symbol: str, d5: pd.DataFrame, hours: int) -> dict[str, np.ndarray]:
    """Hourly model sweep per side: sum over lifetime classes of swept mass x bucket weights."""
    ker = model.kernel_for(symbol)
    hl = d5["low"].to_numpy(float).reshape(-1, 12).min(1)
    hh = d5["high"].to_numpy(float).reshape(-1, 12).max(1)
    grid = Grid.for_data(hl, hh, pad=ker.max_finite_delta + 0.05)
    acc = {"L": np.zeros(hours), "S": np.zeros(hours)}
    by_decay: dict[float, list] = {}
    for side, c in model.classes:
        by_decay.setdefault(c.decay_per_hour, []).append((side, c))
    for decay, classes in by_decay.items():
        r = simulate(d5, grid, ker, decay, step_hours=model.step_hours)
        for side, c in classes:
            X = r.XL if side == "L" else r.XS
            acc[side] += (X @ c.coef).reshape(hours, -1).sum(1)
    return acc


def coin_data(symbol: str, model_name: str = "v1", end: int | None = None, liq_lag_hours: int = 0) -> CoinData:
    model = load_model(model_name)
    df = dataset.hourly(symbol, liquidations="chd")
    if liq_lag_hours:  # sensitivity check: the opening flow sees liquidations only from earlier hours
        for c in ("liq_long_flow", "liq_short_flow"):
            df[c] = df[c].shift(liq_lag_hours).fillna(0.0)
    start = max((int(df["t"].iloc[0]) // 86400 + 1) * 86400, dataset.continuous_start(symbol))
    h = df[(df["t"] >= start) & ((df["t"] < end) if end else True)].reset_index(drop=True)
    d5 = dataset.fivemin(h, symbol)
    if len(d5) != 12 * len(h):
        raise RuntimeError(f"{symbol}: 5-minute table does not match the hours")
    t = h["t"].to_numpy()
    acc = sweeps(model, symbol, d5, len(h))
    yL, yS, has = chd.target(symbol, t)
    return CoinData(symbol, t, has, {"L": yL, "S": yS}, designs(h, d5, acc))


def designs(h: pd.DataFrame, d5: pd.DataFrame, acc: dict[str, np.ndarray]) -> dict:
    """Hourly design matrices of the daily calibration, per (model, side). acc: hourly model sweep per side.

    v1: [sweep, OI x intrahour move, OI x move^2, 1, volume]; the first coefficient converts the model's
    swept mass into coins and is what the chart uses to label the heatmap.
    """
    t = h["t"].to_numpy()
    vol5 = d5["volume"].to_numpy(float)
    vol = h["volume"].to_numpy(float)
    oi = h["oi_start"].ffill().bfill().to_numpy(float)
    one = np.ones(len(t))
    Z = {}
    for side in "LS":
        o, lo, hi = (h[c].to_numpy(float) for c in ("open", "low", "high"))
        exc = np.maximum(0.0, np.log(o / lo) if side == "L" else np.log(hi / o))
        move = np.c_[oi * exc, oi * exc**2]
        x = pd.Series(np.log((d5["low"] if side == "L" else d5["high"]).to_numpy(float)))
        cols = []
        for n in (24, 240):
            roll = x.shift(1).rolling(n * 12, min_periods=1)
            prev = (roll.min() if side == "L" else roll.max()).bfill().to_numpy()
            b = np.maximum(0.0, prev - x.to_numpy()) if side == "L" else np.maximum(0.0, x.to_numpy() - prev)
            cols.append(b)
            if n == 24:
                cols.append(b * vol5)
        E = np.column_stack(cols).reshape(len(t), 12, -1).sum(1)
        base = np.c_[move, one, vol]
        Z[("v1", side)] = np.c_[acc[side], base]
        Z[("price", side)] = np.c_[E, base]
        Z[("volume", side)] = np.c_[one, vol]
    return Z


def daily_predictions(t, has, Z, y, days, half_life: float | None) -> np.ndarray:
    """Refit each day on the days before it; predict that day's hours. NaN where not enough history."""
    return daily_fit(t, has, Z, y, days, half_life)[0]


def daily_fit(t, has, Z, y, days, half_life: float | None) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """daily_predictions plus the coefficients fitted for each day (day number -> coefficients)."""
    day = t // 86400
    lam = np.full(len(t), np.nan)
    coefs: dict[int, np.ndarray] = {}
    window = 60 if half_life is None else 120
    for d in days:
        if (has & (day >= d - 60) & (day < d)).sum() < 30 * 24:
            continue
        m = has & (day >= d - window) & (day < d)
        if y[m].sum() <= 0:
            continue
        w = np.ones(m.sum()) if half_life is None else 0.5 ** ((d - day[m] - 0.5) / half_life)
        c, _ = fit_nonneg(Z[m] * w[:, None], y[m] * w, n_starts=1)
        sel = day == d
        lam[sel] = Z[sel] @ c
        coefs[int(d)] = c
    return lam, coefs


def to_candles(t, y, lam, ok, sec):
    """Sum hours into UTC-aligned candles; only candles whose hours are all known."""
    per = sec // 3600
    g = pd.DataFrame({"b": t // sec, "y": np.where(ok, y, 0.0), "ok": ok.astype(int)})
    for n, v in lam.items():
        g[n] = np.where(ok, v, 0.0)
    g = g.groupby("b").sum()
    g = g[g["ok"] == per]
    return g.index.to_numpy() * sec, g["y"].to_numpy(), {n: g[n].to_numpy() for n in lam}


def evaluate_coin(symbol: str, start: int, end: int, model_name: str = "v1", liq_lag_hours: int = 0) -> dict:
    """Per side and timeframe: candle times, real and predicted liquidations."""
    t0 = time.time()
    d = coin_data(symbol, model_name, end, liq_lag_hours)
    days = np.unique(d.t[(d.t >= start) & (d.t < end)] // 86400)
    out = {"symbol": symbol, "cells": {}}
    for side in "LS":
        y = d.y[side]
        lam = {
            n: daily_predictions(d.t, d.has, d.Z[(n, side)], y, days, None if n == "volume" else 10.0)
            for n in MODELS
        }  # fmt: skip
        ok = (d.t >= start) & (d.t < end) & d.has & np.all([np.isfinite(v) for v in lam.values()], 0)
        for k in TIMEFRAMES:
            b, yy, L = to_candles(d.t, y, lam, ok, k * 3600)
            if len(yy) >= 20 and yy.sum() > 0:
                out["cells"][f"{k}h|{side}"] = (b, yy, L)
    out["seconds"] = round(time.time() - t0)
    return out


def _boot(cells, rng):
    """Bootstrap over whole UTC days: mean over cells of R^2(v1) - R^2(baseline)."""
    days = np.unique(np.concatenate([b // 86400 for b, _, _ in cells]))
    res = {"v1-price": [], "v1-volume": []}
    idx = [np.searchsorted(days, b // 86400) for b, _, _ in cells]
    for _ in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
        diffs = {k: [] for k in res}
        for (_, y, L), ix in zip(cells, idx, strict=True):
            w = cnt[ix].astype(float)
            if w.sum() < 5 or (w * y).sum() <= 0:
                continue
            r = {n: pseudo_r2(y, L[n], w) for n in MODELS}
            for k in diffs:
                diffs[k].append(r["v1"] - r[k.split("-")[1]])
        for k in res:
            res[k].append(np.mean(diffs[k]))
    return {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] for k, v in res.items()}


def summarize(results: list[dict], bootstrap: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    for k in TIMEFRAMES:
        cells = [r["cells"][f"{k}h|{s}"] for r in results for s in "LS" if f"{k}h|{s}" in r["cells"]]
        if not cells:
            continue
        r2 = {n: [pseudo_r2(y, L[n]) for _, y, L in cells] for n in MODELS}
        row = {"cells": len(cells), "r2": {n: round(float(np.mean(v)), 4) for n, v in r2.items()}}
        for side in "LS":
            sc = [r["cells"][f"{k}h|{side}"] for r in results if f"{k}h|{side}" in r["cells"]]
            row[f"r2_{side}"] = {n: round(float(np.mean([pseudo_r2(y, L[n]) for _, y, L in sc])), 4) for n in MODELS}
        if bootstrap:
            row["ci95"] = _boot(cells, rng)
        out[f"{k}h"] = row
    out["per_coin"] = {}
    for r in results:
        out["per_coin"][r["symbol"]] = {
            key: {n: round(float(pseudo_r2(y, L[n])), 4) for n in MODELS} for key, (_, y, L) in r["cells"].items()
        }
    return out


def _safe(symbol: str, start: int, end: int, model_name: str, liq_lag_hours: int = 0) -> dict:
    try:
        return evaluate_coin(symbol, start, end, model_name, liq_lag_hours)
    except Exception as e:  # one coin with bad data must not stop the others; it is reported
        return {"symbol": symbol, "error": f"{type(e).__name__}: {e}"}


def run(
    symbols: list[str],
    start: str,
    end: str,
    model_name: str = "v1",
    jobs: int = 1,
    bootstrap: bool = True,
    liq_lag_hours: int = 0,
) -> dict:
    a, b = ts(start), ts(end)
    n = len(symbols)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            results = list(ex.map(_safe, symbols, [a] * n, [b] * n, [model_name] * n, [liq_lag_hours] * n))
    else:
        results = [_safe(s, a, b, model_name, liq_lag_hours) for s in symbols]
    for r in results:
        print(f"  {r['symbol']}: " + (f"FAILED ({r['error']})" if "error" in r else f"{r['seconds']} s"), flush=True)
    failed = {r["symbol"]: r["error"] for r in results if "error" in r}
    ok = [r for r in results if "error" not in r]
    coins = [r["symbol"] for r in ok]
    res = {
        "model": model_name,
        "window": [start, end],
        "coins": coins,
        "failed": failed,
        "liq_lag_hours": liq_lag_hours,
    }
    return {**res, **summarize(ok, bootstrap)}


def format_table(res: dict) -> str:
    lines = [
        f"model {res['model']}, window {res['window'][0]} -> {res['window'][1]}, {len(res['coins'])} coins",
        f"{'':5s} {'v1':>7s} {'price':>7s} {'volume':>7s} {'v1-price (95% CI)':>26s}   long / short (v1)",
    ]
    for k in TIMEFRAMES:
        row = res.get(f"{k}h")
        if not row:
            continue
        r = row["r2"]
        ci = row.get("ci95", {}).get("v1-price")
        d = f"{r['v1'] - r['price']:+.4f}" + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "")
        lines.append(
            f"{k:>3d}h  {r['v1']:7.4f} {r['price']:7.4f} {r['volume']:7.4f} {d:>26s}   "
            f"{row['r2_L']['v1']:.4f} / {row['r2_S']['v1']:.4f}"
        )  # fmt: skip
    return "\n".join(lines)


def save(res: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
