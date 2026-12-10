"""Chart model: the heatmap, candles and calibrated amounts behind `liquidus serve`.

For one coin, the model is simulated over the whole stored history (the long-lived class needs months of
warm-up) and the density of every lifetime class is recorded only at the bar ends the chart shows: the
last `bars` bars of each timeframe (1h, 4h, 12h, 1D, UTC-aligned; the last bar may still be open).

Units:
- The simulation works in arbitrary model units. The daily calibration of `liquidus.evaluate` (refit each
  UTC day on the previous 120 days) gives, per day and side, the coefficient that converts swept model
  mass into coins. Numbers (profile values, ruler, "swept to here") use the coefficient of the bar's own
  day, so they carry no look-ahead.
- Colours and profile bar lengths use one constant per coin and side (the median daily coefficient of the
  last 90 calibrated days), so that the map does not flicker from day to day.

Everything is cached under <data dir>/chart/; a cached result is reused while the data has not changed.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import __version__
from .data import chd, dataset, store, venues
from .evaluate import daily_fit, designs
from .model import Grid, simulate
from .model.spec import load_model

TIMEFRAMES = {"1h": 1, "4h": 4, "12h": 12, "1d": 24}  # name -> hours per bar
SPH = 12  # 5-minute steps per hour
BIN = 2  # grid cells merged into one heatmap row (0.05 % x 2 = 0.1 %)
PAD = 0.35  # ln-price margin kept above and below each timeframe's price range
WARMUP_DAYS = 14  # first days of the simulation are not shown
LAYERS = ("short", "mid", "long")
SOFT_A, SOFT_B = 0.015, 4.0  # display-only smoothing: sigma (rows) = A * distance from price (rows) + B
CACHE_VERSION = "c1"


def _blocks(n_hours: int, per: int, bars: int) -> tuple[np.ndarray, np.ndarray]:
    """Start and end hour (inclusive) of the last `bars` UTC-aligned bars; hour 0 is a UTC midnight."""
    n = (n_hours + per - 1) // per
    k = np.arange(max(0, n - bars), n)
    return k * per, np.minimum(k * per + per - 1, n_hours - 1)


def _gblur(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(a, sigma=sigma, axis=1, mode="nearest", truncate=3.0)


def soften(a: np.ndarray, x: np.ndarray, lnp: np.ndarray, dxb: float) -> np.ndarray:
    """Display-only smoothing of a (bars, rows) density: each leverage bucket is a sum of discrete
    sub-leverages, which leaves thin stripes far from price; they are blurred with a width that grows
    with the distance from the bar's close. Numbers are always computed from the unsmoothed density."""
    sig = SOFT_A * np.abs(x[None, :] - lnp[:, None]) / dxb + SOFT_B
    n_lev = int(min(8, np.ceil(np.log2(max(float(sig.max()), SOFT_B * 1.0001) / SOFT_B)))) + 1
    a32 = np.asarray(a, np.float32)
    B = np.stack([_gblur(a32, SOFT_B * 2.0**i) for i in range(n_lev)])
    k = np.clip(np.log2(sig / SOFT_B), 0, n_lev - 1 - 1e-6)
    i0 = np.floor(k).astype(np.intp)
    w = (k - i0).astype(np.float32)
    b0 = np.take_along_axis(B, i0[None], 0)[0]
    b1 = np.take_along_axis(B, np.minimum(i0 + 1, n_lev - 1)[None], 0)[0]
    return np.maximum((1 - w) * b0 + w * b1, 0.0)


@dataclass
class View:
    """One timeframe: candles, liquidations and the recorded density (model units)."""

    t: np.ndarray  # bar open time
    hour: np.ndarray  # index of the bar's last hour
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    liq: dict  # side -> real liquidations per bar (NaN where unknown)
    pred: dict  # side -> model-predicted liquidations per bar (NaN where uncalibrated)
    j0: int  # first heatmap row (in BIN units of the grid)
    rows: int
    rho: dict  # (side, layer) -> (bars, rows) float32 density, model units
    warm: np.ndarray  # bar inside the warm-up period
    cache: dict = field(default_factory=dict)


class ChartModel:
    def __init__(self, symbol: str, model: str = "v1", bars: int = 1000, liquidations: str = "auto"):
        t0 = time.time()
        self.symbol = symbol.upper()
        self.spec = load_model(model)
        self.model_name = model
        self.bars = bars
        self.source = liquidations
        if liquidations == "auto":
            has_cz = len(store.load("coinalyze", f"{self.symbol}_PERP.A", "liq", "1hour")) > 0
            self.source = "coinalyze" if has_cz else "chd"
        h, d5 = self._inputs()
        self.key = self._key(h)
        path = store.root() / "chart" / f"{self.symbol}-{self.key}.npz"
        if path.exists():
            self._load(path, h)
            how = "loaded from cache"
        else:
            self._build(h, d5)
            self._save(path)
            for old in path.parent.glob(f"{self.symbol}-*.npz"):
                if old != path:
                    old.unlink(missing_ok=True)
            how = "built"
        self.last_hour = int(h["t"].iloc[-1])
        print(f"{self.symbol}: chart model {how} in {time.time() - t0:.0f} s", flush=True)

    # ------------------------------------------------------------------ inputs
    def _inputs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = dataset.hourly(self.symbol, liquidations=self.source)
        t = df["t"].to_numpy()
        if self.source == "coinalyze":
            try:
                df = venues.attach(df, self.symbol)  # Binance + Bybit + OKX where fetched
            except Exception as e:  # noqa: BLE001 - the chart still works with Binance only
                print(f"{self.symbol}: three-venue target unavailable ({e}); using Binance only", flush=True)
            self.y = {"L": df["liq_long"].to_numpy(float), "S": df["liq_short"].to_numpy(float)}
            self.has = df["has_liq"].fillna(False).to_numpy(bool)
        else:
            yL, yS, has = chd.target(self.symbol, t)
            self.y, self.has = {"L": np.where(has, yL, np.nan), "S": np.where(has, yS, np.nan)}, has
        start = max((int(t[0]) // 86400 + 1) * 86400, dataset.continuous_start(self.symbol))
        keep = t >= start
        h = df[keep].reset_index(drop=True)
        self.y = {s: v[keep] for s, v in self.y.items()}
        self.has = self.has[keep]
        d5 = dataset.fivemin(h, self.symbol)
        if len(d5) != SPH * len(h):
            raise RuntimeError(f"{self.symbol}: 5-minute table does not match the hours")
        return h, d5

    def _key(self, h: pd.DataFrame) -> str:
        s = json.dumps([CACHE_VERSION, __version__, self.spec.raw, self.bars, self.source, len(h),
                        int(h["t"].iloc[-1]), float(np.nansum(h["close"].to_numpy()[-48:])),
                        float(np.nansum(self.y["L"][-48:])), float(np.nansum(self.y["S"][-48:]))],
                       sort_keys=True, default=str)  # fmt: skip
        return hashlib.sha1(s.encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ build
    def _build(self, h: pd.DataFrame, d5: pd.DataFrame) -> None:
        spec, T = self.spec, len(h)
        ker = spec.kernel_for(self.symbol)
        self.grid = Grid.for_data(d5["low"].to_numpy(), d5["high"].to_numpy(), pad=ker.max_finite_delta + 0.05)
        win = {tf: _blocks(T, per, self.bars) for tf, per in TIMEFRAMES.items()}
        ends = np.unique(np.concatenate([e for _, e in win.values()]))
        row_of = {int(e): i for i, e in enumerate(ends)}
        lo, hi = h["low"].to_numpy(float), h["high"].to_numpy(float)
        band = {}
        for tf, (st, _) in win.items():
            a, b = np.log(lo[st[0] :].min()) - PAD, np.log(hi[st[0] :].max()) + PAD
            j0 = max(0, int((a - self.grid.x0) / self.grid.dx) // BIN)
            j1 = min((self.grid.n + BIN - 1) // BIN, int((b - self.grid.x0) / self.grid.dx) // BIN + 1)
            band[tf] = (j0, j1)
        rho = {tf: {(s, L): np.zeros((len(win[tf][1]), band[tf][1] - band[tf][0]), np.float32)
                    for s in "LS" for L in LAYERS} for tf in TIMEFRAMES}  # fmt: skip
        acc = {"L": np.zeros(T), "S": np.zeros(T)}
        by_decay: dict[float, dict] = {}
        for side, c in spec.classes:
            by_decay.setdefault(c.decay_per_hour, {})[side] = c
        K = ker.k
        for decay, cls in by_decay.items():
            cL, cS = cls.get("L"), cls.get("S")
            r = simulate(d5, self.grid, ker, decay, cL.coef if cL else np.zeros(K), cS.coef if cS else np.zeros(K),
                         rec_bin=BIN, step_hours=spec.step_hours, rec_steps=ends * SPH + SPH - 1)  # fmt: skip
            for side, c, X, rec in (("L", cL, r.XL, r.rec_L), ("S", cS, r.XS, r.rec_S)):
                if c is None:
                    continue
                acc[side] += (X @ c.coef).reshape(T, SPH).sum(1)
                for tf, (_, e) in win.items():
                    j0, j1 = band[tf]
                    rho[tf][(side, c.layer)] += rec[[row_of[int(x)] for x in e], j0:j1]
            del r
        # daily calibration (same as liquidus.evaluate): coefficient 0 converts swept mass into coins
        Z = designs(h, d5, acc)
        days = np.unique(h["t"].to_numpy() // 86400)
        self.lam, self.coef = {}, {}
        for side in "LS":
            y = np.nan_to_num(self.y[side])
            lam, co = daily_fit(h["t"].to_numpy(), self.has, Z[("v1", side)], y, days, 10.0)
            self.lam[side] = lam
            self.coef[side] = {d: float(c[0]) for d, c in co.items()}
        self._views(h, win, band, rho)

    def _views(self, h, win, band, rho) -> None:
        th = h["t"].to_numpy()
        day_of_hour = th // 86400
        self.scale_day = {}  # side -> per hour: coefficient of that hour's day (NaN if uncalibrated)
        for side in "LS":
            co = self.coef[side]
            self.scale_day[side] = np.array([co.get(int(d), np.nan) for d in day_of_hour])
        recent = {s: [v for d, v in sorted(self.coef[s].items())][-90:] for s in "LS"}
        self.display = {s: float(np.median(recent[s])) if recent[s] else 1.0 for s in "LS"}
        warm_end = th[0] + WARMUP_DAYS * 86400
        self.V = {}
        for tf, (st, en) in win.items():
            idx = st - st[0]
            o = st[0]

            def red(x, fn=np.add, o=o, idx=idx):
                return fn.reduceat(np.asarray(x, float)[o:], idx)

            full = red(self.has.astype(int)) == (en - st + 1)
            liq = {s: np.where(full, red(np.nan_to_num(self.y[s])), np.nan) for s in "LS"}
            pred = {s: red(self.lam[s]) for s in "LS"}  # NaN propagates: uncalibrated bars stay NaN
            self.V[tf] = View(
                t=th[st] // (TIMEFRAMES[tf] * 3600) * (TIMEFRAMES[tf] * 3600), hour=en,
                o=h["open"].to_numpy(float)[st], h=red(h["high"], np.maximum), l=red(h["low"], np.minimum),
                c=h["close"].to_numpy(float)[en], v=red(h["volume"]), liq=liq, pred=pred,
                j0=band[tf][0], rows=band[tf][1] - band[tf][0], rho=rho[tf], warm=th[st] < warm_end,
            )  # fmt: skip

    # ------------------------------------------------------------------ cache
    def _save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        z = {"grid": np.array([self.grid.x0, self.grid.dx, self.grid.n])}
        for s in "LS":
            z[f"lam|{s}"] = self.lam[s]
            d = np.array(sorted(self.coef[s].items()), float).reshape(-1, 2)
            z[f"coef|{s}"] = d
        for tf, v in self.V.items():
            z[f"band|{tf}"] = np.array([v.j0, v.rows])
            for (s, L), a in v.rho.items():
                z[f"rho|{tf}|{s}|{L}"] = a
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **z)
        tmp.replace(path)

    def _load(self, path, h) -> None:
        z = np.load(path)
        x0, dx, n = z["grid"]
        self.grid = Grid(float(x0), float(dx), int(n))
        self.lam = {s: z[f"lam|{s}"] for s in "LS"}
        self.coef = {s: {int(d): float(c) for d, c in z[f"coef|{s}"]} for s in "LS"}
        T = len(h)
        win = {tf: _blocks(T, per, self.bars) for tf, per in TIMEFRAMES.items()}
        band, rho = {}, {}
        for tf in TIMEFRAMES:
            j0, rows = (int(x) for x in z[f"band|{tf}"])
            band[tf] = (j0, j0 + rows)
            rho[tf] = {(s, L): z[f"rho|{tf}|{s}|{L}"] for s in "LS" for L in LAYERS}
        self._views(h, win, band, rho)

    # ------------------------------------------------------------------ outputs
    def x0(self, tf: str) -> float:
        return self.grid.x0 + self.V[tf].j0 * BIN * self.grid.dx

    @property
    def dxb(self) -> float:
        return self.grid.dx * BIN

    def meta(self, tf: str) -> dict:
        v = self.V[tf]
        return {
            "symbol": self.symbol, "tf": tf, "timeframes": list(TIMEFRAMES), "model": self.model_name,
            "bars": len(v.t), "rows": v.rows, "x0": self.x0(tf), "dx": self.dxb, "layers": list(LAYERS),
            "liquidations": self.source, "last_hour": self.last_hour, "display_scale": self.display,
        }  # fmt: skip

    def candles(self, tf: str) -> dict:
        v = self.V[tf]
        med = float(np.nanmedian(v.c[-200:]))
        dec = int(np.clip(np.ceil(4 - np.log10(med)), 2, 8)) if med > 0 else 2  # displayed price decimals

        def r(x, n=dec + 2):
            return [None if not np.isfinite(q) else round(float(q), n) for q in x]

        return {"t": [int(x) for x in v.t], "o": r(v.o), "h": r(v.h), "l": r(v.l), "c": r(v.c), "v": r(v.v, 3),
                "liqL": r(v.liq["L"], 3), "liqS": r(v.liq["S"], 3), "predL": r(v.pred["L"], 3),
                "predS": r(v.pred["S"], 3), "decimals": dec}  # fmt: skip

    def _density(self, tf: str, side: str, layers, smooth: bool) -> np.ndarray:
        """(bars, rows) density in display coins (constant per-coin scale), optionally smoothed."""
        v = self.V[tf]
        out = 0.0
        for L in layers:  # smoothing is linear: smooth each layer once and sum
            key = ("dens", side, L, smooth)
            if key not in v.cache:
                a = v.rho[(side, L)].astype(np.float64) * self.display[side]
                if smooth:
                    x = self.x0(tf) + (np.arange(v.rows) + 0.5) * self.dxb
                    a = soften(a, x, np.log(v.c), self.dxb)
                v.cache[key] = a
            out = out + v.cache[key]
        return out

    def color_scale(self, tf: str, sides: str, layers) -> tuple[float, float]:
        """(median, top) of the colour transform log1p(a / median) / top, over the shown (non warm-up) bars."""
        v = self.V[tf]
        key = ("scale", sides, tuple(layers))
        if key not in v.cache:
            a = sum(self._density(tf, s, layers, True) for s in sides)[~v.warm]
            pos = a[a > 0]
            med = max(float(np.median(pos)) if pos.size else 1.0, 1e-12)
            vr = np.log1p(pos / med)
            v.cache[key] = (med, float(np.percentile(vr, 99.9)) if vr.size else 1.0)
        return v.cache[key]

    def image(self, tf: str, sides: str = "LS", layers=LAYERS) -> bytes:
        """Grey image (uint8), shape (rows, bars), row 0 = highest price. The browser colours it."""
        v = self.V[tf]
        med, top = self.color_scale(tf, sides, layers)
        a = sum(self._density(tf, s, layers, True) for s in sides)
        g = np.clip(np.log1p(a / med) / top * 255.0, 0, 255).astype(np.uint8)
        g[v.warm] = 0
        return np.ascontiguousarray(g.T[::-1]).tobytes()

    def profile(self, tf: str, i: int) -> dict:
        """Density of bar i per side and layer, in coins at the bar's own daily calibration.

        display_*: the smoothed density at the constant display scale (bar lengths, cell colours).
        k: factor from display units to the bar's calibrated coins (None if the day is uncalibrated).
        """
        v = self.V[tf]
        i = int(np.clip(i, 0, len(v.t) - 1))
        hour = int(v.hour[i])
        out = {"i": i, "t": int(v.t[i]), "price": float(v.c[i]), "x0": self.x0(tf), "dx": self.dxb,
               "warm": bool(v.warm[i]), "k": {}, "cscale": {}}  # fmt: skip
        for s, name in (("L", "long"), ("S", "short")):
            sc = self.scale_day[s][hour]
            out["k"][name] = None if not np.isfinite(sc) else sc / self.display[s]
            for L in LAYERS:
                out[f"{name}_{L}"] = np.round(v.rho[(s, L)][i].astype(np.float64) * self.display[s], 5).tolist()
                out[f"display_{name}_{L}"] = np.round(self._density(tf, s, (L,), True)[i], 5).tolist()
        return out
