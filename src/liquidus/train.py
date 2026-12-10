# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Training: fit the leverage weights of every lifetime class from real liquidations.

What is fitted. The simulation is linear in the bucket weights: a class's predicted liquidations are
Σ_k θ_k · X_k, where X_k is the mass swept from leverage bucket k when every bucket gets weight 1. So each
coin is simulated once per lifetime with unit weights (the *basis*, cached), and the weights θ are then a
non-negative Poisson regression shared by all fit coins:

    λ_coin = s_coin · Σ_classes Σ_k θ_k X_k + β_coin · [1, volume]

with a free scale s and a free baseline β per coin (the level of open interest in coins, and liquidations the
map does not explain, differ per coin) and one θ for all of them. Rows are hourly days (three exchanges) and,
on days without hourly data, daily totals (three exchanges, from Coinalyze); each block is weighted by
1 / (number of blocks · its null deviance), so long and short histories count alike.

The leverage mix inside a class. With the Hyperliquid prior (default, as in v1) the mix inside the short and
mid classes is fixed to what Hyperliquid account data shows, so each of those classes has a single weight; the
long class (positions far from liquidation, which Hyperliquid accounts rarely reveal) is free, with neighbouring
buckets tied into groups. With `hl_prior=False` every bucket inside each class's band is free.

Settings for v1 live in `models/v1/train.json`. `liquidus train` reproduces v1 from the data it was fitted on
(see tests and README); with other data or settings it produces a new model file.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .data import chd, dataset, store, venues
from .fit import fit_nonneg, poisson_deviance
from .model import Grid, simulate
from .model.spec import load_model

EPS = 1e-12


def ts(day: str) -> int:
    y, m, d = (int(x) for x in day.split("-"))
    return calendar.timegm((y, m, d, 0, 0, 0))


# --------------------------------------------------------------------------- settings
@dataclass
class TrainConfig:
    model: str  # model whose kernel, closure and lifetimes are used (and whose file is the template)
    fit_coins: list[str]
    fit_end: int  # rows (full UTC days) before this time
    target: str  # hourly target: "coinalyze" (Binance + Bybit + OKX via Coinalyze) or "chd" (public archive)
    warm_days: int  # daily rows only after this many days of simulation
    min_events: int  # a bucket column must be clearly non-zero in at least this many rows
    rel: float  # "clearly non-zero": above rel x the column's maximum
    bands: dict  # side -> [[min, max] leverage per class]
    hl_prior: list | None  # side -> per class: bucket weights, or None (free class); None = no prior
    free_groups: list[list[float]] | None  # buckets tied together inside a free class

    @classmethod
    def load(cls, name: str = "v1", hl_prior: bool = True, **override) -> TrainConfig:
        """A bundled model's settings by name, or a train.json by path (its prior file next to it)."""
        p = Path(name)
        if p.suffix == ".json" and p.exists():
            base, raw = p.parent, json.loads(p.read_text())
        else:
            base = resources.files("liquidus") / "models" / name
            raw = json.loads((base / "train.json").read_text())
        raw.update({k: v for k, v in override.items() if v is not None})
        prior = None
        if hl_prior and raw.get("hl_prior"):
            p = json.loads((base / raw["hl_prior"]).read_text())
            prior = {"L": p["long"], "S": p["short"]}
        return cls(
            model=raw.get("model", "v1"), fit_coins=list(raw["fit_coins"]), fit_end=ts(raw["fit_end"]),
            target=raw.get("target", "coinalyze"), warm_days=int(raw.get("warm_days", 180)),
            min_events=int(raw.get("min_events", 400)), rel=float(raw.get("rel", 0.01)), bands=raw["bands"],
            hl_prior=prior, free_groups=[[float(x) for x in g] for g in raw["free_groups"]] if prior else None,
        )  # fmt: skip


# --------------------------------------------------------------------------- data
def train_start(symbol: str) -> int:
    """First full UTC day after both the first open-interest value and the last hole in the candles.

    The opening flow needs open interest, and a simulation must not run across a candle hole."""
    oi = store.load("binance", symbol, "oi", "5min")
    if not len(oi):
        raise RuntimeError(f"{symbol}: no 5-minute open interest")
    first = max(int(oi["t"].iloc[0]), dataset.first_continuous(symbol))
    return (first // 86400 + 1) * 86400


def hourly_target(symbol: str, t: np.ndarray, source: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three-venue hourly liquidations at hours t: (long, short, covered)."""
    if source == "chd":
        return chd.target(symbol, t)
    if source != "coinalyze":
        raise ValueError(source)
    parts = [(f"{symbol}_PERP.A", 1.0)] + list(venues.symbols(symbol).values())
    tot: dict[int, list[float]] = {}
    starts = []
    for vs, f in parts:
        h = store.load("coinalyze", vs, "liq", "1hour")
        if not len(h):
            continue
        d = store.load("coinalyze", vs, "liq", "daily")
        first = int(h["t"].iloc[0])
        if not (len(d) and abs(first // 86400 - int(d["t"].iloc[0]) // 86400) <= 2):
            starts.append(first)  # retention limit: earlier hours are outside coverage
        for tt, a, b in zip(
            h["t"].to_numpy(), h["liq_long"].to_numpy(float), h["liq_short"].to_numpy(float), strict=True
        ):
            x = tot.setdefault(int(tt), [0.0, 0.0])
            x[0] += a * f
            x[1] += b * f
    if not tot:
        return np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t), bool)
    st, en = (max(starts) if starts else 0), max(tot)
    L = np.array([tot.get(int(x), (0.0, 0.0))[0] for x in t])
    S = np.array([tot.get(int(x), (0.0, 0.0))[1] for x in t])
    return L, S, (t >= st) & (t <= en)


def daily_target(symbol: str) -> dict[int, tuple[float, float]]:
    """Three-venue daily liquidations (Coinalyze keeps daily data for years): {UTC day: (long, short)}."""
    tot: dict[int, list[float]] = {}
    for vs, f in [(f"{symbol}_PERP.A", 1.0)] + list(venues.symbols(symbol).values()):
        d = store.load("coinalyze", vs, "liq", "daily")
        for tt, a, b in zip(
            d["t"].to_numpy(), d["liq_long"].to_numpy(float), d["liq_short"].to_numpy(float), strict=True
        ):
            x = tot.setdefault(int(tt) // 86400, [0.0, 0.0])
            x[0] += a * f
            x[1] += b * f
    return {k: (v[0], v[1]) for k, v in tot.items()}


def _cache_key(symbol: str, model, d5) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({k: model.raw[k] for k in ("kernel", "closure", "step_hours")}, sort_keys=True).encode())
    h.update(json.dumps(sorted({c.decay_per_hour for _, c in model.classes})).encode())
    for c in ("t", "low", "high", "close", "oi_start", "oi_end", "liq_long_flow", "liq_short_flow"):
        h.update(np.ascontiguousarray(d5[c].to_numpy()).tobytes())
    return h.hexdigest()[:12]


def basis(symbol: str, model_name: str = "v1", target: str = "coinalyze", log=print) -> dict:
    """Hourly swept mass per (lifetime, bucket) with unit weights, plus targets and volume. Cached on disk."""
    model = load_model(model_name)
    df = dataset.hourly(symbol, liquidations="coinalyze")
    h = df[df["t"] >= train_start(symbol)].reset_index(drop=True)
    d5 = dataset.fivemin(h, symbol)
    if len(d5) != 12 * len(h):
        raise RuntimeError(f"{symbol}: 5-minute table does not match the hours")
    key = _cache_key(symbol, model, d5)
    path = store.root() / "train" / f"{symbol}-{key}.npz"
    t = h["t"].to_numpy()
    if path.exists():
        z = dict(np.load(path))
    else:
        t0 = time.time()
        ker = model.kernel_for(symbol)
        hl = d5["low"].to_numpy(float).reshape(-1, 12).min(1)
        hh = d5["high"].to_numpy(float).reshape(-1, 12).max(1)
        grid = Grid.for_data(hl, hh, pad=ker.max_finite_delta + 0.05)
        z = {"t": t, "vol": h["volume"].to_numpy(float), "sim_start": np.array(int(t[0]))}
        for decay in sorted({c.decay_per_hour for _, c in model.classes}):
            r = simulate(d5, grid, ker, decay, step_hours=model.step_hours)
            z[f"L_{decay!r}"] = r.XL.reshape(len(t), 12, -1).sum(1).astype(np.float32)
            z[f"S_{decay!r}"] = r.XS.reshape(len(t), 12, -1).sum(1).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **z)
        log(f"  {symbol}: simulated {len(t)} hours in {time.time() - t0:.0f} s")
    yL, yS, has = hourly_target(symbol, t, target)
    z.update(yL=yL, yS=yS, has=has, daily=daily_target(symbol))
    return z


def side_matrix(z: dict, model, side: str, cfg: TrainConfig) -> np.ndarray:
    """(hours, classes x K) basis of one side, zero outside each class's leverage band."""
    lev = np.asarray(model.raw["kernel"]["leverages"], float)
    blocks = []
    for (s, c), (lo, hi) in zip([x for x in model.classes if x[0] == side], cfg.bands[side], strict=True):
        blocks.append(z[f"{s}_{c.decay_per_hour!r}"].astype(np.float64) * ((lev >= lo) & (lev <= hi)))
    return np.hstack(blocks)


# --------------------------------------------------------------------------- fitting
def fit_blocks(symbol: str, z: dict, X: np.ndarray, side: str, cfg: TrainConfig):
    """(hourly rows, daily rows) before cfg.fit_end, each (X, B, y), unweighted."""
    t, has = z["t"], np.asarray(z["has"], bool)
    y, vol = z[f"y{side}"], z["vol"]
    day = t // 86400
    end_day = cfg.fit_end // 86400
    uniq, inv, cnt = np.unique(day, return_inverse=True, return_counts=True)
    hcnt = np.bincount(inv, weights=has.astype(float))
    hourly_day = (cnt == 24) & (hcnt == 24) & (uniq < end_day)
    hm = hourly_day[inv]
    hourly = (X[hm], np.c_[np.ones(hm.sum()), vol[hm]], y[hm])
    dmap = {k: v["LS".index(side)] for k, v in z["daily"].items()}
    warm = int(z["sim_start"]) // 86400 + cfg.warm_days
    sel = [i for i, u in enumerate(uniq) if cnt[i] == 24 and not hourly_day[i] and warm <= u < end_day
           and int(u) in dmap and np.isfinite(dmap[int(u)])]  # fmt: skip
    Xday = np.zeros((len(uniq), X.shape[1]))
    np.add.at(Xday, inv, X)
    vday = np.bincount(inv, weights=vol)
    daily = (Xday[sel], np.c_[np.full(len(sel), 24.0), vday[sel]], np.array([dmap[int(uniq[i])] for i in sel], float))
    return hourly, daily


def null_dev(y: np.ndarray) -> float:
    return poisson_deviance(y, np.full_like(y, y.mean()))


def weighted(blocks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [(X, B, y) for X, B, y in blocks if len(y) and y.sum() > 0]
    w0 = 1.0 / len(parts)
    Xs, Bs, ys = [], [], []
    for X, B, y in parts:
        w = w0 / null_dev(y)
        Xs.append(w * X)
        Bs.append(w * B)
        ys.append(w * y)
    return np.vstack(Xs), np.vstack(Bs), np.concatenate(ys)


def support(all_blocks, cfg: TrainConfig) -> np.ndarray:
    """Columns the data can determine: clearly non-zero in at least cfg.min_events rows."""
    cnt = 0
    for blocks in all_blocks:
        for X, _, y in blocks:
            if len(y):
                pk = X.max(0)
                cnt = cnt + (X > cfg.rel * np.where(pk > 0, pk, np.inf)).sum(0)
    return cnt >= cfg.min_events


def _poisson_ws(Z: np.ndarray, y: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """min Poisson deviance over c >= 0 from the warm start x0 (scaled like fit_nonneg)."""
    col_all = Z.mean(0)
    keep = col_all > 1e-8 * max(float(col_all.max()), EPS)
    Zs, col = Z[:, keep] / col_all[keep], col_all[keep]
    my = max(float(np.mean(y)), EPS)
    ys = y / my

    def f(c):
        lam = np.maximum(Zs @ c, EPS)
        return float(np.sum(lam - ys * np.log(lam)))

    def g(c):
        lam = np.maximum(Zs @ c, EPS)
        return Zs.T @ (1.0 - ys / lam)

    opts = {"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10}
    bounds = [(0.0, None)] * int(keep.sum())
    c0 = np.maximum(x0[keep], 0) * col / my
    if not np.any(c0 > 0):
        c0 = np.full(keep.sum(), 1.0 / keep.sum())
    r = minimize(f, c0 + 1e-12, jac=g, method="L-BFGS-B", bounds=bounds, options=opts)
    if r.nit == 0:  # the first line search can fail and leave the start unchanged: retry from a blended start
        c1 = 0.5 * c0 + 0.5 * float(np.mean(c0[c0 > 0])) if np.any(c0 > 0) else np.full(keep.sum(), 1.0 / keep.sum())
        r1 = minimize(f, c1, jac=g, method="L-BFGS-B", bounds=bounds, options={**opts, "maxls": 50})
        if r1.fun < r.fun:
            r = r1
    out = np.zeros(Z.shape[1])
    out[keep] = r.x / col * my
    return out


def _scale_base(g, B, y):
    c, _ = fit_nonneg(np.c_[g, B], y)
    return c[0], c[1:]


def fit_pool(coins, R, BL, cfg: TrainConfig, log=print):
    """Shared weights c and per-coin (scale, baseline), alternating; the scales' geometric mean is 1."""
    t0 = time.time()
    sup = support([BL[k] for k in coins], cfg)
    c = np.ones(R[coins[0]][0].shape[1]) * sup
    sb = {k: _scale_base(R[k][0] @ c, R[k][1], R[k][2]) for k in coins}
    prev = np.inf
    for it in range(50):  # noqa: B007 (reported after the loop)
        nb = 2 * len(coins)
        Zs, ys = [], []
        for j, k in enumerate(coins):
            X, B, y = R[k]
            Bk = np.zeros((len(y), nb))
            Bk[:, 2 * j : 2 * j + 2] = B
            Zs.append(np.c_[max(sb[k][0], 1e-12) * X * sup, Bk])
            ys.append(y)
        x0 = np.concatenate([c] + [np.asarray(sb[k][1], float) for k in coins])
        c = _poisson_ws(np.vstack(Zs), np.concatenate(ys), x0)[: len(c)]
        sb = {k: _scale_base(R[k][0] @ c, R[k][1], R[k][2]) for k in coins}
        gm = float(np.exp(np.mean([np.log(max(sb[k][0], 1e-12)) for k in coins])))
        c = c * gm
        sb = {k: (sb[k][0] / gm, sb[k][1]) for k in coins}
        tot = sum(poisson_deviance(R[k][2], sb[k][0] * (R[k][0] @ c) + R[k][1] @ sb[k][1]) for k in coins)
        if abs(prev - tot) / max(tot, 1e-12) < 1e-6:
            break
        prev = tot
    log(f"    {it + 1} rounds, {time.time() - t0:.0f} s, deviance {tot:.4f}")
    return c, sb


def reduction(model, side: str, cfg: TrainConfig) -> np.ndarray:
    """Matrix G (classes x K, free parameters): bucket weights = G @ parameters.

    Prior class: one parameter times the Hyperliquid mix. Free class: one parameter per bucket group (or per
    bucket without a prior), only inside the class's band."""
    lev = np.asarray(model.raw["kernel"]["leverages"], float)
    K = len(lev)
    classes = [c for s, c in model.classes if s == side]
    cols = []
    for j, (lo, hi) in enumerate(cfg.bands[side]):
        band = (lev >= lo) & (lev <= hi)
        w = cfg.hl_prior[side][j] if cfg.hl_prior else None
        if w is not None:
            v = np.zeros(len(classes) * K)
            v[j * K : (j + 1) * K] = np.asarray(w, float) * band
            cols.append(v)
            continue
        groups = cfg.free_groups if cfg.hl_prior else [[x] for x in lev]
        for g in groups:
            v = np.zeros(len(classes) * K)
            for x in g:
                i = np.flatnonzero(np.isclose(lev, x) & band)
                v[j * K + i] = 1.0
            if v.any():
                cols.append(v)
    return np.column_stack(cols)


def _basis_job(args):
    symbol, model, target = args
    basis(symbol, model, target, log=lambda *_: None)
    return symbol


def prepare(cfg: TrainConfig, jobs: int = 1, log=print) -> None:
    """Simulate (and cache) the basis of every fit coin, `jobs` coins at a time."""
    if jobs <= 1:
        return
    from multiprocessing import Pool

    with Pool(jobs) as pool:
        for sym in pool.imap_unordered(_basis_job, [(k, cfg.model, cfg.target) for k in cfg.fit_coins]):
            log(f"  {sym}: basis ready")


def train(cfg: TrainConfig, log=print) -> dict:
    """Fit both sides. Returns {"coef": {side: (classes, K) array}, "scales": ..., "coins": ...}."""
    model = load_model(cfg.model)
    Z = {}
    for k in cfg.fit_coins:
        Z[k] = basis(k, cfg.model, cfg.target, log=log)
    out = {"coef": {}, "scales": {}, "coins": {}}
    for side in "LS":
        G = reduction(model, side, cfg)
        BL = {}
        for k in cfg.fit_coins:
            X = side_matrix(Z[k], model, side, cfg) @ G
            BL[k] = fit_blocks(k, Z[k], X, side, cfg)
        coins = [k for k in cfg.fit_coins if sum(len(b[2]) for b in BL[k]) > 30 and sum(b[2].sum() for b in BL[k]) > 0]
        R = {k: weighted(BL[k]) for k in coins}
        log(f"  side {side}: {G.shape[1]} parameters, {len(coins)} coins, "
            f"{sum(len(R[k][2]) for k in coins)} rows")  # fmt: skip
        p, sb = fit_pool(coins, R, BL, cfg, log=log)
        n_cls = len(cfg.bands[side])
        out["coef"][side] = (G @ p).reshape(n_cls, -1)
        out["scales"][side] = {k: [float(sb[k][0]), *map(float, sb[k][1])] for k in coins}
        out["coins"][side] = coins
    return out


def to_model(result: dict, cfg: TrainConfig, name: str, description: str) -> dict:
    """A model file: the template model with the fitted weights."""
    raw = json.loads(json.dumps(load_model(cfg.model).raw))
    raw["name"] = name
    raw["description"] = description
    raw["fit_end_utc"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(cfg.fit_end))
    raw["fit_coins"] = list(cfg.fit_coins)
    for side, key in (("L", "long"), ("S", "short")):
        for j, cls in enumerate(raw[key]):
            cls["coef"] = [float(x) for x in result["coef"][side][j]]
    return raw


def save_model(raw: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, indent=1))
    return path
