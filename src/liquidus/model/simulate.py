# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Liquidation-density simulation.

For every step t (a 5-minute bar), in this order:

1. SWEEP:  long mass at x >= ln(low_t) and short mass at x <= ln(high_t) is liquidated. Bins are not
           split: a bin whose centre is reached is swept entirely. Only the state at the end of t-1 is used.
2. DECAY:  remaining mass x (1 - h) (voluntary closes), times the closure multiplier of the side.
3. DEPOSIT: new positions A_t are spread uniformly over the bar's range [ln(low_t), ln(high_t)] and
           shifted by the liquidation distance of each leverage sub-point. Mass deposited at t can be
           swept at t+1 at the earliest.

Each leverage bucket is simulated as its own state with the full opening flow A_t. The model is linear
in the bucket weights θ, so the predicted liquidations are  Λ_t = Σ_k θ_k X_{t,k}.

Decay is applied lazily: the grid stores ρ / s with s = Π(1 - h)·c_t, so a step only costs the bins it
touches. When s gets very small the grid is rescaled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
import pandas as pd

from .closure import closure_factors, fomo_multiplier, step_decay
from .grid import Grid
from .kernel import Kernel

# ---------------------------------------------------------------- numba kernels


@nb.njit(cache=True, inline="always")
def _clamp(j, n):
    return 0 if j < 0 else (n - 1 if j >= n else j)


@nb.njit(cache=True)
def _deposit(row, a, b, mass, x0, dx):
    """Spread `mass` uniformly over [a, b] (ln price). Returns (lowest bin, highest bin)."""
    n = row.shape[0]
    ia = (a - x0) / dx
    ib = (b - x0) / dx
    j0 = int(np.floor(ia))
    j1 = int(np.floor(ib))
    if ib - ia < 1e-9:
        j = _clamp(j0, n)
        row[j] += mass
        return j, j
    w = mass / (ib - ia)
    for j in range(j0, j1 + 1):
        lo = max(ia, j)
        hi = min(ib, j + 1.0)
        if hi > lo:
            row[_clamp(j, n)] += w * (hi - lo)
    return _clamp(j0, n), _clamp(j1, n)


@nb.njit(cache=True)
def _deposit_bucket(row, a, b, deltas, weights, mass, sign, x0, dx):
    """Deposit one leverage bucket: entry range [a, b], each sub-point m shifted by sign * delta_m with
    weight w_m (sign = -1 long, +1 short). Returns (lowest bin, highest bin, mass that is never
    liquidated because delta = inf)."""
    lo = row.shape[0]
    hi = -1
    parked = 0.0
    for m in range(deltas.shape[0]):
        w = weights[m]
        if w == 0.0:
            continue
        d = deltas[m]
        if np.isinf(d):
            parked += mass * w
            continue
        lo_m, hi_m = _deposit(row, a + sign * d, b + sign * d, mass * w, x0, dx)
        lo = min(lo, lo_m)
        hi = max(hi, hi_m)
    return lo, hi, parked


@nb.njit(cache=True)
def _sweep_long(row, x, x0, dx, top):
    """Sweep long mass in bins whose centre is >= x. `top` is the highest bin that can hold mass.
    Returns (swept mass, new top)."""
    n = row.shape[0]
    start = int(np.ceil((x - x0) / dx - 0.5))
    if start < 0:
        start = 0
    total = 0.0
    for j in range(start, min(top, n - 1) + 1):
        total += row[j]
        row[j] = 0.0
    return total, min(top, start - 1)


@nb.njit(cache=True)
def _sweep_short(row, x, x0, dx, bot):
    """Sweep short mass in bins whose centre is <= x. Returns (swept mass, new bottom)."""
    n = row.shape[0]
    end = int(np.floor((x - x0) / dx - 0.5))
    if end > n - 1:
        end = n - 1
    total = 0.0
    for j in range(max(bot, 0), end + 1):
        total += row[j]
        row[j] = 0.0
    return total, max(bot, end + 1)


@nb.njit(cache=True)
def _run(lnL, lnH, A_L, A_S, init_L, init_S, dL, dS, wts, h, x0, dx, n,
         theta_L, theta_S, rec_row, n_rec, rec_bin, record,
         st_rhoL, st_rhoS, st_park, st_topL, st_botS, st_totL, st_totS, st_sL, use_state, clL, clS, st_sS):  # fmt: skip
    T = lnL.shape[0]
    K = dL.shape[0]
    if use_state:  # continue from a saved state (see SimState)
        rhoL = st_rhoL.copy()
        rhoS = st_rhoS.copy()
        park = st_park.copy()
        topL = st_topL.copy()
        botS = st_botS.copy()
        totL = st_totL.copy()
        totS = st_totS.copy()
        sL = st_sL
        sS = st_sS
    else:
        rhoL = np.zeros((K, n))
        rhoS = np.zeros((K, n))
        park = np.zeros(K)  # 1x long mass: never liquidated (true scale)
        topL = np.full(K, -1, np.int64)
        botS = np.full(K, n, np.int64)
        totL = np.zeros(K)  # total mass per bucket (true scale)
        totS = np.zeros(K)
        sL = 1.0  # lazy scales: ρ_L = sL·ρ̃_L, ρ_S = sS·ρ̃_S
        sS = 1.0

    XL = np.zeros((T, K))
    XS = np.zeros((T, K))
    mL = np.zeros((T, K))
    mS = np.zeros((T, K))
    nb_rec = (n + rec_bin - 1) // rec_bin
    recL = np.zeros((n_rec, nb_rec), np.float32)
    recS = np.zeros((n_rec, nb_rec), np.float32)

    if not use_state:  # initial book: one bar's worth of open interest at the first bar's range
        for k in range(K):
            lo, hi, pk = _deposit_bucket(rhoL[k], lnL[0], lnH[0], dL[k], wts[k], init_L, -1.0, x0, dx)
            park[k] += pk
            topL[k] = max(topL[k], hi)
            totL[k] += init_L
            lo, hi, pk = _deposit_bucket(rhoS[k], lnL[0], lnH[0], dS[k], wts[k], init_S, 1.0, x0, dx)
            botS[k] = min(botS[k], lo)
            totS[k] += init_S

    keep = 1.0 - h
    for t in range(T):
        for k in range(K):
            # 1. sweep
            if topL[k] >= 0:
                v, topL[k] = _sweep_long(rhoL[k], lnL[t], x0, dx, topL[k])
                v *= sL
                XL[t, k] = v
                totL[k] -= v
            if botS[k] < n:
                v, botS[k] = _sweep_short(rhoS[k], lnH[t], x0, dx, botS[k])
                v *= sS
                XS[t, k] = v
                totS[k] -= v
            # 2. decay (the grid itself decays through the lazy scale below)
            park[k] *= keep * clL[t]
            totL[k] *= keep * clL[t]
            totS[k] *= keep * clS[t]
        sL *= keep * clL[t]
        sS *= keep * clS[t]
        if sL < 1e-150:
            for k in range(K):
                for j in range(n):
                    rhoL[k, j] *= sL
            sL = 1.0
        if sS < 1e-150:
            for k in range(K):
                for j in range(n):
                    rhoS[k, j] *= sS
            sS = 1.0
        # 3. deposit
        for k in range(K):
            if A_L[t] > 0.0:
                lo, hi, pk = _deposit_bucket(rhoL[k], lnL[t], lnH[t], dL[k], wts[k], A_L[t] / sL, -1.0, x0, dx)
                park[k] += pk * sL
                topL[k] = max(topL[k], hi)
                totL[k] += A_L[t]
            if A_S[t] > 0.0:
                lo, hi, pk = _deposit_bucket(rhoS[k], lnL[t], lnH[t], dS[k], wts[k], A_S[t] / sS, 1.0, x0, dx)
                botS[k] = min(botS[k], lo)
                totS[k] += A_S[t]
            mL[t, k] = totL[k]
            mS[t, k] = totS[k]

        if record and rec_row[t] >= 0:
            r = rec_row[t]
            for k in range(K):
                wl = theta_L[k] * sL
                ws = theta_S[k] * sS
                if wl != 0.0:
                    for j in range(n):
                        recL[r, j // rec_bin] += wl * rhoL[k, j]
                if ws != 0.0:
                    for j in range(n):
                        recS[r, j // rec_bin] += ws * rhoS[k, j]
    return XL, XS, mL, mS, recL, recS, rhoL * sL, rhoS * sS, park, (rhoL, rhoS, park, topL, botS, totL, totS, sL, sS)


# ---------------------------------------------------------------- Python interface


@dataclass
class SimState:
    """Full simulation state after a step. Continuing from it gives exactly the same result as running
    from the start with the same inputs. ρ = s·ρ̃ (lazy decay scale, one per side)."""

    rhoL: np.ndarray  # (K, n) ρ̃
    rhoS: np.ndarray
    park: np.ndarray  # (K,)
    topL: np.ndarray  # (K,) int
    botS: np.ndarray
    totL: np.ndarray
    totS: np.ndarray
    s: float  # long scale
    sS: float | None = None  # short scale; None means equal to s

    def arrays(self, prefix: str) -> dict:
        return {f"{prefix}{k}": np.asarray(v) for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_arrays(cls, z, prefix: str) -> SimState:
        f = {k: z[f"{prefix}{k}"] for k in cls.__dataclass_fields__ if f"{prefix}{k}" in z}
        f["s"] = float(f["s"])
        if "sS" in f:
            f["sS"] = float(f["sS"])
        return cls(**f)


@dataclass
class SimResult:
    t: np.ndarray  # step times (UNIX seconds)
    XL: np.ndarray  # (T, K) swept long mass per bucket
    XS: np.ndarray  # (T, K)
    mass_L: np.ndarray  # (T, K) total long mass per bucket at step end
    mass_S: np.ndarray
    A_L: np.ndarray  # (T,) opening flow
    A_S: np.ndarray
    rec_L: np.ndarray | None = None  # (T / rec_every, n / rec_bin) θ-weighted long density
    rec_S: np.ndarray | None = None
    rec_every: int = 1
    rec_bin: int = 1
    final_L: np.ndarray | None = None  # (K, n) long density per bucket after the last step
    final_S: np.ndarray | None = None
    final_park: np.ndarray | None = None  # (K,) 1x long mass
    state: SimState | None = None  # state after the last step (to continue)

    def predicted(self, theta_L: np.ndarray, theta_S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predicted liquidations per step (long, short)."""
        return self.XL @ theta_L, self.XS @ theta_S

    def total_mass(self, theta_L: np.ndarray, theta_S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Total modelled long / short mass per step (for comparison with open interest)."""
        return self.mass_L @ theta_L, self.mass_S @ theta_S


def flows(df: pd.DataFrame, h: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Opening flow A_t = max(0, dOI_t + h_t * OI_{t-1} + liquidations_t) per side (h per step)."""
    oi0 = df["oi_start"].ffill().bfill().to_numpy()
    oi1 = df["oi_end"].ffill().bfill().to_numpy()
    d_oi = oi1 - oi0
    a_l = np.maximum(0.0, d_oi + h * oi0 + df["liq_long_flow"].to_numpy())
    a_s = np.maximum(0.0, d_oi + h * oi0 + df["liq_short_flow"].to_numpy())
    return a_l, a_s


def simulate(
    df: pd.DataFrame,
    grid: Grid,
    kernel: Kernel,
    h: float,
    theta_L: np.ndarray | None = None,
    theta_S: np.ndarray | None = None,
    rec_every: int = 1,
    rec_bin: int = 1,
    step_hours: float = 1.0,
    rec_offset: int = 0,
    rec_start: int = 0,
    state: SimState | None = None,
    rec_steps: np.ndarray | None = None,
) -> SimResult:
    """Simulate one lifetime class.

    df: one row per step (columns t, low, high, close, oi_start, oi_end, liq_long_flow, liq_short_flow).
    h: HOURLY decay rate of the class; step_hours: step length in hours (5 minutes = 1/12).
    theta_L / theta_S: bucket weights; if given, the weighted density is recorded every `rec_every`
    steps starting at `rec_offset` (e.g. rec_every=12, rec_offset=11 records the state at the end of each
    hour, which is what is known at the start of the next one; no look-ahead).
    state: the `.state` of an earlier result to continue from (no initial deposit).
    rec_steps: explicit sorted step indices to record (overrides rec_every / rec_offset / rec_start).
    """
    if not 0.0 <= h < 1.0:
        raise ValueError("h must be in [0, 1)")
    h = step_decay(h, step_hours)
    lnL = np.log(df["low"].to_numpy(float))
    lnH = np.log(df["high"].to_numpy(float))
    pad = kernel.max_finite_delta
    if lnL.min() - pad < grid.x0 or lnH.max() + pad > grid.x0 + grid.n * grid.dx:
        raise ValueError("grid does not cover the kernel's liquidation distances (increase pad)")
    mt = fomo_multiplier(df, kernel.closure)
    a_l, a_s = flows(df, h * mt)
    oi0 = float(df["oi_start"].dropna().iloc[0]) if df["oi_start"].notna().any() else 0.0
    record = theta_L is not None and theta_S is not None
    tl = np.asarray(theta_L if record else np.zeros(kernel.k), float)
    ts = np.asarray(theta_S if record else np.zeros(kernel.k), float)
    K = kernel.k
    T = len(df)
    if rec_steps is None:
        first = rec_offset
        if rec_start > rec_offset:
            first = rec_offset + ((rec_start - rec_offset + rec_every - 1) // rec_every) * rec_every
        rec_steps = np.arange(first, T, rec_every) if T > first else np.zeros(0, np.int64)
    rec_steps = np.asarray(rec_steps, np.int64)
    rec_row = np.full(T, -1, np.int64)
    if record:
        rec_row[rec_steps] = np.arange(len(rec_steps))
    n_rec = len(rec_steps) if record else 0
    if state is None:
        st = (np.zeros((K, grid.n)), np.zeros((K, grid.n)), np.zeros(K), np.full(K, -1, np.int64),
              np.full(K, grid.n, np.int64), np.zeros(K), np.zeros(K), 1.0, False)  # fmt: skip
        sS0 = 1.0
    else:
        st = (state.rhoL, state.rhoS, state.park, state.topL.astype(np.int64), state.botS.astype(np.int64),
              state.totL, state.totS, float(state.s), True)  # fmt: skip
        sS0 = float(state.s) if state.sS is None else float(state.sS)
    if kernel.closure is not None:
        clL, clS = closure_factors(df, h, kernel.closure, step_hours)
    else:
        clL = clS = np.ones(len(df))
    if not np.isscalar(mt):  # varying decay: (1 - h·m_t) = (1 - h) · factor
        fac = (1.0 - h * mt) / (1.0 - h)
        clL = clL * fac
        clS = clS * fac
    XL, XS, mL, mS, rL, rS, fL, fS, fpark, so = _run(
        lnL, lnH, a_l, a_s, oi0, oi0, kernel.delta_long, kernel.delta_short, kernel.sub_weights, h,
        grid.x0, grid.dx, grid.n, tl, ts, rec_row, n_rec, rec_bin, record,
        *st, np.ascontiguousarray(clL, float), np.ascontiguousarray(clS, float), sS0,
    )  # fmt: skip
    return SimResult(
        t=df["t"].to_numpy(), XL=XL, XS=XS, mass_L=mL, mass_S=mS, A_L=a_l, A_S=a_s,
        rec_L=rL if record else None, rec_S=rS if record else None, rec_every=rec_every, rec_bin=rec_bin,
        final_L=fL, final_S=fS, final_park=fpark,
        state=SimState(*[np.array(x) if not np.isscalar(x) else float(x) for x in so]),
    )  # fmt: skip
