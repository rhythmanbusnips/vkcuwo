"""Position closing: how the simulated order book shrinks over time.

Every lifetime class decays at its own constant rate h (voluntary closes). On top of that, two effects
are driven by open interest (OI) and price, using only past data:

FOMO renewal multiplier
    m_t = max(M - (M - m0) * exp(-k * v_t), 0.05), where v_t is the realised volatility of the last
    288 steps (one day of 5-minute bars) divided by that of the last 30 days, both lagged by one step.
    In volatile periods positions are both opened and closed faster: decay becomes h * m_t and the
    opening flow uses the same multiplier.

Global closure
    For each full hour, the net flow of a side is
        a = sum over the hour of (dOI + liquidations of the side + OI * m_t * sum_i(share_i * h_i)).
    If a < 0, open interest fell by more than liquidations and normal decay explain, so the book of that
    side is scaled by (1 - min(-a / OI, cap)) at the last step of the hour. Every lifetime class of the
    side is scaled by the same fraction. The cut happens at the end of the hour, so it only affects
    later hours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STEPS_PER_DAY = 288  # 5-minute steps


@dataclass(frozen=True)
class SideClosure:
    lifetimes_h: tuple[float, ...]  # lifetime τ (hours) of each class on this side
    stock_share: tuple[float, ...]  # reference share of the book held by each class (normalised)


@dataclass(frozen=True)
class Closure:
    long: SideClosure
    short: SideClosure
    fomo: tuple[float, float, float] | None = None  # (M, m0, k)
    cap: float = 0.5  # largest fraction of a side's book closed in one hour

    @classmethod
    def from_dict(cls, d: dict) -> Closure:
        def side(s: dict) -> SideClosure:
            return SideClosure(tuple(float(x) for x in s["lifetimes_h"]), tuple(float(x) for x in s["stock_share"]))

        f = d.get("fomo")
        return cls(
            long=side(d["long"]),
            short=side(d["short"]),
            fomo=(float(f["M"]), float(f["m0"]), float(f["k"])) if f else None,
            cap=float(d.get("cap", 0.5)),
        )


def step_decay(h: float, step_hours: float) -> float:
    """Hourly decay rate h -> decay rate per step of `step_hours` hours."""
    return 1.0 - (1.0 - h) ** step_hours


def fomo_multiplier(df: pd.DataFrame, closure: Closure | None) -> np.ndarray | float:
    """Per-step renewal multiplier m_t (see module docstring); 1.0 without FOMO.

    On a frame shorter than the 30-day window (incremental updates) the multiplier stays 1.
    """
    if closure is None or closure.fomo is None:
        return 1.0
    M, m0, k = closure.fomo
    r = pd.Series(np.log(df["close"].to_numpy(float))).diff()
    long_sd = r.rolling(STEPS_PER_DAY * 30, min_periods=STEPS_PER_DAY * 3).std().shift(1)
    v = (r.rolling(STEPS_PER_DAY, min_periods=72).std().shift(1) / long_sd).to_numpy()
    v = np.where(np.isfinite(v) & (v > 0), v, 1.0)
    m = np.maximum(M - (M - m0) * np.exp(-k * v), 0.05)
    m[~np.isfinite(long_sd.to_numpy())] = 1.0
    return m


def closure_factors(
    df: pd.DataFrame, h_step: float, closure: Closure, step_hours: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step book multipliers (long, short) for the lifetime class with step decay `h_step`.

    The frame must start at a full hour. A side that does not contain this lifetime class gets 1.
    """
    T = len(df)
    out = {"L": np.ones(T), "S": np.ones(T)}
    tau = -step_hours / np.log(1.0 - h_step)
    sph = int(round(1.0 / step_hours))
    n = T // sph
    if n == 0:
        return out["L"], out["S"]
    oi0 = df["oi_start"].ffill().bfill().to_numpy(float)
    oi1 = df["oi_end"].ffill().bfill().to_numpy(float)
    d = oi1 - oi0
    mt = fomo_multiplier(df, closure)
    for side, sc in (("L", closure.long), ("S", closure.short)):
        taus = np.array(sc.lifetimes_h)
        if not any(abs(t - tau) / t < 1e-6 for t in taus):
            continue
        sh = np.array(sc.stock_share)
        sh = sh / sh.sum()
        hk = np.array([step_decay(float(1.0 - np.exp(-1.0 / t)), step_hours) for t in taus])
        liq = df["liq_long_flow" if side == "L" else "liq_short_flow"].to_numpy(float)
        net = d + liq + oi0 * mt * float(np.sum(sh * hk))
        net_h = net[: n * sph].reshape(n, sph).sum(1)
        oi_h = oi0[: n * sph].reshape(n, sph)[:, 0]
        gap = np.maximum(-net_h, 0.0)
        f = np.where(oi_h > 0, np.clip(gap / np.maximum(oi_h, 1e-30), 0.0, closure.cap), 0.0)
        out[side][sph - 1 : n * sph : sph] = 1.0 - f
    return out["L"], out["S"]
