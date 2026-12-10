# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Deterministic synthetic market for tests (5-minute steps, no real data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def market(days: int = 40, seed: int = 7, p0: float = 60000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    T = days * 288
    sub = 5  # 1-minute sub-steps per 5-minute bar
    vol = 0.0009 * np.exp(0.6 * np.sin(np.arange(T * sub) / (288 * sub * 3.0)))  # slow volatility regimes
    path = p0 * np.exp(np.r_[0.0, np.cumsum(rng.standard_t(4, T * sub) * vol / np.sqrt(2.0))])
    seg = np.lib.stride_tricks.sliding_window_view(path, sub + 1)[::sub][:T]
    oi = 1e5 * np.exp(np.cumsum(rng.normal(0, 0.002, T)))
    liq = rng.gamma(0.3, 2.0, (T, 2)) * 5.0
    t = 1_700_000_000 - 1_700_000_000 % 3600 + 300 * np.arange(T)
    return pd.DataFrame(
        {
            "t": t,
            "hour": t - t % 3600,
            "open": seg[:, 0],
            "high": seg.max(1),
            "low": seg.min(1),
            "close": seg[:, -1],
            "volume": rng.gamma(2.0, 50.0, T),
            "oi_start": np.r_[oi[0], oi[:-1]],
            "oi_end": oi,
            "liq_long_flow": liq[:, 0],
            "liq_short_flow": liq[:, 1],
        }
    )
