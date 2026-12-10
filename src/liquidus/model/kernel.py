# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Leverage kernel: how new positions are spread over leverage, and where each one is liquidated.

Isolated-margin linear contract (USDT-M), entry price e, leverage l, maintenance margin rate mmr:

    long : p_liq = e (1 - 1/l) / (1 - mmr)   ->  x_liq = x_e - dL(l),  dL = -ln((1 - 1/l) / (1 - mmr))
    short: p_liq = e (1 + 1/l) / (1 + mmr)   ->  x_liq = x_e + dS(l),  dS =  ln((1 + 1/l) / (1 + mmr))

The leverage distribution is a mixture of K buckets. Each bucket k is a bell curve on the ln(l) axis,
centred on ln(l_k) with width `spread`, represented by `n_sub` quadrature points. A bucket centred at
l <= 1 is a point mass; on the long side it is never liquidated (dL = inf).

Sub-points outside [min_leverage, max_leverage] are dropped and the bucket's weight is renormalised over
the remaining points. Clipping them to the boundary instead would pile mass onto a single leverage and
draw an artificial sharp line on the map.

With `entry_sigma` > 0, every sub-point is additionally shifted by entry-price dispersion: a 3-point
Gauss-Hermite rule at -sqrt(3)σ, 0, +sqrt(3)σ with weights 1/6, 2/3, 1/6. This is equivalent to
convolving the deposited density with a Gaussian of width σ (ln units).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .closure import Closure

LEVERAGES = (1, 1.5, 2, 3.5, 6, 10, 17, 30, 50, 85, 125)

_ENTRY_NODES = (-np.sqrt(3.0), 0.0, np.sqrt(3.0))
_ENTRY_WEIGHTS = (1 / 6, 2 / 3, 1 / 6)


@dataclass(frozen=True)
class Kernel:
    leverages: tuple[float, ...] = LEVERAGES  # bucket centres
    mmr: float = 0.004  # maintenance margin rate
    spread: float = 0.3  # bucket width σ in ln(leverage) units
    n_sub: int = 21  # quadrature points per bucket
    min_leverage: float = 1.25  # lower bound for sub-leverages (except the 1x point mass)
    max_leverage: float = 125.0  # exchange maximum
    entry_sigma: float = 0.0  # entry-price dispersion σ (ln units)
    closure: Closure | None = None  # how positions close when open interest falls (see closure.py)

    def __post_init__(self):
        if 1.0 / self.max_leverage <= self.mmr:
            raise ValueError("need 1/max_leverage > mmr, otherwise positions are liquidated on entry")

    @property
    def k(self) -> int:
        return len(self.leverages)

    @property
    def m(self) -> int:
        return 1 if self.spread == 0 else self.n_sub

    def _subs(self) -> tuple[np.ndarray, np.ndarray]:
        """(K, M) sub-leverages and their weights (each row sums to 1, or 0 if the bucket is out of range)."""
        K, M = self.k, self.m
        lev = np.ones((K, M))
        w = np.zeros((K, M))
        z = np.linspace(-2.0, 2.0, M) if M > 1 else np.zeros(1)
        gz = np.exp(-0.5 * z**2)
        gz /= gz.sum()
        for k, c in enumerate(self.leverages):
            if c <= 1 or M == 1:
                lev[k, :] = c
                w[k, 0] = 1.0
                continue
            raw = np.exp(np.log(c) + self.spread * z)
            lev[k] = np.clip(raw, self.min_leverage, self.max_leverage)
            keep = (raw >= self.min_leverage - 1e-9) & (raw <= self.max_leverage + 1e-9)
            # a bucket entirely outside the range (coins with a low maximum leverage) gets weight 0
            w[k] = np.where(keep, gz, 0.0) / gz[keep].sum() if keep.any() else 0.0
        return lev, w

    @property
    def sub_leverages(self) -> np.ndarray:
        return self._subs()[0]

    @property
    def sub_weights(self) -> np.ndarray:
        """(K, M) or, with entry dispersion, (K, 3M) weights matching `delta_long` / `delta_short`."""
        w = self._subs()[1]
        return np.concatenate([w * c for c in _ENTRY_WEIGHTS], axis=1) if self.entry_sigma else w

    def _entry_jitter(self, d: np.ndarray) -> np.ndarray:
        if not self.entry_sigma:
            return d
        return np.concatenate(
            [np.where(np.isfinite(d), np.maximum(d + z * self.entry_sigma, 1e-4), d) for z in _ENTRY_NODES], axis=1
        )

    @property
    def delta_long(self) -> np.ndarray:
        """Liquidation distance below entry (ln units); inf for l <= 1."""
        lv = self.sub_leverages
        with np.errstate(divide="ignore", invalid="ignore"):
            d = -np.log((1 - 1 / lv) / (1 - self.mmr))
        return self._entry_jitter(np.where(lv <= 1, np.inf, d))

    @property
    def delta_short(self) -> np.ndarray:
        """Liquidation distance above entry (ln units)."""
        return self._entry_jitter(np.log((1 + 1 / self.sub_leverages) / (1 + self.mmr)))

    @property
    def max_finite_delta(self) -> float:
        dl = self.delta_long
        return float(max(np.max(dl[np.isfinite(dl)]), np.max(self.delta_short)))

    def for_max_leverage(self, coin_max: float, ref: float = 125.0) -> Kernel:
        """Kernel for a coin whose exchange maximum is `coin_max` instead of `ref`.

        The leverage axis is compressed in log space by s = ln(coin_max) / ln(ref): bucket centres become
        l_k ** s, the width becomes σ·s and the bounds become (min_leverage ** s, coin_max).
        """
        s = float(np.log(coin_max) / np.log(ref))
        return Kernel(
            leverages=tuple(float(np.exp(s * np.log(x))) for x in self.leverages),
            mmr=self.mmr,
            spread=self.spread * s,
            n_sub=self.n_sub,
            min_leverage=float(self.min_leverage**s),
            max_leverage=float(coin_max),
            entry_sigma=self.entry_sigma,
            closure=self.closure,
        )
