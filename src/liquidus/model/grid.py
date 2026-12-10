# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Log-price grid: x = ln(price) with a fixed step dx. Bin j covers [x0 + j*dx, x0 + (j+1)*dx)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    x0: float  # lower edge of the first bin (ln price)
    dx: float  # bin width in ln units (0.0005 is about 0.05 %)
    n: int  # number of bins

    @property
    def edges(self) -> np.ndarray:
        return self.x0 + self.dx * np.arange(self.n + 1)

    @property
    def centers(self) -> np.ndarray:
        return self.x0 + self.dx * (np.arange(self.n) + 0.5)

    @property
    def prices(self) -> np.ndarray:
        return np.exp(self.centers)

    def index(self, x: float) -> int:
        return int(np.floor((x - self.x0) / self.dx))

    @classmethod
    def for_data(cls, low: np.ndarray, high: np.ndarray, pad: float, dx: float = 5e-4) -> Grid:
        """Grid covering the data's price range, widened by `pad` (ln units) on both sides.

        `pad` must exceed the kernel's largest finite liquidation distance.
        """
        lo = float(np.log(np.min(low))) - pad
        hi = float(np.log(np.max(high))) + pad
        x0 = np.floor(lo / dx) * dx
        n = int(np.ceil((hi - x0) / dx))
        return cls(x0=x0, dx=dx, n=n)
