# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Poisson fitting helpers shared by calibration and evaluation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-9


def poisson_deviance(y: np.ndarray, lam: np.ndarray, w: np.ndarray | None = None) -> float:
    """Poisson deviance D(y, λ); optional non-negative row weights."""
    lam = np.maximum(lam, EPS)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / lam), 0.0) - (y - lam)
    return float(2.0 * np.sum(term if w is None else w * term))


def pseudo_r2(y: np.ndarray, lam: np.ndarray, w: np.ndarray | None = None) -> float:
    """1 - D(y, λ) / D(y, mean y): the share of Poisson deviance explained relative to a constant."""
    mean = float(np.mean(y)) if w is None else float(np.sum(w * y) / np.sum(w))
    return 1.0 - poisson_deviance(y, lam, w) / poisson_deviance(y, np.full_like(y, mean, dtype=float), w)


def fit_nonneg(Z: np.ndarray, y: np.ndarray, n_starts: int | None = None) -> tuple[np.ndarray, float]:
    """min_c D(y, Zc) subject to c >= 0 (convex). Z: (n, p).

    Columns that are (almost) always zero in this sample get coefficient 0: the data cannot determine
    them and scaling would blow them up. n_starts: None -> p + 1 if p <= 12 else 3 (the problem is
    convex; extra starts are only a numerical safeguard).
    """
    n_all, p_all = Z.shape
    col_all = Z.mean(0)
    keep = col_all > 1e-8 * max(float(col_all.max()), EPS)
    Z = Z[:, keep]
    p = Z.shape[1]
    col = col_all[keep]
    Zs = Z / col
    ys = y / max(float(np.mean(y)), EPS)

    def f(c):
        lam = np.maximum(Zs @ c, EPS)
        return float(np.sum(lam - ys * np.log(lam)))

    def g(c):
        lam = np.maximum(Zs @ c, EPS)
        return Zs.T @ (1.0 - ys / lam)

    starts = [np.full(p, 1.0 / p)] + [np.eye(p)[k] * 0.9 + 0.1 / p for k in range(p)]
    if n_starts is None:
        n_starts = p + 1 if p <= 12 else 3
    best = None
    for c0 in starts[:n_starts]:
        r = minimize(
            f, c0, jac=g, method="L-BFGS-B", bounds=[(0.0, None)] * p,
            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10},
        )  # fmt: skip
        if best is None or r.fun < best[1]:
            best = (r.x, r.fun)
    c = best[0] / col * max(float(np.mean(y)), EPS)
    full = np.zeros(p_all)
    full[keep] = c
    return full, poisson_deviance(y, Z @ c)
