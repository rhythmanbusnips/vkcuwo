# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np

from liquidus.evaluate import daily_predictions, to_candles
from liquidus.fit import fit_nonneg, pseudo_r2


def test_fit_nonneg_recovers_poisson_rates():
    rng = np.random.default_rng(1)
    Z = np.c_[rng.gamma(2.0, 1.0, 5000), np.ones(5000)]
    y = rng.poisson(Z @ np.array([3.0, 0.5])).astype(float)
    c, _ = fit_nonneg(Z, y)
    assert abs(c[0] - 3.0) < 0.15 and abs(c[1] - 0.5) < 0.2
    assert pseudo_r2(y, Z @ c) > pseudo_r2(y, np.full_like(y, y.mean()))


def test_candles_keep_only_complete_ones():
    t = np.arange(48) * 3600
    ok = np.ones(48, bool)
    ok[5] = False  # first 4-hour candle of hours 4..7 incomplete
    b, y, L = to_candles(t, np.ones(48), {"m": np.ones(48)}, ok, 4 * 3600)
    assert len(b) == 11 and 4 * 3600 not in b and np.all(y == 4)


def test_predictions_use_only_earlier_days():
    t = np.arange(100 * 24) * 3600
    y = np.ones(len(t))
    y[t >= 80 * 86400] = 1000.0  # a later regime must not leak into earlier days
    lam = daily_predictions(t, np.ones(len(t), bool), np.ones((len(t), 1)), y, np.arange(60, 100), None)
    assert np.allclose(lam[t // 86400 == 79], 1.0)
    assert np.isnan(lam[t // 86400 == 10]).all()
