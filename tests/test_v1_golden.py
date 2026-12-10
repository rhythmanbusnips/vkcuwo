# free signals: https://194-242-56-10.sslip.io/m/gh
"""Pins the v1 simulation output.

The golden file was produced by the original research code (the version that was frozen and timestamped
as v1) on the synthetic market in `synthetic.py`. Any change that alters these numbers changes v1 and
belongs to a new model version instead.
"""

from pathlib import Path

import numpy as np
import pytest

from liquidus.model import Grid, simulate
from liquidus.model.spec import load_model

from .synthetic import market

GOLDEN = np.load(Path(__file__).parent / "data" / "v1_golden.npz")
LIFETIMES = ["15m", "30m", "2d", "5d", "6mo"]  # order used by the golden file


@pytest.fixture(scope="module")
def d5():
    return market()


@pytest.mark.parametrize("sym", ["BTCUSDT", "DOGEUSDT"])
def test_v1_matches_golden(d5, sym):
    m = load_model("v1")
    ker = m.kernel_for(sym)
    grid = Grid.for_data(d5["low"].to_numpy(), d5["high"].to_numpy(), pad=ker.max_finite_delta + 0.05)
    x0, dx, n = GOLDEN[f"{sym}_grid"]
    assert (grid.x0, grid.dx, grid.n) == (x0, dx, int(n))
    coef = {(s, c.name): c.coef for s, c in m.classes}
    decay = {c.name: c.decay_per_hour for _, c in m.classes}
    zero = np.zeros(ker.k)
    for j, name in enumerate(LIFETIMES):
        cL, cS = coef.get(("L", name), zero), coef.get(("S", name), zero)
        r = simulate(d5, grid, ker, decay[name], cL, cS, rec_every=12, rec_offset=11, rec_bin=4, step_hours=1 / 12)
        nh = len(d5) // 12
        got = {
            "XL": (r.XL @ cL)[: nh * 12].reshape(nh, 12).sum(1),
            "XS": (r.XS @ cS)[: nh * 12].reshape(nh, 12).sum(1),
            "recL": r.rec_L[::48].astype(np.float64),
            "recS": r.rec_S[::48].astype(np.float64),
        }
        for key, val in got.items():
            np.testing.assert_allclose(val, GOLDEN[f"{sym}_{j}_{key}"], rtol=1e-9, atol=1e-12, err_msg=f"{name} {key}")
