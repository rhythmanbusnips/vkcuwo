# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Training: parameter structure (Hyperliquid prior / free classes) and recovery of known weights."""

import numpy as np

from liquidus import train as T
from liquidus.model.spec import load_model


def test_v1_config_loads_and_matches_model():
    cfg = T.TrainConfig.load("v1")
    m = load_model("v1")
    assert cfg.fit_coins == m.raw["fit_coins"]
    for side, key in (("L", "long"), ("S", "short")):
        assert len(cfg.bands[side]) == len(m.raw[key]) == len(cfg.hl_prior[side])


def test_reduction_with_and_without_prior():
    m = load_model("v1")
    lev = np.asarray(m.raw["kernel"]["leverages"], float)
    cfg = T.TrainConfig.load("v1")
    for side, key in (("L", "long"), ("S", "short")):
        G = T.reduction(m, side, cfg)
        # short and mid classes: one parameter each; long class: one per non-empty bucket group in its band
        lo, hi = cfg.bands[side][2]
        groups = [g for g in cfg.free_groups if any(lo <= x <= hi for x in g)]
        assert G.shape == (3 * len(lev), 2 + len(groups))
        # v1's weights are reachable: they lie in the column space of G
        coef = np.concatenate([c["coef"] for c in m.raw[key]])
        p, *_ = np.linalg.lstsq(G, coef, rcond=None)
        np.testing.assert_allclose(G @ p, coef, rtol=1e-6, atol=1e-12)
    free = T.TrainConfig.load("v1", hl_prior=False)
    G = T.reduction(m, "L", free)
    assert G.shape[1] == sum(((lev >= lo) & (lev <= hi)).sum() for lo, hi in free.bands["L"])


def test_fit_pool_recovers_shared_weights():
    rng = np.random.default_rng(3)
    cfg = T.TrainConfig.load("v1")
    cfg.min_events = 10
    true = np.array([0.5, 2.0, 1.0])
    R, BL = {}, {}
    for j, k in enumerate(["A", "B", "C"]):
        n = 3000
        X = rng.gamma(0.5, 1.0, (n, 3)) * np.array([1.0, 0.3, 0.8])
        B = np.c_[np.ones(n), rng.gamma(2.0, 1.0, n)]
        scale = [1.0, 2.0, 0.5][j]
        y = rng.poisson(scale * X @ true + B @ np.array([0.2, 0.1])).astype(float)
        BL[k] = [(X, B, y)]
        R[k] = T.weighted(BL[k])
    c, sb = T.fit_pool(["A", "B", "C"], R, BL, cfg, log=lambda *_: None)
    # weights are identified up to the common scale (geometric mean of the coin scales is 1)
    np.testing.assert_allclose(c / c.sum(), true / true.sum(), atol=0.03)
    ratio = sb["B"][0] / sb["A"][0]
    assert abs(ratio - 2.0) < 0.15
