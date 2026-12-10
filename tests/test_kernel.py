# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np

from liquidus.model import Kernel
from liquidus.model.spec import load_model


def test_liquidation_distance_formula():
    k = Kernel(leverages=(10,), spread=0.0, mmr=0.004)
    assert np.isclose(k.delta_long[0, 0], -np.log((1 - 0.1) / (1 - 0.004)))
    assert np.isclose(k.delta_short[0, 0], np.log((1 + 0.1) / (1 + 0.004)))


def test_one_x_long_is_never_liquidated():
    assert np.isinf(Kernel(leverages=(1, 10), spread=0.0).delta_long[0, 0])


def test_weights_sum_to_one():
    k = load_model("v1").kernel
    w = k.sub_weights
    assert np.allclose(w.sum(1), 1.0)


def test_low_max_leverage_compresses_axis():
    m = load_model("v1")
    k = m.kernel.for_max_leverage(20.0)
    assert k.max_leverage == 20.0
    assert np.isclose(max(k.leverages), 20.0)
