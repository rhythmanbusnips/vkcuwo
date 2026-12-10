import numpy as np
import pandas as pd

from liquidus.data.dataset import clean_oi


def test_clean_oi_removes_zero_and_spike_but_keeps_trend():
    t = np.arange(10) * 300
    oi = np.array([100, 101, 0, 103, 104, 120, 105, 106, 107, 108], float)
    s = clean_oi(pd.DataFrame({"t": t, "oi": oi, "oi_value": oi * 10}))
    assert np.isclose(s.iloc[2], 102.0)  # zero interpolated
    assert np.isclose(s.iloc[5], 104.5)  # one-point spike interpolated
    assert s.iloc[-1] == 108.0
