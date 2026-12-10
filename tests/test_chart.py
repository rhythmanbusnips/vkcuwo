# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Chart helpers: explicit record steps, bar blocks, display smoothing, server routes."""

import numpy as np
import pytest

from liquidus.chart import _blocks, soften
from liquidus.model import Grid, simulate
from liquidus.model.spec import load_model

from .synthetic import market


def test_rec_steps_match_regular_recording():
    d5 = market(days=10)
    m = load_model("v1")
    ker = m.kernel_for("BTCUSDT")
    g = Grid.for_data(d5["low"], d5["high"], pad=ker.max_finite_delta + 0.05)
    c = m.long[1]
    a = simulate(d5, g, ker, c.decay_per_hour, c.coef, c.coef, rec_every=12, rec_offset=11, rec_bin=2,
                 step_hours=m.step_hours)  # fmt: skip
    steps = np.arange(11, len(d5), 12)
    b = simulate(d5, g, ker, c.decay_per_hour, c.coef, c.coef, rec_bin=2, step_hours=m.step_hours, rec_steps=steps)
    np.testing.assert_array_equal(a.rec_L, b.rec_L)
    np.testing.assert_array_equal(a.rec_S, b.rec_S)
    sub = simulate(d5, g, ker, c.decay_per_hour, c.coef, c.coef, rec_bin=2, step_hours=m.step_hours,
                   rec_steps=steps[[3, 40, 100]])  # fmt: skip
    np.testing.assert_array_equal(sub.rec_L, a.rec_L[[3, 40, 100]])


def test_blocks_are_utc_aligned_and_end_at_last_hour():
    st, en = _blocks(50, 24, 1000)  # 2 days and 2 hours: the last daily bar is still open
    assert st.tolist() == [0, 24, 48] and en.tolist() == [23, 47, 49]
    st, en = _blocks(100, 4, 3)
    assert st.tolist() == [88, 92, 96] and en.tolist() == [91, 95, 99]


def test_soften_keeps_mass_and_is_linear():
    rng = np.random.default_rng(1)
    a, b = rng.gamma(0.2, 1.0, (4, 300)), rng.gamma(0.2, 1.0, (4, 300))
    x = 4.0 + 0.001 * (np.arange(300) + 0.5)
    lnp = np.full(4, 4.15)
    sa = soften(a, x, lnp, 0.001)
    assert (sa >= 0).all()
    # display only: the edges and the varying width move a little mass
    np.testing.assert_allclose(sa.sum(1), a.sum(1), rtol=0.1)
    np.testing.assert_allclose(soften(a + b, x, lnp, 0.001), sa + soften(b, x, lnp, 0.001), rtol=1e-4, atol=1e-6)


def test_server_routes(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from liquidus.server import create_app

    monkeypatch.setenv("LIQUIDUS_DATA", str(tmp_path))
    with TestClient(create_app()) as cl:
        assert cl.get("/api/symbols").json() == {"symbols": [], "ready": []}
        assert cl.get("/api/meta?symbol=bad&tf=1h").status_code == 400
        assert "liquidus" in cl.get("/").text
        assert cl.get("/static/app.js").status_code == 200


def test_server_plugins(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from liquidus.server import create_app

    monkeypatch.setenv("LIQUIDUS_DATA", str(tmp_path))
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "extra.js").write_text("window.liquidus.registerIndicator({id: 'x', name: 'X', compute: d => d.c});")
    with TestClient(create_app(plugins=[str(plug)])) as cl:
        page = cl.get("/").text
        assert '<script src="/plugins/0/extra.js"></script>' in page
        assert page.index("indicators/basic.js") < page.index("/plugins/0/extra.js")
        assert "registerIndicator" in cl.get("/plugins/0/extra.js").text
