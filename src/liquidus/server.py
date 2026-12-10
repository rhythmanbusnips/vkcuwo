# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Local chart server: `liquidus serve`.

Serves the chart (candles, liquidation heatmap, volume, liquidations, liquidation profile, ruler) for the
coins whose data is in the data directory. Models are built on first request and cached on disk.

With `--refresh N`, every N minutes the server downloads new Binance candles / open interest (and Coinalyze
liquidations if a key is set) for the coins that are open, and rebuilds their models in the background.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import threading
import time
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .chart import LAYERS, TIMEFRAMES, ChartModel
from .data import store

SYMBOL = re.compile(r"^[A-Z0-9]{2,30}USDT$")
WEB = resources.files("liquidus").joinpath("web")


class Models:
    """Chart models by symbol, built in a worker thread on first use."""

    def __init__(self, model: str, bars: int):
        self.model, self.bars = model, bars
        self.ready: dict[str, ChartModel] = {}
        self.errors: dict[str, str] = {}
        self.building: set[str] = set()
        self.lock = threading.Lock()

    def get(self, sym: str) -> ChartModel | None:
        """The model if ready; otherwise start building it (once) and return None."""
        with self.lock:
            if sym in self.ready:
                return self.ready[sym]
            if sym in self.building or sym in self.errors:
                return None
            self.building.add(sym)
        threading.Thread(target=self.build, args=(sym,), daemon=True).start()
        return None

    def build(self, sym: str) -> None:
        try:
            m = ChartModel(sym, self.model, self.bars)
            with self.lock:
                self.ready[sym] = m
                self.errors.pop(sym, None)
        except Exception as e:  # noqa: BLE001 - reported to the browser
            with self.lock:
                self.errors[sym] = f"{type(e).__name__}: {e}"
            print(f"{sym}: {self.errors[sym]}", flush=True)
        finally:
            with self.lock:
                self.building.discard(sym)


def available_symbols() -> list[str]:
    d = store.root() / "binance"
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "klines-1hour.csv").exists() and SYMBOL.match(p.name))


def create_app(
    model: str = "v1",
    bars: int = 1000,
    refresh_minutes: int = 0,
    preload: list[str] | None = None,
    plugins: list[str] | None = None,
) -> Starlette:
    """The chart app. `plugins`: folders whose *.js files are loaded after the built-in indicators
    (each file registers indicators through window.liquidus.registerIndicator)."""
    models = Models(model, bars)
    plugin_dirs = [Path(d).resolve() for d in plugins or []]
    tags = "".join(
        f'<script src="/plugins/{i}/{f.name}"></script>\n'
        for i, d in enumerate(plugin_dirs)
        for f in sorted(d.glob("*.js"))
    )
    page = WEB.joinpath("index.html").read_text().replace("<!-- plugins -->", tags)

    def args(req: Request):
        sym = req.query_params.get("symbol", "BTCUSDT").upper()
        tf = req.query_params.get("tf", "1h")
        if not SYMBOL.match(sym) or tf not in TIMEFRAMES:
            return None, None, JSONResponse({"error": "bad symbol or timeframe"}, 400)
        m = models.get(sym)
        if m is None:
            if sym in models.errors:
                return None, None, JSONResponse({"error": models.errors[sym]}, 500)
            return None, None, JSONResponse({"status": "building"}, 503, headers={"Retry-After": "5"})
        return m, tf, None

    async def symbols(req):
        return JSONResponse({"symbols": available_symbols(), "ready": sorted(models.ready)})

    async def meta(req):
        m, tf, err = args(req)
        return err or JSONResponse(m.meta(tf))

    async def candles(req):
        m, tf, err = args(req)
        return err or JSONResponse(await run_in_threadpool(m.candles, tf))

    async def heatmap(req):
        m, tf, err = args(req)
        if err:
            return err
        side = req.query_params.get("side", "both")
        sides = {"both": "LS", "long": "L", "short": "S"}.get(side)
        layers = tuple(L for L in LAYERS if L in req.query_params.get("layers", ",".join(LAYERS)).split(","))
        if not sides or not layers:
            return JSONResponse({"error": "bad side or layers"}, 400)
        img = await run_in_threadpool(m.image, tf, sides, layers)
        med, top = m.color_scale(tf, sides, layers)
        v = m.V[tf]
        return Response(img, media_type="application/octet-stream", headers={
            "X-Width": str(len(v.t)), "X-Height": str(v.rows), "X-Scale": f"{med:.6g},{top:.6g}",
            "Access-Control-Expose-Headers": "X-Width, X-Height, X-Scale",
        })  # fmt: skip

    async def profile(req):
        m, tf, err = args(req)
        if err:
            return err
        try:
            i = int(req.query_params.get("i", "-1"))
        except ValueError:
            return JSONResponse({"error": "bad bar index"}, 400)
        if i < 0:
            i += len(m.V[tf].t)
        return JSONResponse(await run_in_threadpool(m.profile, tf, i))

    async def index(req):
        return HTMLResponse(page)

    async def refresher():
        while True:
            await asyncio.sleep(refresh_minutes * 60)
            for sym in list(models.ready):
                await run_in_threadpool(_update_data, sym)
                await run_in_threadpool(_rebuild, models, sym)

    @asynccontextmanager
    async def lifespan(app):
        for sym in preload or []:
            models.get(sym.upper())
        task = asyncio.create_task(refresher()) if refresh_minutes > 0 else None
        yield
        if task:
            task.cancel()

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/symbols", symbols),
            Route("/api/meta", meta),
            Route("/api/candles", candles),
            Route("/api/heatmap", heatmap),
            Route("/api/profile", profile),
            Mount("/static", StaticFiles(directory=str(WEB))),
            *[Mount(f"/plugins/{i}", StaticFiles(directory=str(d))) for i, d in enumerate(plugin_dirs)],
        ],
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    return app


def _update_data(sym: str) -> None:
    """Download the last few days of Binance data (and Coinalyze liquidations if a key is set)."""
    from .data import binance

    try:
        binance.update(sym, dt.datetime.now(dt.UTC).date() - dt.timedelta(days=2), ["1h", "5m"])
    except Exception as e:  # noqa: BLE001 - keep serving the old data
        print(f"{sym}: Binance update failed ({e})", flush=True)
    try:
        from .data import coinalyze, venues

        coinalyze.api_key()
        for kind in ("liq", "oi"):
            coinalyze.update(f"{sym}_PERP.A", "1hour", kind)
        venues.update(sym)
    except (Exception, SystemExit) as e:  # noqa: BLE001 - no key, or the API is down
        print(f"{sym}: Coinalyze update skipped ({e})", flush=True)


def _rebuild(models: Models, sym: str) -> None:
    t0 = time.time()
    try:
        m = ChartModel(sym, models.model, models.bars)
    except Exception as e:  # noqa: BLE001 - keep the old model
        print(f"{sym}: rebuild failed ({e})", flush=True)
        return
    with models.lock:
        models.ready[sym] = m
    print(f"{sym}: refreshed in {time.time() - t0:.0f} s", flush=True)


def serve(host: str = "127.0.0.1", port: int = 8000, model: str = "v1", bars: int = 1000, refresh: int = 0,
          preload: list[str] | None = None, plugins: list[str] | None = None) -> None:  # fmt: skip
    import uvicorn

    app = create_app(model, bars, refresh, preload, plugins)
    print(f"liquidus chart: http://{host}:{port}/?symbol={(preload or ['BTCUSDT'])[0]}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
