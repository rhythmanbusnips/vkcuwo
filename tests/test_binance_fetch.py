import datetime as dt
import json

from liquidus.data import binance


def _record_start(seen):
    def klines(symbol, interval, start, end):
        seen["start"] = start
        return binance.pd.DataFrame(columns=["t"])

    return klines


def test_listing_date_from_first_daily_candle(monkeypatch):
    first = int(dt.datetime(2024, 4, 11, tzinfo=dt.UTC).timestamp() * 1000)
    monkeypatch.setattr(binance, "_http", lambda url: json.dumps([[first, "1", "1", "1", "1", "0"]]).encode())
    assert binance.listing_date("TAOUSDT") == dt.date(2024, 4, 11)


def test_update_starts_at_listing_not_at_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(binance, "listing_date", lambda s: dt.date(2024, 4, 11))
    monkeypatch.setattr(binance, "klines", _record_start(seen))
    monkeypatch.setattr(binance.store, "merge_save", lambda *a, **k: ([], []))
    binance.update("TAOUSDT", dt.date(2019, 9, 1), ["5m"], with_oi=False)
    assert seen["start"] == dt.date(2024, 4, 11)


def test_update_keeps_start_when_listing_unknown(monkeypatch):
    seen = {}
    monkeypatch.setattr(binance, "listing_date", lambda s: None)
    monkeypatch.setattr(binance, "klines", _record_start(seen))
    monkeypatch.setattr(binance.store, "merge_save", lambda *a, **k: ([], []))
    binance.update("XUSDT", dt.date(2019, 9, 1), ["5m"], with_oi=False)
    assert seen["start"] == dt.date(2019, 9, 1)


def test_http_retries_after_read_timeout(monkeypatch):
    calls = []

    class Ok:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("The read operation timed out")
        return Ok()

    monkeypatch.setattr(binance.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(binance.time, "sleep", lambda s: None)
    assert binance._http("https://example.invalid/x") == b"ok" and len(calls) == 2
