"""Pruebas de la interfaz de fuentes, sin conexión a internet."""

import pandas as pd
import pytest

from quantmgmt.data.sources import SOURCES, Source, get_source
from quantmgmt.data.sources import yahoo


class FakeSource(Source):
    """Precios en desorden y con zona horaria."""

    name = "fake"

    def _fetch(self, tickers, start, end, kind):
        index = pd.DatetimeIndex(["2024-01-03", "2024-01-02", "2024-01-04"], tz="America/New_York")
        return pd.DataFrame({t: [10.0 + i, 20.0 + i, 30.0 + i] for i, t in enumerate(sorted(tickers))}, index=index)


def test_new_source_registers_itself():
    assert SOURCES["fake"] is FakeSource
    assert isinstance(get_source("fake"), FakeSource)


def test_common_format():
    prices = get_source("fake").get_prices(["BBB", "AAA"], "2024-01-02", "2024-01-03")
    assert list(prices.columns) == ["BBB", "AAA"]
    assert prices.index.tz is None
    assert list(prices.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))


def test_yahoo_undoes_splits(monkeypatch):
    # Close ya ajustado por un split 2:1 el día 3
    def fake_download(tickers, **kwargs):
        index = pd.date_range("2024-01-01", periods=4, freq="D")
        data = pd.DataFrame({("Close", "AAA"): [50.0, 51.0, 26.0, 27.0], ("Adj Close", "AAA"): [45.0, 45.9, 23.4, 24.3]}, index=index)
        data.columns.names = ["Price", "Ticker"]
        return data

    monkeypatch.setattr(yahoo.yf, "download", fake_download)
    monkeypatch.setattr(yahoo, "_splits", lambda ticker: pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-03"])))
    source = get_source("yahoo")

    assert source.get_prices(["AAA"], "2024-01-01", kind="close")["AAA"].tolist() == [100.0, 102.0, 26.0, 27.0]
    assert source.get_prices(["AAA"], "2024-01-01", kind="split_adjusted")["AAA"].tolist() == [50.0, 51.0, 26.0, 27.0]
    assert source.get_prices(["AAA"], "2024-01-01", kind="total_return")["AAA"].tolist() == [45.0, 45.9, 23.4, 24.3]


def daily(start, days, close):
    """Filas de prices_daily sin splits ni repartos."""
    return pd.DataFrame({"start": pd.to_datetime(start), "timestamp": pd.to_datetime(days),
                         "close": close, "split": 1.0, "dividend": 0.0, "reliable": True})


# XYZ: dos empresas con el mismo ticker. OLD: desaparecida. ABC: salió y volvió.
BUCKET = {
    "universe/sp500_membership.parquet": pd.DataFrame({
        "symbol": ["XYZ", "XYZ", "OLD", "ABC", "ABC"],
        "start": pd.to_datetime([None, "2024-01-03", None, None, "2024-01-04"]),
        "end": pd.to_datetime(["2024-01-04", None, "2024-01-04", "2024-01-03", None]),
    }),
    "universe/identity.parquet": pd.DataFrame({
        "symbol": ["XYZ", "XYZ", "OLD", "ABC", "ABC"],
        "start": pd.to_datetime([None, "2024-01-03", None, None, "2024-01-04"]),
        "isin": ["", "US0000000001", "", "US0000000002", "US0000000002"],
    }),
    "prices_daily/XYZ.parquet": pd.concat([
        daily(None, ["2024-01-03", "2024-01-04"], [10.0, 11.0]),
        daily("2024-01-03", ["2024-01-04", "2024-01-05"], [50.0, 52.0]),
    ]),
    "prices_daily/OLD.parquet": daily(None, ["2024-01-03", "2024-01-04"], [7.0, 8.0]).assign(reliable=[True, False]),
    "prices_daily/ABC.parquet": pd.concat([
        daily(None, ["2024-01-02", "2024-01-03"], [20.0, 21.0]),
        daily("2024-01-04", ["2024-01-03", "2024-01-04", "2024-01-05"], [21.0, 22.0, 23.0]),
    ]),
    # Día 3 dudoso, split 2:1 el 4 y dividendo de 1 el 5
    "prices_daily/ETF.parquet": pd.DataFrame({
        "start": pd.NaT,
        "timestamp": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
        "close": [100.0, 102.0, 50.0, 50.0], "split": [1.0, 1.0, 2.0, 1.0],
        "dividend": [0.0, 0.0, 0.0, 1.0], "reliable": [True, False, True, True],
    }),
}


@pytest.fixture
def fake_datalake(monkeypatch):
    source = get_source("datalake")
    monkeypatch.setattr(source, "_read", lambda key: BUCKET.get(key, pd.DataFrame()))
    return source


def test_datalake_one_column_per_company(fake_datalake):
    prices = fake_datalake.get_prices(["XYZ", "XYZ@2024-01-04", "OLD", "ABC"], "2024-01-01", kind="close")
    assert prices["XYZ"].dropna().tolist() == [50.0, 52.0]
    assert prices["XYZ@2024-01-04"].dropna().tolist() == [10.0, 11.0]
    assert prices["OLD"].dropna().tolist() == [7.0, 8.0]   # El último día dudoso cuenta
    assert prices["ABC"].dropna().tolist() == [20.0, 21.0, 22.0, 23.0]


def test_datalake_kinds(fake_datalake):
    close = fake_datalake.get_prices(["ETF"], "2024-01-01", kind="close")["ETF"]
    adjusted = fake_datalake.get_prices(["ETF"], "2024-01-01", kind="split_adjusted")["ETF"]
    total = fake_datalake.get_prices(["ETF"], "2024-01-01", kind="total_return")["ETF"]

    assert close.tolist() == [100.0, 50.0, 50.0]
    assert adjusted.tolist() == [50.0, 50.0, 50.0]
    assert total.iloc[-1] / total.iloc[-2] - 1 == pytest.approx(0.02)
