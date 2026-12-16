"""Pruebas de la caché de get_prices con una fuente falsa, sin conexión a internet."""

import json

import numpy as np
import pandas as pd
import pytest

from quantmgmt.data.sources import Source

DAYS = pd.bdate_range("2024-01-01", "2024-01-31")
SERIES = pd.Series(np.linspace(100, 130, len(DAYS)), index=DAYS)


class CountingSource(Source):
    """Anota desde qué fecha se le pide; scale imita un reajuste de los ajustados y bad_day una barra mal."""

    name = "contador"
    calls = []
    scale = 1.0
    bad_day = None

    def _fetch(self, tickers, start, end, kind):
        CountingSource.calls.append(start)
        series = SERIES * self.scale
        if self.bad_day:
            series[self.bad_day] *= 1.01
        return pd.DataFrame({t: series for t in tickers}).loc[start:end]


@pytest.fixture
def source():
    CountingSource.calls, CountingSource.scale, CountingSource.bad_day = [], 1.0, None
    return CountingSource()


def test_a_subset_of_what_is_cached_is_not_downloaded(source, tmp_path):
    source.get_prices(["AAA", "BBB"], "2024-01-01", "2024-01-31")
    CountingSource.calls = []
    subset = source.get_prices(["AAA"], "2024-01-10", "2024-01-20", kind="close")
    assert CountingSource.calls == []   # Ni otras fechas, ni otros activos, ni otro tipo de precio
    assert subset.index[0] == pd.Timestamp("2024-01-10") and list(subset.columns) == ["AAA"]
    meta = json.loads((tmp_path / "contador" / "_meta.json").read_text())
    assert meta["tickers"]["AAA"]["start"] == "2024-01-01" and meta["tickers"]["AAA"]["end"] == "2024-01-31"


def test_later_dates_only_ask_for_new_days(source):
    source.get_prices(["AAA"], "2024-01-01", "2024-01-10")
    prices = source.get_prices(["AAA"], "2024-01-01", "2024-01-31")
    assert CountingSource.calls[-1] == pd.Timestamp("2024-01-03")   # Repite la última semana guardada
    assert prices.index[-1] == pd.Timestamp("2024-01-31")


def test_new_days_keep_returns_when_adjustments_change(source):
    source.get_prices(["AAA"], "2024-01-01", "2024-01-10")
    CountingSource.scale = 0.9   # Un dividendo entre descargas rebaja toda la historia ajustada
    prices = source.get_prices(["AAA"], "2024-01-01", "2024-01-31")
    assert np.allclose(prices["AAA"].pct_change().dropna(), SERIES.pct_change().dropna())


def test_a_revised_last_day_does_not_shift_the_new_days(source):
    CountingSource.bad_day = "2024-01-10"   # La primera descarga trae la última barra un 1 % mal
    source.get_prices(["AAA"], "2024-01-01", "2024-01-10")
    CountingSource.bad_day = None   # Al alargar, la fuente ya la ha corregido
    for kind in ["close", "total_return"]:
        prices = source.get_prices(["AAA"], "2024-01-01", "2024-01-31", kind=kind)["AAA"]
        assert np.allclose(prices, SERIES)
