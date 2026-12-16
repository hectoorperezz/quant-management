"""Pruebas de la interfaz común de las señales."""

import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals import SIGNALS, Signal, get_signal

DATES = pd.date_range("2020-01-31", periods=4, freq="ME")
PRICES = pd.DataFrame(
    np.arange(1, 13, dtype=float).reshape(4, 3) * [1, 2, 3], index=DATES, columns=list("ABC")
)


class LastPrice(Signal):
    """Señal de prueba: el último precio."""

    name = "prueba_precio"

    def compute(self, data):
        return data["prices"]


def test_signal_registers_itself():
    assert SIGNALS["prueba_precio"] is LastPrice
    assert isinstance(get_signal("prueba_precio"), LastPrice)
    with pytest.raises(ValueError):
        get_signal("no_existe")


def test_two_signals_cannot_share_a_name():
    with pytest.raises(ValueError):
        class Copy(Signal):
            name = "prueba_precio"

            def compute(self, data):
                return data["prices"]


def test_call_lags_one_period_by_default():
    signal = LastPrice()({"prices": PRICES})
    assert signal.iloc[0].isna().all()
    # Lo de la segunda fecha es el z-score de los precios de la primera
    first = PRICES.iloc[0]
    assert np.allclose(signal.iloc[1], (first - first.mean()) / first.std())
    assert np.allclose(LastPrice()({"prices": PRICES}, lag=0).iloc[0], signal.iloc[1])


def test_assets_outside_the_universe_are_left_out():
    universe = pd.DataFrame(True, index=DATES, columns=list("ABC"))
    universe.loc[DATES[0], "C"] = False
    signal = LastPrice()({"prices": PRICES}, universe=universe)
    assert np.isnan(signal.loc[DATES[1], "C"])
    assert np.allclose(signal.loc[DATES[1], ["A", "B"]], [-0.7071, 0.7071], atol=1e-4)


def test_universe_dated_on_the_last_business_day_still_applies():
    # Señal en el último día natural del mes, universo en el último hábil: no se pierde ningún mes
    universe = pd.DataFrame(True, index=pd.date_range("2020-01-31", periods=4, freq="BME"), columns=list("ABC"))
    signal = LastPrice()({"prices": PRICES}, universe=universe)
    assert signal.iloc[1:].notna().all().all()


def test_groups_neutralize_and_restandardize():
    groups = pd.Series({"A": "x", "B": "x", "C": "y"})
    signal = LastPrice()({"prices": PRICES.assign(D=PRICES["A"] * 5)}, groups=groups.reindex(list("ABCD")).fillna("y"))
    row = signal.iloc[1]
    assert np.isclose(row[["A", "B"]].mean(), row[["C", "D"]].mean())   # Misma media en los dos grupos
    assert np.isclose(row.std(), 1)
