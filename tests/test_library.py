"""Pruebas de las señales de library/ con precios inventados."""

import numpy as np
import pandas as pd

from quantmgmt.signals import SIGNALS, get_signal
from quantmgmt.signals.base import month_end

DAYS = pd.bdate_range("2019-01-01", "2021-12-31")


def _prices(**series):
    return pd.DataFrame(series, index=DAYS)


def test_the_four_signals_are_registered():
    assert {"momentum", "reversal", "low_volatility", "trend"} <= set(SIGNALS)


def test_momentum_skips_the_last_month():
    up = 100 * 1.01 ** np.arange(len(DAYS))
    jump = up.copy()
    jump[DAYS >= "2021-06-01"] *= 1.5   # Salto del 50 % en junio de 2021
    data = {"total_return": _prices(A=up, B=jump)}
    mom = get_signal("momentum").compute(data)
    june = pd.Timestamp("2021-06-30")
    assert np.isclose(mom.loc[june, "A"], mom.loc[june, "B"])   # El salto de junio no cuenta
    monthly = month_end(data["total_return"])
    expected = monthly.loc["2021-05-31", "A"] / monthly.loc["2020-06-30", "A"] - 1
    assert np.isclose(mom.loc[june, "A"], expected)


def test_reversal_is_minus_last_month():
    prices = _prices(A=np.linspace(100, 200, len(DAYS)), B=np.linspace(200, 100, len(DAYS)))
    rev = get_signal("reversal").compute({"total_return": prices})
    monthly = month_end(prices)
    assert np.allclose(rev.iloc[1:], -(monthly / monthly.shift(1) - 1).iloc[1:])
    assert (rev.iloc[1:]["B"] > rev.iloc[1:]["A"]).all()   # Cae, así que puntúa más


def test_calm_stock_scores_higher_in_low_volatility():
    rng = np.random.default_rng(0)
    calm = 100 * np.cumprod(1 + rng.normal(0, 0.005, len(DAYS)))
    wild = 100 * np.cumprod(1 + rng.normal(0, 0.03, len(DAYS)))
    vol = get_signal("low_volatility").compute({"total_return": _prices(A=calm, B=wild)}).dropna()
    assert len(vol) > 20
    assert (vol["A"] > vol["B"]).all()


def test_trend_keeps_its_sign_and_is_not_standardized():
    falling = _prices(A=np.linspace(200, 100, len(DAYS)), B=np.linspace(300, 100, len(DAYS)))
    trend = get_signal("trend")({"split_adjusted": falling}).dropna()
    assert (trend < 0).all().all()   # Las dos bajan: ninguna sale positiva al no restar la media
