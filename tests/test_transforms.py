"""Pruebas de las transformaciones transversales de las señales."""

import numpy as np
import pandas as pd

from quantmgmt.signals.transforms import lag, neutralize, rank_normal, winsorize, zscore

DATES = pd.date_range("2020-01-31", periods=3, freq="ME")


def _panel(rows):
    return pd.DataFrame(rows, index=DATES[: len(rows)], columns=list("ABCDE"), dtype=float)


def test_zscore_by_hand():
    # Media 3 y desviación típica muestral √2,5 = 1,5811
    z = zscore(_panel([[1, 2, 3, 4, 5]]))
    assert np.allclose(z.iloc[0], [-1.2649, -0.6325, 0, 0.6325, 1.2649], atol=1e-4)


def test_each_date_uses_only_its_assets():
    # Cambiar una fecha no mueve las demás, y un hueco no cuenta en su fecha
    signal = _panel([[1, 2, 3, 4, 5], [10, 20, np.nan, 40, 50]])
    z = zscore(signal)
    assert np.allclose(z.iloc[0], zscore(signal.iloc[[0]]).iloc[0])
    assert np.isnan(z.iloc[1, 2])
    assert np.isclose(z.iloc[1].mean(), 0) and np.isclose(z.iloc[1].std(), 1)


def test_winsorize_cuts_only_the_extremes():
    signal = _panel([[1, 2, 3, 4, 1000]])
    cut = winsorize(signal, 0.0, 0.75)
    assert cut.iloc[0, 4] == 4          # El percentil 75 de la fila es 4
    assert (cut.iloc[0, :4] == signal.iloc[0, :4]).all()


def test_rank_normal_only_looks_at_the_order():
    signal = _panel([[1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.4, 1e6]])
    z = rank_normal(signal)
    assert np.allclose(z.iloc[0], z.iloc[1])           # Mismo orden, misma puntuación
    assert np.isclose(z.iloc[0].mean(), 0)            # Simétrica
    assert np.isfinite(z.values).all()


def test_neutralize_leaves_each_group_with_mean_zero():
    signal = _panel([[1, 3, 10, 20, 7]])
    groups = pd.Series({"A": "tec", "B": "tec", "C": "banca", "D": "banca"})   # E sin sector
    neutral = neutralize(signal, groups)
    assert np.allclose(neutral.iloc[0, :4], [-1, 1, -5, 5])
    assert np.isnan(neutral.iloc[0, 4])


def test_lag_moves_the_signal_forward():
    signal = _panel([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    lagged = lag(signal)
    assert lagged.iloc[0].isna().all()
    assert (lagged.iloc[1] == signal.iloc[0]).all()
