"""Pruebas de la evaluación y la combinación de señales."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quantmgmt.signals.combine import combine, ic_weights
from quantmgmt.signals.evaluation import (
    ic_decay,
    ic_summary,
    quantile_returns,
    rank_autocorrelation,
    rank_ic,
    signal_correlation,
)

DATES = pd.date_range("2020-01-31", periods=24, freq="ME")
ASSETS = [f"A{i}" for i in range(10)]
RNG = np.random.default_rng(0)
RETURNS = pd.DataFrame(RNG.normal(0, 0.05, (24, 10)), index=DATES, columns=ASSETS)


def test_rank_ic_matches_scipy_and_skips_missing_assets():
    signal = RETURNS + RNG.normal(0, 0.05, RETURNS.shape)
    signal.iloc[3, 2] = np.nan
    ic = rank_ic(signal, RETURNS, min_assets=5)
    row = signal.iloc[3].notna()
    assert np.isnan(rank_ic(signal, RETURNS).iloc[3])    # Con 9 activos no llega al mínimo de 10
    assert np.isclose(ic.iloc[3], spearmanr(signal.iloc[3][row], RETURNS.iloc[3][row])[0])
    assert np.allclose(rank_ic(RETURNS, RETURNS), 1)      # Señal perfecta
    assert np.allclose(rank_ic(-RETURNS, RETURNS), -1)    # Señal al revés


def test_ic_summary_by_hand():
    # Media 0,075 y desviación típica muestral 0,1041
    summary = ic_summary(pd.Series([0.1, -0.05, 0.2, 0.05]))
    assert np.isclose(summary["IC medio"], 0.075)
    assert np.isclose(summary["σ IC"], 0.104083, atol=1e-6)
    assert np.isclose(summary["t"], 0.075 / 0.104083 * 2, atol=1e-4)
    assert np.isclose(summary["ICIR anual"], 0.075 / 0.104083 * np.sqrt(12), atol=1e-4)
    assert summary["% IC > 0"] == 0.75


def test_ic_decay_starts_at_the_normal_ic():
    decay = ic_decay(RETURNS, RETURNS, max_lag=12)
    assert list(decay.index) == list(range(1, 13))
    assert np.isclose(decay[1], 1)            # Sin retraso extra, la señal perfecta acierta siempre
    assert abs(decay[2]) < 0.5                # Un mes después ya no sabe nada (retornos aleatorios)


def test_quantile_returns_by_hand():
    signal = pd.DataFrame([np.arange(10.0)], index=DATES[:1], columns=ASSETS)
    returns = pd.DataFrame([np.arange(10.0) / 100], index=DATES[:1], columns=ASSETS)
    table = quantile_returns(signal, returns, quantiles=5)
    # Dos activos por quintil: Q1 = media de 0 % y 1 %, Q5 = media de 8 % y 9 %
    assert np.allclose(table.iloc[0], [0.005, 0.025, 0.045, 0.065, 0.085, 0.08])


def test_ties_go_to_the_same_quantile():
    # Señal discreta: 2 activos a -1, 6 a 0 y 2 a +1. Los ceros no pueden caer en Q1 ni en Q5
    signal = pd.DataFrame([[-1, -1, 0, 0, 0, 0, 0, 0, 1, 1]], index=DATES[:1], columns=ASSETS, dtype=float)
    returns = pd.DataFrame([np.arange(10.0) / 100], index=DATES[:1], columns=ASSETS)
    table = quantile_returns(signal, returns, quantiles=5)
    assert np.isclose(table["Q1"].iloc[0], 0.005) and np.isclose(table["Q5"].iloc[0], 0.085)
    assert np.isclose(table["Q3"].iloc[0], 0.045)            # Los seis ceros juntos


def test_rank_autocorrelation():
    still = pd.DataFrame(np.tile(np.arange(10.0), (24, 1)), index=DATES, columns=ASSETS)
    flipping = still * np.where(np.arange(24) % 2, -1, 1)[:, None]
    assert np.allclose(rank_autocorrelation(still).dropna(), 1)       # La cartera no cambia
    assert np.allclose(rank_autocorrelation(flipping).dropna(), -1)   # Se da la vuelta cada mes


def test_signal_correlation():
    corr = signal_correlation({"a": RETURNS, "b": 2 * RETURNS, "c": -RETURNS})
    assert np.isclose(corr.loc["a", "b"], 1) and np.isclose(corr.loc["a", "c"], -1)


def test_equal_combination_ignores_the_scale():
    combined = combine({"a": RETURNS, "b": RETURNS * 100})
    z = RETURNS.sub(RETURNS.mean(axis=1), axis=0).div(RETURNS.std(axis=1), axis=0)
    assert np.allclose(combined, z)           # Misma señal a distinta escala: pesan igual


def test_combination_with_weights_and_missing_assets():
    other = RNG.normal(size=RETURNS.shape)
    signals = {"a": RETURNS, "b": pd.DataFrame(other, index=DATES, columns=ASSETS).iloc[12:, :5]}
    weights = pd.DataFrame({"a": 0.0, "b": 1.0}, index=DATES)
    combined = combine(signals, weights)
    z_b = signals["b"].sub(signals["b"].mean(axis=1), axis=0).div(signals["b"].std(axis=1), axis=0)
    assert np.allclose(combined.loc[z_b.index, z_b.columns], z_b)   # Con peso cero, "a" no cuenta
    assert combined.iloc[:12].isna().all().all()                    # Sin "b" no hay nada que pesar
    assert combine(signals).iloc[:12].notna().all().all()           # Con pesos iguales vale "a" sola


def test_ic_weights_only_use_past_ics():
    ics = pd.DataFrame({"a": np.linspace(0.01, 0.05, 24), "b": -0.02}, index=DATES)
    weights = ic_weights(ics, min_periods=12)
    assert weights["a"].iloc[:12].isna().all()                    # Aún no hay un año de historia
    assert np.isclose(weights["a"].iloc[12], ics["a"].iloc[:12].mean())
    assert (weights["b"].dropna() == 0).all()                     # IC negativo: peso cero
    changed = ics.copy()
    changed.iloc[-1] = 1.0                                        # El IC de hoy no mueve el peso de hoy
    assert np.allclose(ic_weights(changed, min_periods=12).iloc[-1], weights.iloc[-1])
