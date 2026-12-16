"""Evaluación de señales: IC, decaimiento, carteras por cuantiles, rotación y correlaciones.

Todas las funciones reciben la señal ya retrasada (la que devuelve Signal) y los
retornos del periodo que acaba en cada fecha, los dos como fechas × activos. Así,
en cada fecha se compara una señal calculada con datos de antes con un retorno
que todavía no se conocía. Solo cuentan los activos con señal y retorno.
"""

import numpy as np
import pandas as pd

from quantmgmt.risk import risk_summary

MIN_ASSETS = 10   # Con menos activos en una fecha, la correlación no dice nada


def rank_ic(signal: pd.DataFrame, returns: pd.DataFrame, min_assets: int = MIN_ASSETS) -> pd.Series:
    """Rank IC de cada fecha: correlación de Spearman entre la señal y el retorno."""
    return _rank_corr(signal, returns, min_assets).rename("IC")


def ic_summary(ic: pd.Series, periods_per_year: float = 12) -> pd.Series:
    """Resumen de una serie de IC: media, desviación típica, ICIR anual, t y % de IC > 0.

    El ICIR anual es media / desviación × √periods_per_year, y el estadístico t,
    media / desviación × √T, con T el número de periodos con IC.
    """
    ic = ic.dropna()
    mean, std = ic.mean(), ic.std()
    return pd.Series({
        "IC medio": mean,
        "σ IC": std,
        "ICIR anual": mean / std * np.sqrt(periods_per_year),
        "t": mean / std * np.sqrt(len(ic)),
        "% IC > 0": (ic > 0).mean(),
        "Periodos": len(ic),
    }, name=ic.name)


def rank_autocorrelation(signal: pd.DataFrame, min_assets: int = MIN_ASSETS) -> pd.Series:
    """Rotación: correlación entre los rangos de la señal en dos fechas seguidas.

    Cerca de 1, la cartera apenas cambia de un periodo a otro; cerca de 0, cambia casi entera.
    """
    return _rank_corr(signal, signal.shift(1), min_assets).rename("Autocorrelación de rangos")


def signal_summary(signal: pd.DataFrame, returns: pd.DataFrame, periods_per_year: float = 12) -> pd.Series:
    """Una fila de la tabla resumen: el resumen del IC y la autocorrelación media de los rangos."""
    summary = ic_summary(rank_ic(signal, returns), periods_per_year)
    summary["Autocorrelación de rangos"] = rank_autocorrelation(signal).mean()
    return summary


def ic_decay(signal: pd.DataFrame, returns: pd.DataFrame, max_lag: int = 12) -> pd.Series:
    """IC medio usando la señal con 1, 2, ..., max_lag periodos de retraso.

    La señal ya viene con un periodo de retraso, así que el retardo 1 es el IC normal.
    """
    decay = {k: rank_ic(signal.shift(k - 1), returns).mean() for k in range(1, max_lag + 1)}
    return pd.Series(decay, name="IC medio").rename_axis("Retardo")


def quantile_returns(
    signal: pd.DataFrame, returns: pd.DataFrame, quantiles: int = 5, min_assets: int = MIN_ASSETS
) -> pd.DataFrame:
    """Retorno de cada cuantil (equiponderado) y de la long-short, el último menos el primero.

    Q1 tiene la señal más baja y Q{quantiles} la más alta.
    """
    signal, returns = signal.align(returns, join="inner")
    valid = signal.notna() & returns.notna()
    count = valid.sum(axis=1)
    # Los empates van al mismo cuantil: si no, una señal discreta (-1, 0, 1) repartiría
    # los ceros por orden alfabético. A cambio, los cuantiles pueden no ser del mismo tamaño
    ranks = signal.where(valid).rank(axis=1)
    bucket = np.ceil(ranks.div(count, axis=0) * quantiles)
    table = pd.DataFrame(
        {f"Q{q}": returns.where(bucket == q).mean(axis=1) for q in range(1, quantiles + 1)}
    )
    table["L/S"] = table[f"Q{quantiles}"] - table["Q1"]
    return table[count >= min_assets]


def quantile_summary(
    signal: pd.DataFrame, returns: pd.DataFrame, quantiles: int = 5, periods_per_year: float = 12
) -> pd.DataFrame:
    """Métricas de riesgo de la práctica 1 para cada cuantil y para la long-short."""
    return risk_summary(quantile_returns(signal, returns, quantiles), periods_per_year=periods_per_year)


def signal_correlation(signals: dict[str, pd.DataFrame], min_assets: int = MIN_ASSETS) -> pd.DataFrame:
    """Correlación de Spearman entre los valores de las señales, media de todas las fechas."""
    names = list(signals)
    corr = pd.DataFrame(1.0, index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            corr.loc[a, b] = corr.loc[b, a] = _rank_corr(signals[a], signals[b], min_assets).mean()
    return corr


def ic_correlation(ics: dict[str, pd.Series] | pd.DataFrame) -> pd.DataFrame:
    """Correlación entre las series de IC de las señales, en las fechas comunes."""
    return pd.DataFrame(ics).dropna().corr()


def _rank_corr(a: pd.DataFrame, b: pd.DataFrame, min_assets: int) -> pd.Series:
    """Correlación de Spearman fecha a fecha entre dos paneles, con los activos que tienen los dos."""
    a, b = a.align(b, join="inner")
    both = a.notna() & b.notna()
    corr = a.where(both).rank(axis=1).corrwith(b.where(both).rank(axis=1), axis=1)
    return corr.where(both.sum(axis=1) >= min_assets)
