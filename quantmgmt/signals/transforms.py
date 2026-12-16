"""Transformaciones de una señal, todas transversales: en cada fecha, con los activos de esa fecha.

Reciben un DataFrame fechas × activos y devuelven otro con la misma forma. Los
huecos (activos fuera del universo o sin datos) siguen vacíos y no cuentan en
los cálculos de su fecha.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def winsorize(signal: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """Recorta en cada fecha lo que queda por debajo del percentil lower o por encima del upper."""
    low = signal.quantile(lower, axis=1)
    high = signal.quantile(upper, axis=1)
    return signal.clip(low, high, axis=0)


def zscore(signal: pd.DataFrame) -> pd.DataFrame:
    """Resta la media de cada fecha y divide entre su desviación típica."""
    mean = signal.mean(axis=1)
    std = signal.std(axis=1)
    return signal.sub(mean, axis=0).div(std, axis=0)


def rank_normal(signal: pd.DataFrame) -> pd.DataFrame:
    """Rangos a la normal: el percentil de cada activo en su fecha pasa por la inversa de la normal.

    Solo cuenta el orden, así que un valor extremo no pesa más que el segundo mayor.
    Se usa (rango - 0,5) / n para que el primero y el último no den infinito.
    """
    pct = signal.rank(axis=1).sub(0.5).div(signal.count(axis=1), axis=0)
    return pd.DataFrame(norm.ppf(pct), index=signal.index, columns=signal.columns)


def neutralize(signal: pd.DataFrame, groups: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Resta a cada activo la media de su grupo (por ejemplo, su sector) en cada fecha.

    groups puede ser una serie activo -> grupo, si no cambia, o un DataFrame
    fechas × activos. Un activo sin grupo queda vacío. Para volver a tener
    desviación típica 1, aplicar zscore después.
    """
    neutral = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date, row in signal.iterrows():
        labels = groups.loc[date] if isinstance(groups, pd.DataFrame) else groups
        labels = labels.reindex(signal.columns)
        neutral.loc[date] = row - row.groupby(labels).transform("mean")
    return neutral


def lag(signal: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """Retrasa la señal: lo calculado en t pasa a t + periods, así solo usa información anterior."""
    return signal.shift(periods)
