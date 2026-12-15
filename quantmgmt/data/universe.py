"""Universo: qué empresas lo forman en cada fecha."""

from collections.abc import Sequence

import pandas as pd

from quantmgmt.data.sources import get_source


def sp500(dates: Sequence) -> pd.DataFrame:
    """Miembros del S&P 500 en cada fecha: fechas × empresas, True si estaba en el índice.

    Las columnas se llaman como en la fuente del data lake. Una empresa es miembro el día t
    si entró antes de t y salió en t o después (entra y sale al cierre).
    """
    dates = pd.DatetimeIndex(dates)
    tramos = get_source("datalake").sp500_tramos()
    members = pd.DataFrame(False, index=dates, columns=sorted(tramos["column"].unique()))
    for tramo in tramos.itertuples():
        after_entry = pd.isna(tramo.start) | (dates > tramo.start)
        before_exit = pd.isna(tramo.end) | (dates <= tramo.end)
        members.loc[after_entry & before_exit, tramo.column] = True
    return members
