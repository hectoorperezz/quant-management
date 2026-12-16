"""Combinación de señales: con pesos iguales o ponderada por su IC histórico."""

import pandas as pd

from quantmgmt.signals import transforms


def combine(signals: dict[str, pd.DataFrame], weights: pd.DataFrame | None = None) -> pd.DataFrame:
    """Media ponderada de las señales estandarizadas, vuelta a estandarizar.

    Cada señal se pasa antes a z-score en cada fecha, para que todas pesen en la
    misma escala (la tendencia, por ejemplo, viene sin estandarizar). weights es
    un DataFrame fechas × señales; sin él, todas pesan igual. Si a un activo le
    falta alguna señal, se usa la media de las que tenga.
    """
    total = weight = None
    for name, signal in signals.items():
        z = transforms.zscore(signal)
        w = 1.0 if weights is None else weights[name].reindex(z.index).fillna(0)
        part, has = z.fillna(0).mul(w, axis=0), z.notna().mul(w, axis=0)
        # Con fill_value, una fecha o un activo que solo tiene una de las señales no se pierde
        total = part if total is None else total.add(part, fill_value=0)
        weight = has if weight is None else weight.add(has, fill_value=0)
    return transforms.zscore(total / weight.where(weight > 0))


def ic_weights(ics: dict[str, pd.Series] | pd.DataFrame, min_periods: int = 12) -> pd.DataFrame:
    """Peso de cada señal en cada fecha: su IC medio hasta el periodo anterior (ventana expansiva).

    El IC de la fecha t usa el retorno que acaba en t, así que para combinar en t
    solo se pueden usar los IC hasta t - 1. Una señal con IC medio negativo pesa
    cero: no se le da la vuelta a una señal en contra de su hipótesis.
    """
    mean_ic = pd.DataFrame(ics).expanding(min_periods).mean().shift(1)
    return mean_ic.clip(lower=0)
