"""Interfaz común de las señales. Cada subclase se registra sola."""

from abc import ABC, abstractmethod

import pandas as pd

from quantmgmt.signals import transforms

SIGNALS: dict[str, type["Signal"]] = {}


class Signal(ABC):
    """Puntuación por activo y fecha: un valor mayor significa un retorno esperado mayor.

    Las subclases solo implementan compute, que da la señal en bruto de cada
    fecha usando datos hasta esa fecha. Al llamar a la señal se aplica el resto
    del pipeline: se deja solo el universo de cada fecha, se transforma (por
    defecto, winsorizar y z-score), se neutraliza si se dan los grupos y se retrasa.

    Convención: tras el retardo, el valor de la fecha t está calculado con datos
    hasta t - 1 y se compara con el retorno del periodo que acaba en t.
    """

    name: str
    lag = 1   # Periodos entre el cálculo de la señal y su uso

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            if cls.name in SIGNALS and SIGNALS[cls.name] is not cls:
                raise ValueError(f"Ya hay una señal llamada {cls.name!r}")
            SIGNALS[cls.name] = cls

    def __call__(
        self,
        data: dict[str, pd.DataFrame],
        universe: pd.DataFrame | None = None,
        groups: pd.Series | pd.DataFrame | None = None,
        lag: int | None = None,
    ) -> pd.DataFrame:
        """Señal lista para evaluar: fechas × activos.

        data reúne los datos que necesite la señal, con los tipos de precio de
        la parte A como claves, por ejemplo {"total_return": ...}. universe es
        un DataFrame de booleanos fechas × activos con los miembros de cada
        fecha. groups (por ejemplo, el sector de cada activo) neutraliza la
        señal y la vuelve a estandarizar. lag=0 quita el retardo (solo para ver
        qué pasa si se olvida).
        """
        raw = self.compute(data)
        if universe is not None:
            # El universo puede ir fechado en el último día hábil y la señal en el natural: vale su último dato
            members = universe.reindex(columns=raw.columns, fill_value=False).reindex(raw.index, method="ffill")
            raw = raw.where(members.fillna(False).astype(bool))
        signal = self.transform(raw)
        if groups is not None:
            signal = transforms.zscore(transforms.neutralize(signal, groups))
        return transforms.lag(signal, self.lag if lag is None else lag)

    @abstractmethod
    def compute(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Señal en bruto, fechas × activos, solo con información disponible en cada fecha."""

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pasa la señal en bruto a una puntuación comparable entre activos de la misma fecha."""
        return transforms.zscore(transforms.winsorize(raw))


def month_end(prices: pd.DataFrame) -> pd.DataFrame:
    """Último precio de cada mes, con la fecha del último día natural (como en el universo)."""
    return prices.resample("ME").last()


def get_signal(name: str, **kwargs) -> Signal:
    """Señal registrada con ese nombre."""
    if name not in SIGNALS:
        raise ValueError(f"No hay ninguna señal llamada {name!r}. Disponibles: {sorted(SIGNALS)}")
    return SIGNALS[name](**kwargs)
