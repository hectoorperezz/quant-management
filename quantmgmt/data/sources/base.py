"""Interfaz común de las fuentes de precios. Cada subclase se registra sola."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd

from quantmgmt.data.cache import CACHE_DIR, load_cached, update_cached

# close: negociado. split_adjusted: ajustado por splits. total_return: también por dividendos.
# Los ajustados usan ajustes futuros: valen para comparar fechas, no para usar el nivel del precio.
KINDS = ("close", "split_adjusted", "total_return")

SOURCES: dict[str, type["Source"]] = {}


class Source(ABC):
    """Fuente de precios diarios. Las subclases solo implementan _fetch."""

    name: str
    cache_dir = CACHE_DIR

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            if cls.name in SOURCES and SOURCES[cls.name] is not cls:
                raise ValueError(f"Ya hay una fuente llamada {cls.name!r}")
            SOURCES[cls.name] = cls

    def get_prices(
        self,
        tickers: Sequence[str],
        start: str,
        end: str | None = None,
        kind: str = "total_return",
        strict: bool = True,
        cache: bool = True,
    ) -> pd.DataFrame:
        """Precios de start a end, ambos incluidos: fechas × tickers, solo sesiones cerradas.

        Lo que ya está en la caché no se vuelve a pedir a la fuente; con cache=False se pide todo.
        Con strict, un ticker sin precios da error; sin él, sale vacío.
        """
        tickers = list(tickers)
        if kind not in KINDS:
            raise ValueError(f"kind debe ser uno de {KINDS}, no {kind!r}")
        if cache:
            prices = load_cached(self.cache_dir / self.name, self._download_all, tickers, start, end, kind)
        else:
            prices = self._download(tickers, start, end, kind)
        missing = [t for t in tickers if prices[t].isna().all()]
        if strict and missing:
            raise ValueError(f"{self.name} no ha devuelto precios para: {missing}")
        return prices

    def update_prices(self) -> None:
        """Trae las sesiones nuevas de todos los activos de esta fuente guardados en la caché."""
        update_cached(self.cache_dir / self.name, self._download_all)

    @abstractmethod
    def _fetch(
        self, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp | None, kind: str
    ) -> pd.DataFrame:
        """Precios de la fuente, fechas × tickers."""

    def _download(self, tickers: list[str], start, end, kind: str) -> pd.DataFrame:
        """Precios pedidos a la fuente, en el formato común."""
        prices = self._fetch(tickers, pd.Timestamp(start), None if end is None else pd.Timestamp(end), kind)
        return _standardize(prices, tickers, start, end)

    def _download_all(self, tickers: list[str], start, end) -> dict[str, pd.DataFrame]:
        """Los tres precios de la fuente en el formato común, para guardarlos juntos en la caché."""
        fetched = self._fetch_all(tickers, pd.Timestamp(start), None if end is None else pd.Timestamp(end))
        return {kind: _standardize(prices, tickers, start, end) for kind, prices in fetched.items()}

    def _fetch_all(self, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp | None) -> dict[str, pd.DataFrame]:
        """Los tres precios de la fuente. Una fuente que los saque de una sola lectura lo redefine."""
        return {kind: self._fetch(tickers, start, end, kind) for kind in KINDS}


def splits_after(splits: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Producto de los splits posteriores a cada fecha."""
    factor = pd.Series(1.0, index=index)
    for day, ratio in splits[splits > 0].items():
        factor[index < day] *= ratio
    return factor


def _standardize(
    prices: pd.DataFrame, tickers: list[str], start: str, end: str | None
) -> pd.DataFrame:
    """Formato común: fechas sin zona horaria, tickers en orden y sin la sesión de hoy."""
    prices = prices.copy()
    index = pd.DatetimeIndex(prices.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    prices.index = index.normalize().rename("Date")
    prices = prices.reindex(columns=tickers).astype(float).sort_index()

    prices = prices.loc[pd.Timestamp(start):] if end is None else prices.loc[pd.Timestamp(start):pd.Timestamp(end)]
    today = pd.Timestamp.now("America/New_York").normalize().tz_localize(None)
    prices = prices[prices.index < today].dropna(how="all")
    prices.columns.name = None
    return prices
