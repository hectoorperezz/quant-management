"""Data lake del S&P 500 en S3, con las empresas que salieron del índice. Se configura en .env.

Una columna por empresa, con su ticker. Si el ticker lo usaron varias, las que
ya no lo tienen llevan su fecha de salida: GM es la de hoy y GM@2009-06-02 la
que quebró.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import boto3
import pandas as pd
from dotenv import find_dotenv, load_dotenv

from quantmgmt.data.sources.base import KINDS, Source

TRAMOS = "universe/sp500_membership.parquet"
IDENTITY = "universe/identity.parquet"
READERS = 16
SETTINGS = ("DATALAKE_BUCKET", "DATALAKE_REGION", "DATALAKE_AWS_ACCESS_KEY_ID", "DATALAKE_AWS_SECRET_ACCESS_KEY")


class DatalakeSource(Source):
    name = "datalake"

    def __init__(self):
        self._client = None
        self._bucket = None
        self._tramos = None
        self._columns = None

    def sp500_tramos(self) -> pd.DataFrame:
        """Cada periodo de una empresa en el S&P 500: su columna, su entrada y su salida (vacía si sigue)."""
        columns = self._company_columns()
        return pd.DataFrame({"column": columns["column"], "start": columns["start"], "end": self._tramos["end"]})

    def _company_columns(self) -> pd.DataFrame:
        if self._columns is None:
            identity = self._read(IDENTITY)[["symbol", "start", "isin"]]
            self._tramos = self._read(TRAMOS).merge(identity, on=["symbol", "start"], how="left")
            self._columns = company_columns(self._tramos)
        return self._columns

    def _fetch(
        self, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp | None, kind: str
    ) -> pd.DataFrame:
        return self._fetch_all(tickers, start, end)[kind]

    def _fetch_all(self, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp | None) -> dict[str, pd.DataFrame]:
        """Los tres precios con una sola lectura del fichero de cada ticker."""
        symbols = sorted({ticker.split("@")[0] for ticker in tickers})
        with ThreadPoolExecutor(READERS) as pool:
            files = dict(zip(symbols, pool.map(lambda s: self._read(f"prices_daily/{s}.parquet"), symbols)))
        series = {kind: {} for kind in KINDS}
        for ticker in tickers:
            symbol = ticker.split("@")[0]
            if files[symbol].empty:
                continue
            # Cada fila recibe la columna de su tramo; un ETF no tiene tramo y va con su ticker
            columns = self._company_columns()
            columns = columns.loc[columns["symbol"] == symbol, ["start", "column", "end"]]
            rows = files[symbol].merge(columns, on="start", how="left").fillna({"column": symbol})
            rows = rows[rows["column"] == ticker]
            if not rows.empty:
                for kind in KINDS:
                    series[kind][ticker] = prices_of(rows, kind)
        return {kind: pd.DataFrame(series[kind], columns=tickers) for kind in KINDS}

    def _read(self, key: str) -> pd.DataFrame:
        """Parquet del bucket; vacío si no existe."""
        if self._client is None:
            self._client, self._bucket = _connect()
        try:
            body = self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read()
        except self._client.exceptions.NoSuchKey:
            return pd.DataFrame()
        return pd.read_parquet(BytesIO(body))


def _connect():
    """Cliente de S3 y bucket, solo con la configuración del .env."""
    load_dotenv(find_dotenv(usecwd=True))
    settings = {name: os.getenv(name) for name in SETTINGS}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise RuntimeError(f"Falta configurar el data lake en el .env: {', '.join(missing)}")
    bucket, region, key_id, secret = settings.values()
    client = boto3.client("s3", region_name=region, aws_access_key_id=key_id, aws_secret_access_key=secret)
    return client, bucket


def company_columns(tramos: pd.DataFrame) -> pd.DataFrame:
    """Columna y salida de cada tramo del índice. Mismo ISIN, misma empresa."""
    symbol = tramos["symbol"]
    # Sin ISIN, cada tramo es una empresa: su clave es su número de fila
    company = tramos["isin"].replace("", None).fillna(pd.Series(tramos.index.astype(str), index=tramos.index))
    exit_day = tramos["end"].fillna(pd.Timestamp.max).groupby([symbol, company]).transform("max")
    latest = exit_day == exit_day.groupby(symbol).transform("max")
    column = symbol.where(latest, symbol + "@" + exit_day.dt.strftime("%Y-%m-%d"))
    end = exit_day.where(exit_day < pd.Timestamp.max)
    return pd.DataFrame({"symbol": symbol, "start": tramos["start"], "column": column, "end": end})


def prices_of(rows: pd.DataFrame, kind: str) -> pd.Series:
    """Precio de una empresa; los días dudosos quedan vacíos."""
    rows = rows.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    close = rows["close"].astype(float)
    if kind == "close":
        prices = close
    elif kind == "split_adjusted":
        prices = close / _after(rows["split"].astype(float))
    else:
        prices = close / _after(rows["split"] + rows["dividend"] / close)
    # Salvo en la última semana de una empresa que sale: en una quiebra son la caída final
    reliable = rows["reliable"].astype(bool)
    end = rows["end"].max()
    if pd.notna(end):
        reliable |= rows.index > end - pd.Timedelta(days=7)
    return prices.where(reliable)


def _after(steps: pd.Series) -> pd.Series:
    """Producto de los pasos de los días posteriores a cada uno."""
    return steps[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
