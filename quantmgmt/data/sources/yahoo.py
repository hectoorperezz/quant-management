"""Yahoo Finance. Solo tiene los activos que cotizan hoy."""

import pandas as pd
import yfinance as yf

from quantmgmt.data.sources.base import Source, splits_after


class YahooSource(Source):
    name = "yahoo"

    def _fetch(
        self, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp | None, kind: str
    ) -> pd.DataFrame:
        data = yf.download(
            tickers,
            start=start,
            end=None if end is None else end + pd.Timedelta(days=1),  # yfinance excluye end
            auto_adjust=False,
            progress=False,
        )
        if data.empty:
            return pd.DataFrame(columns=tickers, dtype=float)
        if kind == "total_return":
            return data["Adj Close"]
        adjusted = data["Close"]   # Ya ajustado por splits
        if kind == "split_adjusted":
            return adjusted
        # close: se deshacen los splits. Yahoo devuelve vacío el ticker que no encuentra
        found = [t for t in tickers if t in adjusted and adjusted[t].notna().any()]
        return pd.DataFrame({t: adjusted[t] * splits_after(_splits(t), adjusted.index) for t in found})


def _splits(ticker: str) -> pd.Series:
    """Historia completa de splits, con fechas sin zona horaria."""
    splits = yf.Ticker(ticker).splits
    if splits.index.tz is not None:
        splits.index = splits.index.tz_localize(None)
    return splits.rename(index=lambda day: day.normalize())
