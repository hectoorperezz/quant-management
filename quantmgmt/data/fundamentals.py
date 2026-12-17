"""Fundamentales del data lake, contados a fin de mes según lo que ya se había publicado.

Cada fila del data lake lleva `available`: la primera sesión en la que se podía
operar con ese dato (las 09:30 del día hábil siguiente a su publicación). Un
trimestre que cierra en marzo y se publica en mayo cuenta desde el fin de mayo,
no desde el de marzo.

Las columnas se llaman como en los precios del data lake: si un ticker lo
usaron varias empresas, cada fila va a la que lo tenía en su fecha.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from quantmgmt.data.sources.datalake import READERS

FILL_MONTHS = 5               # Un dato vale como mucho 5 meses sin otro nuevo
TTM_DAYS = (250, 300)         # Entre el primer y el último trimestre de los 12 meses


def read_folder(source, folder: str, columns: list[str]) -> pd.DataFrame:
    """Ficheros de una carpeta del data lake para las empresas de columns, juntos y con su símbolo."""
    symbols = sorted({column.split("@")[0] for column in columns})
    source._company_columns()   # Abre la conexión antes de repartir el trabajo
    with ThreadPoolExecutor(READERS) as pool:
        files = list(pool.map(lambda s: source._read(f"{folder}/{s}.parquet"), symbols))
    return pd.concat([f.assign(symbol=s) for s, f in zip(symbols, files) if not f.empty], ignore_index=True)


def to_columns(rows: pd.DataFrame, columns: list[str], date: str) -> pd.DataFrame:
    """Añade a cada fila su columna: la del tramo del ticker que incluye su fecha."""
    by_symbol = {}
    for column in columns:
        by_symbol.setdefault(column.split("@")[0], []).append(column)
    windows = []
    for symbol, group in by_symbol.items():
        start = pd.Timestamp.min
        for exit_day in sorted(pd.Timestamp(c.split("@")[1]) for c in group if "@" in c):
            windows.append((symbol, f"{symbol}@{exit_day.date()}", start, exit_day))
            start = exit_day
        if symbol in group:
            windows.append((symbol, symbol, start, pd.Timestamp.max))
    windows = pd.DataFrame(windows, columns=["symbol", "column", "lo", "hi"])
    rows = rows.merge(windows, on="symbol")
    return rows[(rows[date] > rows["lo"]) & (rows[date] <= rows["hi"])].drop(columns=["lo", "hi"])


def monthly(rows: pd.DataFrame, value: str, columns: list[str], months: pd.DatetimeIndex, date: str) -> pd.DataFrame:
    """Último valor conocido a cada fin de mes, fechas × columnas."""
    rows = rows.assign(month=rows[date] + pd.offsets.MonthEnd(0)).sort_values(date, kind="stable")
    table = rows.pivot_table(index="month", columns="column", values=value, aggfunc="last")
    return table.reindex(index=months, columns=columns)


def payout_12m(cash_flow: pd.DataFrame, columns: list[str], months: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Recompras netas y dividendos de los últimos 12 meses, en dólares, a cada fin de mes.

    Recompras netas = lo que se gasta en recomprar acciones menos lo que se
    ingresa al emitirlas (negativo si la empresa diluye). Se suman los cuatro
    últimos trimestres; si falta alguno, es decir, si del primero al cuarto no
    van unos nueve meses, el dato no vale. Solo estados en dólares, como la
    capitalización.
    """
    q = cash_flow[cash_flow["period"].str.startswith("Q") & (cash_flow["reportedCurrency"] == "USD")]
    q = q.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"]).copy()
    # En algunos trimestres la emisión neta viene a 0 aunque haya recompras o emisiones: la rehacemos con sus partes
    net = q["netCommonStockIssuance"].fillna(0)
    parts = q["commonStockIssuance"].fillna(0) + q["commonStockRepurchased"].fillna(0)
    q["buybacks_12m"] = -net.where(net != 0, parts)
    # Unos pocos dividendos traen el signo cambiado o cifras imposibles (más de 100 veces el total): ahí usamos el total
    common, total = q["commonDividendsPaid"].fillna(0), q["netDividendsPaid"].fillna(0)
    wrong = (common > 0) | ((common.abs() > 100 * total.abs()) & (total.abs() >= 1e6))
    q["dividends_12m"] = -common.mask(wrong, total)
    by_symbol = q.groupby("symbol")
    # Los 12 meses no se conocen hasta que se ha publicado el último de sus trimestres, aunque se rehiciera uno anterior
    q["available"] = by_symbol["available"].cummax()
    for name in ["buybacks_12m", "dividends_12m"]:
        q[name] = by_symbol[name].transform(lambda x: x.rolling(4).sum())
    gap = (q["date"] - by_symbol["date"].shift(3)).dt.days
    q = q[gap.between(*TTM_DAYS)]
    q["available"] = q["available"].dt.normalize()
    q = to_columns(q, columns, "available")
    # Empezamos 5 meses antes para que el primer mes herede lo publicado justo antes
    every_month = pd.date_range(months[0] - pd.offsets.MonthEnd(FILL_MONTHS), months[-1], freq="ME")
    return {name: monthly(q, name, columns, every_month, "available").ffill(limit=FILL_MONTHS).reindex(months)
            for name in ["buybacks_12m", "dividends_12m"]}


def market_cap(caps: pd.DataFrame, columns: list[str], months: pd.DatetimeIndex) -> pd.DataFrame:
    """Capitalización bursátil del último día de cada mes (la histórica, no la de hoy)."""
    caps = to_columns(caps[caps["marketCap"] > 0], columns, "date")
    return monthly(caps, "marketCap", columns, months, "date")


def shareholder_data(source, columns: list[str], start, end) -> dict[str, pd.DataFrame]:
    """Lo que necesita la señal shareholder_yield, descargado del data lake."""
    months = pd.date_range(start, end, freq="ME")
    data = payout_12m(read_folder(source, "fundamentals/cash_flow", columns), columns, months)
    data["market_cap"] = market_cap(read_folder(source, "market_cap", columns), columns, months)
    return data
