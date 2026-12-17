"""Pruebas de los fundamentales y de shareholder_yield con trimestres inventados."""

import numpy as np
import pandas as pd

from quantmgmt.data.fundamentals import payout_12m, to_columns
from quantmgmt.signals import get_signal

MONTHS = pd.date_range("2020-01-31", "2021-12-31", freq="ME")
QUARTERS = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31", "2021-03-31"])


def _cash_flow(quarters=QUARTERS, issuance=(-10, -10, -10, -10, -30)):
    n = len(quarters)
    return pd.DataFrame({
        "symbol": "AAA", "date": quarters, "period": ["Q1", "Q2", "Q3", "Q4", "Q1"][:n],
        "netCommonStockIssuance": list(issuance)[:n], "commonStockIssuance": 0.0,
        "commonStockRepurchased": list(issuance)[:n], "commonDividendsPaid": -5.0, "netDividendsPaid": -5.0,
        "reportedCurrency": "USD",
        "available": quarters + pd.Timedelta(days=40) + pd.Timedelta(hours=9, minutes=30),
    })


def test_payout_counts_from_publication_and_lasts_five_months():
    payout = payout_12m(_cash_flow(), ["AAA"], MONTHS)
    buybacks, dividends = payout["buybacks_12m"]["AAA"], payout["dividends_12m"]["AAA"]
    # El cuarto trimestre se publica el 9 de febrero de 2021: antes no hay 12 meses completos
    assert buybacks[:"2021-01-31"].isna().all()
    assert buybacks["2021-02-28"] == 40 and dividends["2021-02-28"] == 20
    # El primer trimestre de 2021 (recompra 30) se publica en mayo: 10 + 10 + 10 + 30
    assert buybacks["2021-04-30"] == 40 and buybacks["2021-05-31"] == 60
    # Sin datos nuevos vale cinco meses más
    assert buybacks["2021-10-31"] == 60 and np.isnan(buybacks["2021-11-30"])


def test_payout_needs_four_consecutive_quarters():
    missing_june = QUARTERS.delete(1)
    payout = payout_12m(_cash_flow(missing_june, (-10, -10, -10, -30)), ["AAA"], MONTHS)
    assert payout["buybacks_12m"]["AAA"].isna().all()


def test_zero_net_issuance_is_rebuilt_from_its_parts():
    # El cuarto trimestre trae la emisión neta a 0, pero recompró 10
    cash_flow = _cash_flow()
    cash_flow.loc[3, "netCommonStockIssuance"] = 0.0
    payout = payout_12m(cash_flow, ["AAA"], MONTHS)
    assert payout["buybacks_12m"]["AAA"]["2021-02-28"] == 40


def test_rows_go_to_the_company_that_had_the_ticker():
    rows = pd.DataFrame({"symbol": "GM", "date": pd.to_datetime(["2008-11-14", "2010-11-10"])})
    out = to_columns(rows, ["GM@2009-06-02", "GM"], "date")
    assert list(out["column"]) == ["GM@2009-06-02", "GM"]


def test_shareholder_yield_is_payout_over_market_cap():
    one = pd.DataFrame({"A": [10.0], "B": [10.0], "C": [10.0]}, index=MONTHS[:1])
    data = {"buybacks_12m": one, "dividends_12m": one / 2,
            "market_cap": pd.DataFrame({"A": [100.0], "B": [300.0], "C": [0.0]}, index=MONTHS[:1])}
    sy = get_signal("shareholder_yield").compute(data).iloc[0]
    assert np.isclose(sy["A"], 0.15) and np.isclose(sy["B"], 0.05) and np.isnan(sy["C"])
