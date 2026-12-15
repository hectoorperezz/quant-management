"""Pruebas del universo con tramos falsos, sin conexión a internet."""

import pandas as pd
import pytest

from quantmgmt.data import universe

DAYS = pd.bdate_range("2024-01-02", "2024-01-12")

# AAA entra el día 3. BBB sale el 4 y vuelve a entrar el 9: es la misma empresa.
TRAMOS = pd.DataFrame({
    "column": ["AAA", "BBB", "BBB"],
    "start": pd.to_datetime(["2024-01-03", None, "2024-01-09"]),
    "end": pd.to_datetime([None, "2024-01-04", None]),
})


class FakeDatalake:
    def sp500_tramos(self):
        return TRAMOS


@pytest.fixture(autouse=True)
def fake_source(monkeypatch):
    monkeypatch.setattr(universe, "get_source", lambda name: FakeDatalake())


def test_member_from_the_day_after_entry_to_the_exit_day():
    aaa = universe.sp500(DAYS)["AAA"]
    assert not aaa["2024-01-03"]   # Entra al cierre del día 3
    assert aaa["2024-01-04":].all()


def test_a_company_that_leaves_and_returns_is_one_column():
    members = universe.sp500(DAYS)
    assert list(members.columns) == ["AAA", "BBB"]
    # Días 2, 3 y 4 dentro; 5, 8 y 9 fuera; 10, 11 y 12 dentro
    assert members["BBB"].tolist() == [True, True, True, False, False, False, True, True, True]
