"""Baja volatilidad: las acciones tranquilas rinden mejor, ajustado por riesgo, de lo que dice el CAPM.

Volatilidad de los retornos diarios del último año (252 sesiones, al menos 200
con precio), con el signo cambiado para que la menos volátil puntúe más.
"""

from quantmgmt.signals.base import Signal, month_end

WINDOW = 252
MIN_DAYS = 200


class LowVolatility(Signal):
    name = "low_volatility"

    def compute(self, data):
        returns = data["total_return"].pct_change(fill_method=None)
        vol = returns.rolling(WINDOW, min_periods=MIN_DAYS).std()
        return -month_end(vol)
