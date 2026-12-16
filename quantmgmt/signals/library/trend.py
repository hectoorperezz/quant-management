"""Tendencia (serie temporal): cada acción comparada con su propia historia.

Distancia entre la media de los últimos 50 días y la de los últimos 200: positiva
si el precio va al alza. Al ser una comparación consigo misma no se estandariza
entre acciones; un valor de 0,05 significa lo mismo en 2008 que en 2021, y en
una caída general casi todas pueden salir negativas.

Compara niveles de precio, así que usa el precio ajustado solo por splits, como
explicamos en la parte A: no depende de dividendos futuros.
"""

from quantmgmt.signals.base import Signal, month_end

SHORT = 50
LONG = 200


class Trend(Signal):
    name = "trend"

    def compute(self, data):
        prices = data["split_adjusted"]
        short = prices.rolling(SHORT, min_periods=SHORT - 10).mean()
        long = prices.rolling(LONG, min_periods=LONG - 20).mean()
        return month_end(short / long - 1)

    def transform(self, raw):
        return raw
