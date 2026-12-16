"""Momentum 12-1: lo que más ha subido en el último año, sin contar el último mes, sigue subiendo.

Se salta el último mes porque a un mes los retornos tienden a revertir
(ver reversal.py), y mezclarlo ensuciaría la señal. Con precios de retorno
total el ajuste por dividendos futuros se cancela al dividir dos precios.
"""

from quantmgmt.signals.base import Signal, month_end


class Momentum(Signal):
    name = "momentum"

    def compute(self, data):
        prices = month_end(data["total_return"])
        return prices.shift(1) / prices.shift(12) - 1
