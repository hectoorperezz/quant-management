"""Reversión a 1 mes: lo que más ha caído en el último mes rebota.

Va con el signo cambiado para que un valor mayor sea un retorno esperado mayor.
"""

from quantmgmt.signals.base import Signal, month_end


class Reversal(Signal):
    name = "reversal"

    def compute(self, data):
        prices = month_end(data["total_return"])
        return -(prices / prices.shift(1) - 1)
