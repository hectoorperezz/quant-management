"""Shareholder yield: las empresas que devuelven más dinero al accionista rinden más.

Dinero devuelto en los últimos 12 meses (dividendos más recompras netas de
emisiones) entre la capitalización. Es la "payout yield" de Boudoukh, Michaely,
Richardson y Roberts (2007): la rentabilidad por dividendo se queda corta porque
hoy muchas empresas devuelven el dinero recomprando acciones, y las que emiten
acciones restan. Las directivas recompran cuando creen que su acción está barata
y emiten cuando la creen cara, y el mercado tarda en darse cuenta.

Datos (ver quantmgmt/data/fundamentals.py), mensuales y contados desde su
publicación: "buybacks_12m", "dividends_12m" y "market_cap".
"""

from quantmgmt.signals.base import Signal


class ShareholderYield(Signal):
    name = "shareholder_yield"

    def compute(self, data):
        cap = data["market_cap"]
        return (data["buybacks_12m"] + data["dividends_12m"]) / cap.where(cap > 0)
