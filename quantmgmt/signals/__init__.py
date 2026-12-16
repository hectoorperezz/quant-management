"""Señales: construirlas, transformarlas y evaluarlas."""

from quantmgmt.signals.base import SIGNALS, Signal, get_signal
from quantmgmt.signals import library  # noqa: F401  Registra las señales de library/

__all__ = ["SIGNALS", "Signal", "get_signal"]
